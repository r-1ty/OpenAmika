"""Gateway-owned real-time vision with a bring-your-own OpenAI-compatible VLM server.

The always-on gateway already receives the camera/screen frames and the prompt context. In this mode it keeps the
change gate, per-source state and prompt logic locally and sends only selected frames to an external multimodal
``POST {endpoint}/chat/completions`` server. No OpenAmika model runtime, feed WebSocket or service token is needed on
the GPU host; the serving stack owns weights, batching and GPU tuning.

Only the standard OpenAI chat-completions shape is used: one ``image_url`` data URL, one text prompt, non-streaming,
one response text. No tools, streaming, ``/models`` probe or vendor-specific fields.
"""
from __future__ import annotations

import base64
import json
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from io import BytesIO
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vision import vlm_service as _vlm  # noqa: E402


def _safe_endpoint(url: str) -> str:
    """The endpoint for logs/status without userinfo or query/fragment (credentials never belong in logs)."""
    try:
        parts = urllib.parse.urlsplit(str(url or ""))
    except ValueError:
        return ""
    host = parts.hostname or ""
    try:
        if ":" in host:
            host = f"[{host}]"
    except Exception:
        pass
    if parts.port:
        host += f":{parts.port}"
    return urllib.parse.urlunsplit((parts.scheme, host, parts.path.rstrip("/"), "", ""))


class OpenAICompatibleBackend:
    """Synchronous chat-completions client used by vlm_service.InferenceLoop's GPU worker thread."""

    def __init__(self, endpoint: str, model: str, api_key: str = "", *, timeout_s: float = 30.0,
                 max_tokens: int = 60, retry_cooldown_s: float = 2.0, image_quality: int = 85):
        endpoint = str(endpoint or "").strip().rstrip("/")
        parsed = urllib.parse.urlsplit(endpoint)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("AMIKA_VLM_ENDPOINT must be an http(s) URL ending in /v1, e.g. http://gpu-host:8033/v1")
        if not str(model or "").strip():
            raise ValueError("AMIKA_VLM_MODEL is required when AMIKA_VLM_ENDPOINT is set")
        self.endpoint = endpoint
        self.model = str(model).strip()
        self._api_key = str(api_key or "").strip()
        self.timeout_s = max(1.0, float(timeout_s))
        self.max_tokens = max(1, int(max_tokens))
        self.retry_cooldown_s = max(0.0, float(retry_cooldown_s))
        self.image_quality = min(95, max(40, int(image_quality)))
        self._lock = threading.Lock()
        self.requests = 0
        self.failures = 0
        self.consecutive_failures = 0
        self._last_ok_ts = 0.0
        self._last_error_ts = 0.0
        self._last_error = ""
        self._cooldown_until = 0.0

    @property
    def url(self) -> str:
        return self.endpoint + "/chat/completions"

    def preprocess(self, image, prompt: str, source: str = "camera"):
        """Encode one already gated frame; runs in the CPU preprocessing thread."""
        buffer = BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=self.image_quality)
        return {
            "prompt": str(prompt or ""),
            "source": source,
            "image_b64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        }

    def _payload(self, inputs) -> dict:
        return {
            "model": self.model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": inputs["prompt"]},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + inputs["image_b64"]}},
                ],
            }],
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "stream": False,
        }

    @staticmethod
    def _content_text(data) -> str:
        if not isinstance(data, dict):
            raise RuntimeError("VLM response is not a JSON object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("VLM response has no choices")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            text = content.strip()
        elif isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif isinstance(part, str):
                    parts.append(part)
            text = "".join(parts).strip()
        else:
            text = ""
        if not text:
            raise RuntimeError("VLM response has no text content")
        return text

    def _record_success(self) -> None:
        now = time.time()
        with self._lock:
            self._last_ok_ts = now
            self._last_error = ""
            self._last_error_ts = 0.0
            self.consecutive_failures = 0
            self._cooldown_until = 0.0

    def _clean(self, message: str) -> str:
        text = str(message or "VLM request failed")
        if self._api_key:
            text = text.replace(self._api_key, "[key]")
        return text

    def _record_failure(self, message: str) -> str:
        now = time.time()
        text = self._clean(message)
        with self._lock:
            self.failures += 1
            self.consecutive_failures += 1
            self._last_error_ts = now
            self._last_error = text[:300]
            self._cooldown_until = time.monotonic() + self.retry_cooldown_s
        return text

    def _in_cooldown(self) -> bool:
        with self._lock:
            return time.monotonic() < self._cooldown_until

    def generate(self, inputs) -> str:
        if self._in_cooldown():
            raise RuntimeError("VLM endpoint cooling down after a failed request")
        with self._lock:
            self.requests += 1
        headers = {"Content-Type": "application/json", "Accept": "application/json",
                   "User-Agent": "OpenAmika-Vision/1"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        body = json.dumps(self._payload(inputs), ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read()
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as error:
                raise RuntimeError(f"VLM response is not JSON: {error}") from error
            text = self._content_text(data)
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                detail = error.read(300).decode("utf-8", "replace").strip()
            except Exception:
                pass
            message = f"VLM endpoint HTTP {error.code}" + (f": {detail}" if detail else "")
            raise RuntimeError(self._record_failure(message)) from error
        except Exception as error:
            message = f"VLM endpoint request failed: {type(error).__name__}: {error}"
            raise RuntimeError(self._record_failure(message)) from error
        self._record_success()
        return text

    def status(self) -> dict:
        with self._lock:
            ok = not self._last_error or (self._last_ok_ts > 0 and self._last_ok_ts >= self._last_error_ts)
            return {
                "ok": bool(ok),
                "backend": "openai-compatible",
                "endpoint": _safe_endpoint(self.endpoint),
                "model": self.model,
                "requests": self.requests,
                "failures": self.failures,
                "consecutive_failures": self.consecutive_failures,
                "last_success_ts": self._last_ok_ts or None,
                "last_error": self._last_error,
            }


class DirectVision:
    """Runs the existing gating/state pipeline in the gateway process against an OpenAI-compatible endpoint."""

    def __init__(self, endpoint: str, model: str, api_key: str = "", *, timeout_s: float = 30.0,
                 max_tokens: int = 60, max_dps: float = 1.0, change_threshold: float = 5.0,
                 retry_cooldown_s: float = 2.0):
        self.backend = OpenAICompatibleBackend(endpoint, model, api_key, timeout_s=timeout_s,
                                               max_tokens=max_tokens, retry_cooldown_s=retry_cooldown_s)
        self.state = _vlm.State()
        # A frame store only: FeedSubscriber.start() is never called in this mode.
        self.feed = _vlm.FeedSubscriber(self.state, "ws://127.0.0.1:1/unused")
        self.loop = _vlm.InferenceLoop(self.backend, self.feed, self.state, _vlm.DEFAULT_PROMPTS["camera"],
                                       max_dps=max_dps, change_threshold=change_threshold)
        self._pending: dict = {}
        self._cond = threading.Condition()
        self._started = False
        self._worker: Optional[threading.Thread] = None

    def start(self, initial_prompt: str = "") -> None:
        if self._started:
            return
        self._started = True
        self.loop.start()
        self._worker = threading.Thread(target=self._ingest_loop, name="vlm-ingest", daemon=True)
        self._worker.start()
        if initial_prompt:
            self.on_text(initial_prompt)

    def on_text(self, raw: str) -> None:
        """Apply a gateway prompt_update message (the same JSON the vision feed used to carry)."""
        self.feed.on_text(raw)

    def submit_frame(self, raw: bytes, source: str = "camera", first: bool = False) -> None:
        """Offer the newest frame of one source; old undecoded frames of that source are dropped, not queued."""
        with self._cond:
            before = self._pending.get(source)
            if before is not None and before[1]:
                first = True                     # a dropped first frame still starts a fresh epoch
            self._pending[source] = (raw, bool(first))
            self._cond.notify()

    def _ingest_loop(self) -> None:
        while self.state.running:
            with self._cond:
                while self.state.running and not self._pending:
                    self._cond.wait(0.2)
                if not self.state.running:
                    break
                batch = list(self._pending.items())
                self._pending.clear()
            for source, (raw, first) in batch:
                self._store_frame(raw, source, first)

    def _store_frame(self, raw: bytes, source: str, first: bool) -> None:
        if first:
            with self.feed._lock:
                self.feed._latest[source] = None
            self.state.restart(source)
        rgb = self.feed.decode(raw, source) if raw else None
        if rgb is None:
            return
        with self.feed._lock:
            self.feed._latest[source] = rgb
        self.state.frames_seen += 1

    def latest(self) -> dict:
        with self.state.lock:
            camera = self.state.descriptions["camera"]
            screen = self.state.descriptions["screen"]
            fps = self.state.fps
            frames = self.state.frames_seen
        return {"description": camera, "screen": screen, "fps": fps, "frames_seen": frames, "ok": True}

    def status(self) -> dict:
        backend = self.backend.status()
        with self.state.lock:
            frames = self.state.frames_seen
        return {
            **backend,
            "model_loaded": bool(backend["ok"]),
            "running": bool(self.state.running),
            "feed_connected": bool(self.state.running),
            "frames_seen": frames,
        }

    def stop(self) -> None:
        self.state.running = False
        with self._cond:
            self._cond.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=2.0)
