"""ggml/Vulkan SenseVoice engine: talks to the persistent ``sense-voice-worker`` subprocess.

The worker (``deploy/services/stt/ggml/sensevoice_worker.cc``, built by ``scripts/setup_stt_ggml.py``) owns the
SenseVoice.cpp model loaded once. Frames on stdin are ``<uint32 little-endian length><raw PCM16 mono 16 kHz>``;
each reply on stdout is one JSON line ``{"raw": "<|zh|>...text..."}`` or ``{"error": "..."}``. stderr is left to the
service logs (ggml/Vulkan diagnostics).

Keeping the HTTP/auth/limits contract in ``speech/stt_api.py`` means the ggml backend has the same /asr surface as the
PyTorch backend and no Python speech stack is installed on the host.
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import threading
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from asr_engine import float32_to_pcm16, strip_tags


class GgmlSenseVoiceEngine:
    """One persistent SenseVoice.cpp worker; calls are serialized with a lock like the PyTorch engine."""

    def __init__(self, command: Sequence[str], device: str = "vulkan", language: str = "auto"):
        self.command = [str(part) for part in command]
        self.device = device
        self.language = language
        self.model = ""
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._start()

    def _start(self) -> None:
        if not self.command:
            raise RuntimeError("ggml worker command is empty (run scripts/setup_stt_ggml.py or set STT_GGML_BIN)")
        binary = self.command[0]
        if not (Path(binary).is_file() or shutil.which(binary)):
            raise RuntimeError(f"ggml SenseVoice worker not found: {binary} (run scripts/setup_stt_ggml.py)")
        self._proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

    def _worker(self) -> subprocess.Popen:
        if self._proc is None or self._proc.poll() is not None:
            self._start()
        return self._proc  # type: ignore[return-value]

    def transcribe(self, audio_np: np.ndarray, *, language: str = "auto", use_itn: bool = True):
        """(clean_text, raw_text) for one float32 mono utterance at 16 kHz."""
        if audio_np is None or len(audio_np) == 0:
            return "", ""
        pcm = float32_to_pcm16(np.asarray(audio_np, dtype=np.float32))
        with self._lock:
            proc = self._worker()
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(struct.pack("<I", len(pcm)) + pcm)
                proc.stdin.flush()
                line = proc.stdout.readline()
            except (BrokenPipeError, OSError) as error:
                self.close()
                raise RuntimeError(f"ggml SenseVoice worker failed: {error}") from None
            if not line:
                code = proc.poll()
                self.close()
                raise RuntimeError(f"ggml SenseVoice worker exited unexpectedly (code {code})")
            try:
                reply = json.loads(line.decode("utf-8").strip())
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise RuntimeError(f"ggml SenseVoice worker sent invalid JSON: {error}") from None
            if reply.get("error"):
                raise RuntimeError(f"ggml SenseVoice worker: {reply['error']}")
            raw = str(reply.get("raw") or reply.get("text") or "")
            return strip_tags(raw), raw

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                try:
                    proc.stdin.write(struct.pack("<I", 0))
                    proc.stdin.flush()
                except OSError:
                    pass
                proc.stdin.close()
            proc.wait(timeout=2)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:  # noqa: BLE001
                pass


def default_worker_path(root: Path) -> Path:
    build_bin = root / "vendor" / "stt-ggml" / "SenseVoice.cpp" / "build" / "bin"
    if os.name == "nt":
        return build_bin / "Release" / "sense-voice-worker.exe"
    return build_bin / "sense-voice-worker"


def default_model_path(root: Path) -> Path:
    return root / "speech" / "models" / "ggml" / "sense-voice-small-q8_0.gguf"
