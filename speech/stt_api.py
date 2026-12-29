"""Remote Speech-to-Text API for disaggregated hosting.

Runs SenseVoiceSmall on a GPU host and answers utterance-level requests from the always-on speech gateway:

    POST /asr     body: raw 16 kHz signed 16-bit little-endian mono PCM
                  -> {"text": clean_text, "raw": raw_text, "lang": "zh" | ... | null, "duration_ms": int}
    GET  /health  -> {"app": "OpenAmika", "component": "stt", "status": "ok", "model_loaded": bool, ...}

The gateway keeps Silero VAD locally and only sends the accumulated utterance at a micro-pause (speculative partial)
and at commit, so this service is stateless per request.

Auth: when AMIKA_SERVICE_TOKEN is set, every /asr call needs `X-Amika-Service-Token` (constant-time compare). When
it is unset the service serves loopback clients only. /health answers without a token so systemd-compose can probe
the port.

Run:  python speech/stt_api.py --host 192.168.1.20 --port 8034 --device cuda:0 --model speech/models
      (--host :: is a dual-stack wildcard; a comma-separated list binds several addresses)
"""
from __future__ import annotations

import argparse
import hmac
from contextlib import asynccontextmanager
import ipaddress
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from asr_engine import SenseVoiceEngine, language_tag, pcm16_to_float32  # noqa: E402
from net_bind import bind_tcp_sockets, parse_bind_hosts  # noqa: E402

APP_NAME = "OpenAmika"
TOKEN_HEADER = "X-Amika-Service-Token"
TOKEN_ENV = "AMIKA_SERVICE_TOKEN"
DEFAULT_PORT = 8034
DEFAULT_DEVICE = "cuda:0"
# 60 s of 16 kHz s16le mono: an utterance is capped at 30 s by the gateway, with room for future callers.
MAX_PCM_BYTES = 60 * 16000 * 2
logger = logging.getLogger("openamika.stt")


def _is_loopback(host: Optional[str]) -> bool:
    text = str(host or "").strip().lower()
    if text == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(text.split("%", 1)[0])
    except ValueError:
        return False
    return (getattr(ip, "ipv4_mapped", None) or ip).is_loopback


def create_app(engine=None, token: Optional[str] = None, model: str = "", device: str = "") -> FastAPI:
    """App factory; tests pass a fake engine. engine None loads SenseVoice at startup."""
    state = {
        "engine": engine,
        "token": (os.getenv(TOKEN_ENV, "") if token is None else token) or "",
        "model": model or os.getenv("AMIKA_STT_MODEL", ""),
        "device": device or os.getenv("AMIKA_STT_DEVICE", DEFAULT_DEVICE),
    }

    @asynccontextmanager
    async def lifespan(_app):
        if state["engine"] is None:
            started = time.time()
            state["engine"] = await run_in_threadpool(SenseVoiceEngine, state["model"], state["device"])
            logger.info("SenseVoice loaded in %.2fs on %s", time.time() - started, state["device"])
        yield

    app = FastAPI(title="OpenAmika STT", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    def get_engine():
        if state["engine"] is None:
            raise HTTPException(status_code=503, detail="Speech recognition model is not loaded.")
        return state["engine"]

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "app": APP_NAME,
            "component": "stt",
            "model": state["model"],
            "device": state["device"],
            "model_loaded": state["engine"] is not None,
        }

    @app.post("/asr")
    async def transcribe(request: Request):
        configured = state["token"]
        if configured:
            got = request.headers.get(TOKEN_HEADER, "")
            if not hmac.compare_digest(got.encode("utf-8"), configured.encode("utf-8")):
                raise HTTPException(status_code=403, detail="A valid service token is required.")
        elif not _is_loopback(getattr(request.client, "host", None)):
            raise HTTPException(status_code=403, detail="Set AMIKA_SERVICE_TOKEN to accept LAN requests.")
        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type and content_type not in ("application/octet-stream", "audio/pcm", "audio/l16"):
            raise HTTPException(status_code=415, detail="Send raw 16 kHz s16le mono PCM as application/octet-stream.")
        body = await request.body()
        if not body:
            raise HTTPException(status_code=400, detail="No audio was sent.")
        if len(body) % 2:
            raise HTTPException(status_code=400, detail="PCM16 audio must have an even number of bytes.")
        if len(body) > MAX_PCM_BYTES:
            raise HTTPException(status_code=413, detail="Audio is too long.")
        engine = get_engine()
        audio = pcm16_to_float32(body)
        try:
            text, raw = await run_in_threadpool(engine.transcribe, audio)
        except HTTPException:
            raise
        except Exception as error:  # noqa: BLE001
            logger.exception("SenseVoice inference failed")
            raise HTTPException(status_code=500, detail=f"Speech recognition failed: {error}") from None
        return {
            "text": text,
            "raw": raw,
            "lang": language_tag(raw),
            "duration_ms": int(round(len(audio) * 1000 / 16000)),
        }

    return app


app = create_app()


def main(argv=None):
    parser = argparse.ArgumentParser(description="OpenAmika remote STT service (SenseVoiceSmall)")
    parser.add_argument("--host", default=os.getenv("AMIKA_STT_HOST", "127.0.0.1"),
                        help="bind address or comma-separated list; :: is a dual-stack wildcard")
    parser.add_argument("--port", type=int, default=int(os.getenv("AMIKA_STT_PORT", str(DEFAULT_PORT))))
    parser.add_argument("--model", default=os.getenv("AMIKA_STT_MODEL", str(Path(__file__).resolve().parent / "models")))
    parser.add_argument("--device", default=os.getenv("AMIKA_STT_DEVICE", DEFAULT_DEVICE))
    args = parser.parse_args(argv)
    global app
    app = create_app(model=args.model, device=args.device)
    import uvicorn

    hosts = parse_bind_hosts(args.host) or ("127.0.0.1",)
    sockets = bind_tcp_sockets(hosts, args.port)
    config = uvicorn.Config(app, host=hosts[0], port=args.port)
    server = uvicorn.Server(config)
    try:
        server.run(sockets=sockets)
    finally:
        for sock in sockets:
            try:
                sock.close()
            except OSError:
                pass


if __name__ == "__main__":
    main()
