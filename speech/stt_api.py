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
from contextlib import asynccontextmanager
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
import service_token  # noqa: E402
from asr_engine import SenseVoiceEngine, language_tag, pcm16_to_float32  # noqa: E402
from ggml_engine import GgmlSenseVoiceEngine, default_model_path, default_worker_path  # noqa: E402
from net_bind import bind_tcp_sockets, parse_bind_hosts  # noqa: E402
from stt_profiles import profile_names, resolve_stt_tuning  # noqa: E402

APP_NAME = "OpenAmika"
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PORT = 8034
DEFAULT_DEVICE = "auto"
BACKENDS = ("torch", "ggml")
# 60 s of 16 kHz s16le mono: an utterance is capped at 30 s by the gateway, with room for future callers.
MAX_PCM_BYTES = 60 * 16000 * 2
logger = logging.getLogger("openamika.stt")


def create_app(engine=None, token: Optional[str] = None, model: str = "", device: str = "",
               backend: str = "torch", tuning: Optional[dict] = None, ggml_command: Optional[list] = None,
               ggml_device: str = "vulkan") -> FastAPI:
    """App factory; tests pass a fake engine. engine None loads the selected backend at startup."""
    state = {
        "engine": engine,
        "model": model or os.getenv("AMIKA_STT_MODEL", ""),
        "device": device or os.getenv("AMIKA_STT_DEVICE", DEFAULT_DEVICE),
        "backend": backend,
        "tuning": dict(tuning or {}),
        "ggml_command": list(ggml_command or []),
        "ggml_device": ggml_device,
    }

    @asynccontextmanager
    async def lifespan(_app):
        if state["engine"] is None:
            started = time.time()
            if state["backend"] == "ggml":
                if not state["ggml_command"]:
                    raise RuntimeError("ggml backend needs a worker command (set STT_GGML_BIN or run "
                                       "scripts/setup_stt_ggml.py)")
                state["engine"] = await run_in_threadpool(
                    GgmlSenseVoiceEngine, state["ggml_command"], state["ggml_device"])
            else:
                state["engine"] = await run_in_threadpool(
                    SenseVoiceEngine, state["model"], state["device"],
                    state["tuning"].get("precision", "fp32"), state["tuning"].get("threads"),
                    state["tuning"].get("weight_quant", "off"))
            state["device"] = getattr(state["engine"], "device", state["device"])
            logger.info("SenseVoice loaded in %.2fs on %s (backend=%s)", time.time() - started,
                        state["device"], state["backend"])
        try:
            yield
        finally:
            close = getattr(state["engine"], "close", None)
            if close is not None:
                await run_in_threadpool(close)

    app = FastAPI(title="OpenAmika STT", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    def get_engine():
        if state["engine"] is None:
            raise HTTPException(status_code=503, detail="Speech recognition model is not loaded.")
        return state["engine"]

    @app.get("/health")
    async def health():
        body = {
            "status": "ok",
            "app": APP_NAME,
            "component": "stt",
            "model": state["model"],
            "device": getattr(state["engine"], "device", state["device"]),
            "model_loaded": state["engine"] is not None,
            "backend": state["backend"],
        }
        body.update({k: v for k, v in state["tuning"].items() if v is not None})
        return body

    @app.post("/asr")
    async def transcribe(request: Request):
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

    app.add_middleware(service_token.ServiceTokenMiddleware, token=token, public={"/health"})
    return app


app = create_app()


def main(argv=None):
    parser = argparse.ArgumentParser(description="OpenAmika remote STT service (SenseVoiceSmall)")
    parser.add_argument("--host", default=os.getenv("AMIKA_STT_HOST", "127.0.0.1"),
                        help="bind address or comma-separated list; :: is a dual-stack wildcard")
    parser.add_argument("--port", type=int, default=int(os.getenv("AMIKA_STT_PORT", str(DEFAULT_PORT))))
    parser.add_argument("--model", default=os.getenv("AMIKA_STT_MODEL", str(Path(__file__).resolve().parent / "models")))
    parser.add_argument("--profile", default=os.getenv("STT_PROFILE") or "torch-fp32",
                        help=f"runtime tuning profile: {', '.join(profile_names())} (also STT_PROFILE)")
    parser.add_argument("--device", default=None,
                        help="torch device (auto, cuda:0, cpu); auto picks CUDA when available, else CPU; default "
                             "from profile (also STT_DEVICE)")
    parser.add_argument("--backend", choices=BACKENDS, default=None,
                        help="torch (PyTorch SenseVoice, CUDA/CPU) or ggml (SenseVoice.cpp Vulkan/CPU); default from "
                             "profile (also STT_BACKEND)")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default=None,
                        help="torch backend model compute precision (fp16 only on CUDA; slow on Pascal; ignored by "
                             "ggml); default from profile (also STT_PRECISION)")
    parser.add_argument("--weight-quant", choices=("off", "half", "int8"), default=None,
                        help="torch backend weight-only quantization keeping FP32 compute: off, half or int8 "
                             "(int8 = much less VRAM, similar speed; ignored by ggml); default from profile "
                             "(also STT_WEIGHT_QUANT)")
    parser.add_argument("--threads", type=int, default=None,
                        help="worker threads (torch: torch.set_num_threads; ggml: -t); default from profile/auto")
    parser.add_argument("--ggml-bin", default=os.getenv("STT_GGML_BIN", str(default_worker_path(ROOT))),
                        help="sense-voice-worker binary (built by scripts/setup_stt_ggml.py)")
    parser.add_argument("--ggml-model", default=os.getenv("STT_GGML_MODEL", str(default_model_path(ROOT))),
                        help="SenseVoice GGUF model for the ggml backend")
    parser.add_argument("--ggml-gpu", action=argparse.BooleanOptionalAction, default=None,
                        help="use the Vulkan GPU in the ggml backend (default: from profile/env; --no-ggml-gpu "
                             "forces CPU)")
    parser.add_argument("--ggml-flash-attn", action=argparse.BooleanOptionalAction, default=None,
                        help="enable ggml flash attention in the ggml backend (default from profile/env)")
    args = parser.parse_args(argv)
    try:
        resolved = resolve_stt_tuning(args)
    except ValueError as error:
        parser.error(str(error))
    args.profile = resolved.profile.name
    args.backend = resolved.backend
    args.device = resolved.device
    args.precision = resolved.precision
    args.weight_quant = resolved.weight_quant
    args.threads = resolved.threads
    args.ggml_gpu = resolved.ggml_gpu
    args.ggml_flash_attn = resolved.ggml_flash_attn
    global app
    tuning: dict = {"threads": args.threads}
    ggml_command: list = []
    ggml_device = "vulkan"
    if args.backend == "ggml":
        ggml_command = [args.ggml_bin, "--model", args.ggml_model]
        if args.threads:
            ggml_command += ["--threads", str(args.threads)]
        if not args.ggml_gpu:
            ggml_command.append("--no-gpu")
            ggml_device = "cpu"
        if args.ggml_flash_attn:
            ggml_command.append("--flash-attn")
        tuning.update({"gpu": bool(args.ggml_gpu), "flash_attn": bool(args.ggml_flash_attn)})
    else:
        if args.weight_quant != "off" and args.precision != "fp32":
            parser.error("--weight-quant requires --precision fp32 (weight-only quantization keeps FP32 compute)")
        tuning.update({"precision": args.precision, "weight_quant": args.weight_quant})
    model = args.ggml_model if args.backend == "ggml" else args.model
    app = create_app(model=model, device=args.device, backend=args.backend, tuning=tuning,
                     ggml_command=ggml_command, ggml_device=ggml_device)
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
