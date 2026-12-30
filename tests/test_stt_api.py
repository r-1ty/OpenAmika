"""The standalone STT service (speech/stt_api.py): contract, token auth, loopback-only fallback, PCM conversion."""
import copy
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
from starlette.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "speech"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import asr_engine  # noqa: E402
import service_token  # noqa: E402
import stt_api  # noqa: E402

TOKEN = "test-service-token"


class FakeEngine:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio_np, *, language="auto", use_itn=True):
        self.calls.append((len(audio_np), language, use_itn))
        return "hello world", "<|en|><|\u00a0HAPPY|>hello world"


def pcm(seconds=0.05):
    samples = int(16000 * seconds)
    return (np.zeros(samples, dtype="<i2")).tobytes()


def test_pcm_roundtrip_and_tag_helpers():
    audio = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
    raw = asr_engine.float32_to_pcm16(audio)
    back = asr_engine.pcm16_to_float32(raw)
    assert np.allclose(back, np.clip(audio, -1, 1), atol=1e-3)
    assert asr_engine.strip_tags("<|en|><|\u00a0HAPPY|>hello") == "hello"
    assert asr_engine.language_tag("<|zh|><|\u00a0SAD|>text") == "zh"
    assert asr_engine.language_tag("<|en|>text") == "en"
    assert asr_engine.language_tag("no tags") is None


def test_health_answers_without_a_token_and_reports_the_engine():
    app = stt_api.create_app(engine=FakeEngine(), token=TOKEN, model="sense", device="cpu")
    with TestClient(app) as client:
        body = client.get("/health").json()
    assert body["status"] == "ok" and body["component"] == "stt"
    assert body["model"] == "sense" and body["device"] == "cpu" and body["model_loaded"] is True
    assert body["backend"] == "torch"


def test_health_reports_backend_and_tuning():
    app = stt_api.create_app(engine=FakeEngine(), token=TOKEN, model="q8.gguf", device="vulkan", backend="ggml",
                             tuning={"threads": 4, "flash_attn": True, "gpu": True, "precision": None})
    with TestClient(app) as client:
        body = client.get("/health").json()
    assert body["backend"] == "ggml" and body["device"] == "vulkan"
    assert body["threads"] == 4 and body["flash_attn"] is True and body["gpu"] is True
    assert "precision" not in body


def test_health_reports_weight_quant():
    app = stt_api.create_app(engine=FakeEngine(), token=TOKEN, tuning={"precision": "fp32", "weight_quant": "int8"})
    with TestClient(app) as client:
        body = client.get("/health").json()
    assert body["weight_quant"] == "int8" and body["precision"] == "fp32"


def test_resolve_torch_device_auto():
    assert asr_engine.resolve_torch_device("auto", True) == "cuda:0"
    assert asr_engine.resolve_torch_device("auto", False) == "cpu"
    assert asr_engine.resolve_torch_device("cuda:1", False) == "cuda:1"
    assert asr_engine.resolve_torch_device("", True) == "cuda:0"


def test_asr_requires_the_service_token_when_configured():
    engine = FakeEngine()
    app = stt_api.create_app(engine=engine, token=TOKEN)
    with TestClient(app) as client:
        assert client.post("/asr", content=pcm()).status_code == 403
        assert client.post("/asr", content=pcm(), headers={service_token.TOKEN_HEADER: "wrong"}).status_code == 403
        ok = client.post("/asr", content=pcm(), headers={service_token.TOKEN_HEADER: TOKEN})
    assert ok.status_code == 200
    body = ok.json()
    assert body["text"] == "hello world"
    assert body["raw"].startswith("<|en|>")
    assert body["lang"] == "en"
    assert body["duration_ms"] == 50
    assert engine.calls == [(800, "auto", True)]


def test_without_a_token_only_loopback_clients_are_served():
    app = stt_api.create_app(engine=FakeEngine(), token="")
    refused = TestClient(app, client=("192.168.1.50", 50000))
    allowed = TestClient(app, client=("127.0.0.1", 50000))
    with refused as client:
        assert client.post("/asr", content=pcm()).status_code == 403
    with allowed as client:
        assert client.post("/asr", content=pcm()).status_code == 200


def test_bad_requests_are_rejected_before_inference():
    engine = FakeEngine()
    app = stt_api.create_app(engine=engine, token=TOKEN)
    headers = {service_token.TOKEN_HEADER: TOKEN}
    with TestClient(app) as client:
        assert client.post("/asr", content=b"", headers=headers).status_code == 400
        assert client.post("/asr", content=b"\x00\x01\x02", headers=headers).status_code == 400
        assert client.post("/asr", content=pcm(), headers={**headers, "Content-Type": "text/plain"}).status_code == 415
        huge = b"\x00\x00" * (stt_api.MAX_PCM_BYTES // 2), 
        assert client.post("/asr", content=huge[0] + b"\x00\x00", headers=headers).status_code == 413
    assert engine.calls == []


def test_an_unloaded_engine_answers_503_not_500():
    class Broken(FakeEngine):
        def transcribe(self, *a, **k):
            raise RuntimeError("cuda gone")

    app = stt_api.create_app(engine=Broken(), token=TOKEN)
    with TestClient(app) as client:
        r = client.post("/asr", content=pcm(), headers={service_token.TOKEN_HEADER: TOKEN})
    assert r.status_code == 500 and "cuda gone" in r.json()["detail"]


def test_gateway_asr_remote_calls_the_service_over_http():
    import ast
    import asyncio
    import logging
    import socket
    import threading
    import time

    import aiohttp
    import uvicorn

    source = ROOT / "speech" / "api.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    nodes = [copy.deepcopy(n) for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in ("_service_headers", "_asr_remote")]
    assert len(nodes) == 2

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    app = stt_api.create_app(engine=FakeEngine(), token=TOKEN)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        assert server.started

        def namespace(token):
            space = {"aiohttp": aiohttp, "logger": logging.getLogger("test"), "STT_URL": f"http://127.0.0.1:{port}",
                     "SERVICE_TOKEN": token, "service_token": service_token, "np": np, "Tuple": Tuple,
                     "float32_to_pcm16": asr_engine.float32_to_pcm16}
            exec(compile(ast.Module(nodes, type_ignores=[]), "<gateway>", "exec"), space)
            return space

        ok = namespace(TOKEN)
        audio = np.zeros(800, dtype=np.float32)
        assert asyncio.run(ok["_asr_remote"](audio)) == ("hello world", "<|en|><|\u00a0HAPPY|>hello world")
        wrong = namespace("wrong")
        with pytest.raises(RuntimeError):
            asyncio.run(wrong["_asr_remote"](audio))
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_ipv6_loopback_and_mapped_loopback_count_as_local_without_a_token():
    assert service_token.is_loopback_peer("::1") and service_token.is_loopback_peer("0:0:0:0:0:0:0:1")
    assert service_token.is_loopback_peer("::ffff:127.0.0.1") and service_token.is_loopback_peer("::1%lo")
    assert not service_token.is_loopback_peer("2001:db8::1")
    app = stt_api.create_app(engine=FakeEngine(), token="")
    for peer in ("::1", "0:0:0:0:0:0:0:1", "::ffff:127.0.0.1"):
        with TestClient(app, client=(peer, 50000)) as client:
            assert client.post("/asr", content=pcm()).status_code == 200, peer
    with TestClient(app, client=("2001:db8::1", 50000)) as client:
        assert client.post("/asr", content=pcm()).status_code == 403
