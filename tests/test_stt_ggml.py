"""STT ggml backend: persistent SenseVoice.cpp worker protocol over stdio (no model needed for these tests)."""
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "speech"))
import asr_engine  # noqa: E402
import ggml_engine  # noqa: E402

WORKER = textwrap.dedent(
    """
    import json, struct, sys
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    while True:
        head = inp.read(4)
        if not head or len(head) < 4:
            break
        n = struct.unpack("<I", head)[0]
        if n == 0:
            break
        data = inp.read(n)
        if len(data) == 2:
            reply = {"error": "PCM16 audio must have an even number of bytes"}
        elif data and all(b == 0 for b in data):
            reply = {"raw": "<|zh|><|NEUTRAL|>你好"}
        else:
            reply = {"raw": "<|en|><|HAPPY|>hello " + str(len(data))}
        out.write((json.dumps(reply) + "\\n").encode("utf-8"))
        out.flush()
    """
)


def make_engine():
    return ggml_engine.GgmlSenseVoiceEngine([sys.executable, "-u", "-c", WORKER], device="vulkan")


def test_ggml_engine_roundtrip_keeps_raw_tags():
    engine = make_engine()
    try:
        audio = np.full(800, 0.25, dtype=np.float32)      # 1600 bytes of PCM16
        clean, raw = engine.transcribe(audio)
        assert raw == "<|en|><|HAPPY|>hello 1600"
        assert clean == "hello 1600"
        assert asr_engine.language_tag(raw) == "en"
        clean2, raw2 = engine.transcribe(np.zeros(800, dtype=np.float32))
        assert raw2 == "<|zh|><|NEUTRAL|>你好" and clean2 == "你好"
    finally:
        engine.close()


def test_ggml_engine_reports_worker_errors_and_restarts():
    engine = make_engine()
    try:
        assert engine.transcribe(np.zeros(0, dtype=np.float32)) == ("", "")
        with pytest.raises(RuntimeError, match="even number"):
            engine.transcribe(np.array([0.1, 0.2], dtype=np.float32)[:1])
        # the worker is still alive after a handled error
        clean, _ = engine.transcribe(np.ones(100, dtype=np.float32))
        assert clean == "hello 200"
    finally:
        engine.close()


def test_ggml_engine_reports_missing_worker():
    engine = ggml_engine.GgmlSenseVoiceEngine([sys.executable, "-c", "import sys; sys.exit(0)"])
    try:
        with pytest.raises(RuntimeError, match="worker"):
            engine.transcribe(np.ones(10, dtype=np.float32))
    finally:
        engine.close()


def test_resolve_torch_device_auto():
    assert asr_engine.resolve_torch_device("auto", True) == "cuda:0"
    assert asr_engine.resolve_torch_device("auto", False) == "cpu"
    assert asr_engine.resolve_torch_device("cpu", True) == "cpu"
    assert asr_engine.resolve_torch_device("cuda:1", False) == "cuda:1"
    assert asr_engine.resolve_torch_device("", False) == "cpu"
