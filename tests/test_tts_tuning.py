"""TTS tuning env defaults (GPT-SoVITS voice server) parsed by parse_args; CLI flags still win."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("openamika_voice_server_tuning", ROOT / "vendor" / "tts-engine" / "main.py")
voice = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = voice
_spec.loader.exec_module(voice)


def test_defaults_unchanged_without_env(monkeypatch):
    for name in ("TTS_DEVICE", "TTS_HALF", "TTS_BATCH_SIZE", "TTS_CUDA_GRAPH", "TTS_THREADS", "TTS_REF_MAX_S"):
        monkeypatch.delenv(name, raising=False)
    args = voice.parse_args([])
    assert args.device == "auto"
    assert args.half is None
    assert args.batch_size == 4
    assert args.no_cuda_graph is False
    assert args.threads is None
    assert args.ref_max_s == voice.DEFAULT_REF_MAX_S


def test_env_sets_tuning_defaults(monkeypatch):
    monkeypatch.setenv("TTS_DEVICE", "cpu")
    monkeypatch.setenv("TTS_HALF", "0")
    monkeypatch.setenv("TTS_BATCH_SIZE", "1")
    monkeypatch.setenv("TTS_CUDA_GRAPH", "0")
    monkeypatch.setenv("TTS_THREADS", "6")
    monkeypatch.setenv("TTS_REF_MAX_S", "10")
    args = voice.parse_args([])
    assert args.device == "cpu"
    assert args.half is False
    assert args.batch_size == 1
    assert args.no_cuda_graph is True
    assert args.threads == 6
    assert args.ref_max_s == 10.0


def test_cli_overrides_environment(monkeypatch):
    monkeypatch.setenv("TTS_DEVICE", "cpu")
    monkeypatch.setenv("TTS_HALF", "0")
    monkeypatch.setenv("TTS_BATCH_SIZE", "1")
    monkeypatch.setenv("TTS_CUDA_GRAPH", "0")
    monkeypatch.setenv("TTS_THREADS", "2")
    args = voice.parse_args(["--device", "cuda:1", "--half", "--batch-size", "3", "--no-cuda-graph",
                             "--threads", "8"])
    assert args.device == "cuda:1"
    assert args.half is True
    assert args.batch_size == 3
    assert args.no_cuda_graph is True
    assert args.threads == 8


def test_blank_or_invalid_env(monkeypatch):
    monkeypatch.setenv("TTS_HALF", "")
    monkeypatch.setenv("TTS_THREADS", "")
    monkeypatch.delenv("TTS_BATCH_SIZE", raising=False)
    monkeypatch.delenv("TTS_CUDA_GRAPH", raising=False)
    args = voice.parse_args([])
    assert args.half is None and args.threads is None
    monkeypatch.setenv("TTS_THREADS", "0")
    with pytest.raises(SystemExit):
        voice.parse_args([])
    monkeypatch.setenv("TTS_THREADS", "4")
    monkeypatch.setenv("TTS_REF_MAX_S", "not-a-number")
    with pytest.raises(ValueError, match="TTS_REF_MAX_S"):
        voice.parse_args([])
