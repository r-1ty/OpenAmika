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
    for name in ("TTS_DEVICE", "TTS_HALF", "TTS_BATCH_SIZE", "TTS_CUDA_GRAPH", "TTS_THREADS", "TTS_REF_MAX_S",
                 "TTS_PROMPT_CPU", "TTS_WEIGHT_QUANT", "TTS_WEIGHT_QUANT_SCOPE", "TTS_SDPA",
                 "TTS_FULL_STEP_GRAPH", "TTS_CUDA_FP32_FAST_PATH"):
        monkeypatch.delenv(name, raising=False)
    args = voice.parse_args([])
    assert args.device == "auto"
    assert args.half is None
    assert args.batch_size == 4
    assert args.no_cuda_graph is False
    assert args.threads is None
    assert args.ref_max_s == voice.DEFAULT_REF_MAX_S
    assert args.prompt_cpu is False
    assert args.weight_quant == "off"
    assert args.weight_quant_scope == "all"
    assert args.sdpa == "auto"
    assert args.full_step_graph is True
    assert args.cuda_fp32_fast_path is True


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


def test_pascal_runtime_options_from_env_and_cli(monkeypatch):
    monkeypatch.setenv("TTS_WEIGHT_QUANT", "int8")
    monkeypatch.setenv("TTS_WEIGHT_QUANT_SCOPE", "gpt")
    monkeypatch.setenv("TTS_PROMPT_CPU", "1")
    monkeypatch.setenv("TTS_SDPA", "math")
    monkeypatch.setenv("TTS_FULL_STEP_GRAPH", "0")
    monkeypatch.setenv("TTS_CUDA_FP32_FAST_PATH", "0")
    args = voice.parse_args([])
    assert args.weight_quant == "int8" and args.weight_quant_scope == "gpt"
    assert args.prompt_cpu is True and args.sdpa == "math" and args.full_step_graph is False
    assert args.cuda_fp32_fast_path is False
    args = voice.parse_args(["--weight-quant", "half", "--weight-quant-scope", "sovits", "--no-prompt-cpu",
                             "--sdpa", "default", "--full-step-graph", "--cuda-fp32-fast-path"])
    assert args.weight_quant == "half" and args.weight_quant_scope == "sovits"
    assert args.prompt_cpu is False and args.sdpa == "default" and args.full_step_graph is True
    assert args.cuda_fp32_fast_path is True
    monkeypatch.setenv("TTS_WEIGHT_QUANT", "int4")
    with pytest.raises(SystemExit):
        voice.parse_args([])
    monkeypatch.setenv("TTS_WEIGHT_QUANT", "off")
    monkeypatch.setenv("TTS_SDPA", "slow")
    with pytest.raises(SystemExit):
        voice.parse_args([])


def test_freeze_vits_weight_norm_materializes_weights_once():
    from types import SimpleNamespace

    class Dec:
        calls = 0

        def remove_weight_norm(self):
            self.calls += 1
            print("Removing weight norm...")

    dec = Dec()
    tts = SimpleNamespace(vits_model=SimpleNamespace(dec=dec))
    voice.VoiceEngine._freeze_vits_weight_norm(tts)
    assert dec.calls == 1
    voice.VoiceEngine._freeze_vits_weight_norm(SimpleNamespace(vits_model=None))
    voice.VoiceEngine._freeze_vits_weight_norm(SimpleNamespace(vits_model=SimpleNamespace(dec=object())))


def test_sv_embedding_cache_is_per_reference_and_bounded():
    from collections import OrderedDict

    class FakeSV:
        def __init__(self):
            self.calls = 0

        def compute_embedding3(self, wav):
            self.calls += 1
            return f"emb-{self.calls}"

    sv = FakeSV()
    engine = voice.VoiceEngine.__new__(voice.VoiceEngine)
    engine.PROMPT_CACHE_SIZE = 2
    engine._sv_embedding_cache = OrderedDict()
    engine._sv_cache_installed_id = 0
    engine._install_sv_embedding_cache(type("TTS", (), {"sv_model": sv})())
    first, second, third = object(), object(), object()
    assert sv.compute_embedding3(first) == "emb-1"
    assert sv.compute_embedding3(first) == "emb-1"          # cache hit, no second encoder call
    assert sv.compute_embedding3(second) == "emb-2"
    assert sv.compute_embedding3(third) == "emb-3"          # evicts first, cache stays bounded
    assert len(engine._sv_embedding_cache) == 2
    assert sv.calls == 3
