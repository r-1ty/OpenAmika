"""TTS tuning profiles and CLI/env overrides (GPT-SoVITS voice server)."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("openamika_voice_server_tuning", ROOT / "vendor" / "tts-engine" / "main.py")
voice = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = voice
_spec.loader.exec_module(voice)

TUNING_ENV = (
    "TTS_PROFILE", "TTS_DEVICE", "TTS_HALF", "TTS_BATCH_SIZE", "TTS_CUDA_GRAPH", "TTS_THREADS",
    "TTS_PROMPT_CPU", "TTS_WEIGHT_QUANT", "TTS_WEIGHT_QUANT_SCOPE", "TTS_SDPA",
    "TTS_FULL_STEP_GRAPH", "TTS_CUDA_FP32_FAST_PATH", "TTS_REF_MAX_S",
)


def clear_env(monkeypatch):
    for name in TUNING_ENV:
        monkeypatch.delenv(name, raising=False)


def test_parse_args_leaves_profile_options_as_overrides(monkeypatch):
    clear_env(monkeypatch)
    args = voice.parse_args([])
    assert args.device == "auto"
    assert args.profile == "auto"
    assert args.half is None
    assert args.batch_size is None
    assert args.no_cuda_graph is None
    assert args.threads is None
    assert args.ref_max_s == voice.DEFAULT_REF_MAX_S
    assert args.prompt_cpu is None
    assert args.weight_quant is None
    assert args.weight_quant_scope is None
    assert args.sdpa is None
    assert args.full_step_graph is None
    assert args.cuda_fp32_fast_path is None


def test_device_and_non_profile_env_still_parse(monkeypatch):
    clear_env(monkeypatch)
    monkeypatch.setenv("TTS_DEVICE", "cpu")
    monkeypatch.setenv("TTS_PROFILE", "pascal-fp32")
    monkeypatch.setenv("TTS_REF_MAX_S", "10")
    args = voice.parse_args([])
    assert args.device == "cpu"
    assert args.profile == "pascal-fp32"
    assert args.ref_max_s == 10.0


def test_auto_profile_selects_by_device_and_compute_capability(monkeypatch):
    clear_env(monkeypatch)
    args = voice.parse_args([])
    pascal = voice.resolve_tuning(args, "cuda", (6, 1))
    assert pascal.profile.name == "pascal-fp32"
    assert pascal.half is False and pascal.batch_size == 4 and pascal.prompt_cpu is False
    assert pascal.sdpa == "math" and pascal.sdpa_math is True
    assert pascal.fast_path == "triton_fp32" and pascal.kernel_tuning is not None
    assert pascal.kernel_tuning.name == "pascal"
    assert pascal.cuda_graph is True and pascal.full_step_graph is True
    assert pascal.weight_quant == "off" and pascal.weight_quant_scope == "all"

    turing = voice.resolve_tuning(args, "cuda", (7, 5))
    assert turing.profile.name == "turing-fp16"
    assert turing.half is True and turing.batch_size == 4
    assert turing.sdpa == "default" and turing.sdpa_math is False
    assert turing.fast_path is None and turing.kernel_tuning is None
    assert turing.cuda_graph is True and turing.full_step_graph is True

    cpu = voice.resolve_tuning(args, "cpu", None)
    assert cpu.profile.name == "cpu"
    assert cpu.half is False and cpu.batch_size == 1
    assert cpu.cuda_graph is False and cpu.full_step_graph is False
    assert cpu.fast_path is None


def test_resolution_precedence_cli_then_env_then_profile(monkeypatch):
    clear_env(monkeypatch)
    # Environment overrides profile defaults.
    monkeypatch.setenv("TTS_PROFILE", "pascal-fp32")
    monkeypatch.setenv("TTS_HALF", "0")
    monkeypatch.setenv("TTS_BATCH_SIZE", "2")
    monkeypatch.setenv("TTS_PROMPT_CPU", "1")
    monkeypatch.setenv("TTS_CUDA_GRAPH", "0")
    monkeypatch.setenv("TTS_SDPA", "default")
    monkeypatch.setenv("TTS_FULL_STEP_GRAPH", "0")
    monkeypatch.setenv("TTS_WEIGHT_QUANT", "int8")
    monkeypatch.setenv("TTS_WEIGHT_QUANT_SCOPE", "gpt")
    monkeypatch.setenv("TTS_THREADS", "6")
    args = voice.parse_args([])
    env_resolved = voice.resolve_tuning(args, "cuda", (8, 0))
    assert env_resolved.profile.name == "pascal-fp32"  # explicit profile wins over auto detection
    assert env_resolved.half is False and env_resolved.batch_size == 2 and env_resolved.prompt_cpu is True
    assert env_resolved.cuda_graph is False and env_resolved.sdpa == "default" and env_resolved.sdpa_math is False
    assert env_resolved.full_step_graph is False
    assert env_resolved.weight_quant == "int8" and env_resolved.weight_quant_scope == "gpt"
    assert env_resolved.threads == 6
    # TTS_HALF=0 overrides a profile whose default is fp16.
    monkeypatch.setenv("TTS_PROFILE", "turing-fp16")
    monkeypatch.setenv("TTS_WEIGHT_QUANT", "off")
    assert voice.resolve_tuning(voice.parse_args([]), "cuda", (8, 0)).half is False

    cli = voice.parse_args([
        "--device", "cuda:0", "--profile", "pascal-fp32", "--no-half", "--batch-size", "3",
        "--no-prompt-cpu", "--sdpa", "math", "--full-step-graph", "--threads", "8",
        "--weight-quant", "off", "--weight-quant-scope", "all", "--no-cuda-fp32-fast-path",
    ])
    cli_resolved = voice.resolve_tuning(cli, "cuda", (6, 1))
    assert cli_resolved.half is False and cli_resolved.batch_size == 3 and cli_resolved.prompt_cpu is False
    assert cli_resolved.sdpa == "math" and cli_resolved.sdpa_math is True
    assert cli_resolved.full_step_graph is True and cli_resolved.threads == 8
    assert cli_resolved.weight_quant == "off" and cli_resolved.weight_quant_scope == "all"
    assert cli_resolved.fast_path is None


def test_fast_path_and_sdpa_overrides(monkeypatch):
    clear_env(monkeypatch)
    args = voice.parse_args(["--profile", "pascal-fp32", "--no-cuda-fp32-fast-path"])
    resolved = voice.resolve_tuning(args, "cuda", (6, 1))
    assert resolved.fast_path is None and resolved.kernel_tuning is None
    monkeypatch.setenv("TTS_CUDA_FP32_FAST_PATH", "0")
    args = voice.parse_args(["--profile", "pascal-fp32"])
    assert voice.resolve_tuning(args, "cuda", (6, 1)).fast_path is None
    # A Turing profile is fp16 by default (fast path off), but an explicit FP32 override and fast-path flag enable the
    # generic Triton FP32 backend.
    clear_env(monkeypatch)
    args = voice.parse_args(["--profile", "turing-fp16", "--no-half", "--cuda-fp32-fast-path"])
    resolved = voice.resolve_tuning(args, "cuda", (8, 0))
    assert resolved.fast_path == "triton_fp32"
    assert resolved.kernel_tuning is not None and resolved.kernel_tuning.name == "generic"
    # auto SDPA still uses capability as before.
    args = voice.parse_args(["--profile", "pascal-fp32", "--sdpa", "auto"])
    assert voice.resolve_tuning(args, "cuda", (6, 1)).sdpa_math is True
    assert voice.resolve_tuning(args, "cuda", (7, 5)).sdpa_math is False


def test_invalid_profile_and_env_values(monkeypatch):
    clear_env(monkeypatch)
    args = voice.parse_args([])
    monkeypatch.setenv("TTS_PROFILE", "not-a-profile")
    with pytest.raises(ValueError, match="unknown TTS profile"):
        voice.resolve_tuning(voice.parse_args([]), "cuda", (6, 1))
    monkeypatch.delenv("TTS_PROFILE")
    monkeypatch.setenv("TTS_WEIGHT_QUANT", "int4")
    with pytest.raises(ValueError, match="TTS_WEIGHT_QUANT"):
        voice.resolve_tuning(args, "cuda", (6, 1))
    monkeypatch.setenv("TTS_WEIGHT_QUANT", "off")
    monkeypatch.setenv("TTS_SDPA", "slow")
    with pytest.raises(ValueError, match="TTS_SDPA"):
        voice.resolve_tuning(args, "cuda", (6, 1))
    monkeypatch.setenv("TTS_SDPA", "default")
    monkeypatch.setenv("TTS_THREADS", "0")
    with pytest.raises(ValueError, match="threads"):
        voice.resolve_tuning(args, "cuda", (6, 1))
    monkeypatch.setenv("TTS_THREADS", "4")
    monkeypatch.setenv("TTS_BATCH_SIZE", "0")
    with pytest.raises(ValueError, match="batch_size"):
        voice.resolve_tuning(args, "cuda", (6, 1))


def test_cli_invalid_values_still_fail_in_argparse(monkeypatch):
    clear_env(monkeypatch)
    with pytest.raises(SystemExit):
        voice.parse_args(["--weight-quant", "int4"])
    with pytest.raises(SystemExit):
        voice.parse_args(["--sdpa", "slow"])
    with pytest.raises(SystemExit):
        voice.parse_args(["--threads", "0"])
    with pytest.raises(SystemExit):
        voice.parse_args(["--batch-size", "0"])
    monkeypatch.setenv("TTS_REF_MAX_S", "not-a-number")
    with pytest.raises(ValueError, match="TTS_REF_MAX_S"):
        voice.parse_args([])


def test_weight_quant_requires_fp32(monkeypatch):
    clear_env(monkeypatch)
    monkeypatch.setenv("TTS_HALF", "1")
    monkeypatch.setenv("TTS_WEIGHT_QUANT", "int8")
    args = voice.parse_args([])
    with pytest.raises(ValueError, match="weight-only quantization"):
        voice.resolve_tuning(args, "cuda", (6, 1))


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
