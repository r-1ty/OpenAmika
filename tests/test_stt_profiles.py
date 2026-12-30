"""STT runtime profile resolution (speech/stt_profiles.py)."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "speech"))
_spec = importlib.util.spec_from_file_location("openamika_stt_profiles", ROOT / "speech" / "stt_profiles.py")
stt_profiles = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = stt_profiles
_spec.loader.exec_module(stt_profiles)

STT_ENV = ("STT_PROFILE", "STT_BACKEND", "STT_DEVICE", "STT_PRECISION", "STT_WEIGHT_QUANT",
           "STT_THREADS", "STT_GGML_GPU", "STT_GGML_FLASH_ATTN")


def _args(**kw):
    base = dict(profile=None, backend=None, device=None, precision=None, weight_quant=None,
                threads=None, ggml_gpu=None, ggml_flash_attn=None)
    base.update(kw)
    return SimpleNamespace(**base)


def _env(monkeypatch, values):
    for name in STT_ENV:
        monkeypatch.delenv(name, raising=False)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def test_defaults_match_standalone_torch_behavior(monkeypatch):
    _env(monkeypatch, {})
    r = stt_profiles.resolve_stt_tuning(_args())
    assert r.profile.name == "torch-fp32"
    assert r.backend == "torch" and r.device == "auto" and r.precision == "fp32"
    assert r.weight_quant == "off" and r.threads is None
    assert r.ggml_gpu is True and r.ggml_flash_attn is False


def test_profiles_encapsulate_card_tuning(monkeypatch):
    _env(monkeypatch, {"STT_PROFILE": "pascal-fp32"})
    r = stt_profiles.resolve_stt_tuning(_args())
    assert r.backend == "torch" and r.device == "cuda:0" and r.precision == "fp32"
    assert r.weight_quant == "int8"

    _env(monkeypatch, {"STT_PROFILE": "vulkan"})
    r = stt_profiles.resolve_stt_tuning(_args())
    assert r.backend == "ggml" and r.device == "vulkan" and r.threads == 4 and r.ggml_gpu is True
    assert r.ggml_flash_attn is False

    _env(monkeypatch, {"STT_PROFILE": "cpu"})
    r = stt_profiles.resolve_stt_tuning(_args())
    assert r.backend == "ggml" and r.device == "cpu" and r.ggml_gpu is False


def test_cli_over_env_over_profile(monkeypatch):
    _env(monkeypatch, {"STT_PROFILE": "vulkan", "STT_BACKEND": "torch", "STT_DEVICE": "cuda:0",
                       "STT_PRECISION": "fp32", "STT_WEIGHT_QUANT": "int8", "STT_THREADS": "6"})
    env_r = stt_profiles.resolve_stt_tuning(_args())
    assert env_r.backend == "torch" and env_r.device == "cuda:0" and env_r.weight_quant == "int8"
    assert env_r.threads == 6
    cli_r = stt_profiles.resolve_stt_tuning(_args(profile="pascal-fp32", backend="torch",
                                                   precision="fp32", weight_quant="off",
                                                   device="cuda:1", threads=3,
                                                   ggml_gpu=False, ggml_flash_attn=True))
    assert cli_r.backend == "torch" and cli_r.device == "cuda:1" and cli_r.precision == "fp32"
    assert cli_r.weight_quant == "off" and cli_r.threads == 3
    assert cli_r.ggml_gpu is False and cli_r.ggml_flash_attn is True


def test_invalid_values_rejected(monkeypatch):
    _env(monkeypatch, {})
    with pytest.raises(ValueError, match="unknown STT profile"):
        stt_profiles.resolve_stt_tuning(_args(profile="nope"))
    with pytest.raises(ValueError, match="weight-only quantization"):
        stt_profiles.resolve_stt_tuning(_args(profile="torch-fp32", precision="fp16", weight_quant="int8"))
    with pytest.raises(ValueError, match="STT_THREADS"):
        _env(monkeypatch, {"STT_THREADS": "bad"})
        stt_profiles.resolve_stt_tuning(_args())
    _env(monkeypatch, {"STT_THREADS": "0"})
    with pytest.raises(ValueError, match="threads"):
        stt_profiles.resolve_stt_tuning(_args())
