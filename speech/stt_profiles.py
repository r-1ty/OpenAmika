"""Runtime tuning profiles for the standalone STT service.

The deployment profile selects a named STT profile and carries only deployment-specific path/token settings; explicit
CLI flags and environment variables still override the selected profile.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional


def _env_bool(name: str, env: Mapping[str, str]) -> Optional[bool]:
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return None
    value = str(raw).strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    return None


def _env_number(name: str, cast: Any, env: Mapping[str, str]) -> Any:
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return None
    try:
        return cast(str(raw).strip())
    except ValueError:
        raise ValueError(f"{name} must be a number (got {raw!r})") from None


def _env_str(name: str, env: Mapping[str, str]) -> Optional[str]:
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return None
    return str(raw).strip().lower()


@dataclass(frozen=True)
class STTProfile:
    name: str
    description: str
    hardware: str
    backend: str
    device: str
    precision: str
    weight_quant: str
    threads: Optional[int] = None
    ggml_gpu: bool = True
    ggml_flash_attn: bool = False


_DEFAULT = STTProfile(
    name="torch-fp32",
    description="PyTorch SenseVoice, FP32, uncompressed weights",
    hardware="CUDA or CPU (standalone default)",
    backend="torch",
    device="auto",
    precision="fp32",
    weight_quant="off",
)

STT_PROFILES: dict[str, STTProfile] = {
    _DEFAULT.name: _DEFAULT,
    "cuda-fp32": STTProfile(
        name="cuda-fp32",
        description="PyTorch SenseVoice on CUDA, FP32, uncompressed weights",
        hardware="NVIDIA Turing / RTX 20xx and newer (sm_75+)",
        backend="torch",
        device="cuda:0",
        precision="fp32",
        weight_quant="off",
    ),
    "pascal-fp32": STTProfile(
        name="pascal-fp32",
        description="PyTorch SenseVoice on legacy CUDA, FP32 compute with int8-stored weights",
        hardware="NVIDIA Maxwell / Pascal / Volta (GTX 9xx/10xx)",
        backend="torch",
        device="cuda:0",
        precision="fp32",
        weight_quant="int8",
    ),
    "vulkan": STTProfile(
        name="vulkan",
        description="SenseVoice.cpp ggml Vulkan worker, q8_0 GGUF",
        hardware="Any Vulkan GPU (Polaris gfx803, older AMD/Intel, GTX 10 alternative)",
        backend="ggml",
        device="vulkan",
        precision="fp32",
        weight_quant="off",
        threads=4,
        ggml_gpu=True,
        ggml_flash_attn=False,
    ),
    "cpu": STTProfile(
        name="cpu",
        description="SenseVoice.cpp ggml CPU worker",
        hardware="No usable GPU (CPU-only host)",
        backend="ggml",
        device="cpu",
        precision="fp32",
        weight_quant="off",
        threads=4,
        ggml_gpu=False,
        ggml_flash_attn=False,
    ),
}


@dataclass(frozen=True)
class ResolvedSTTTuning:
    profile: STTProfile
    backend: str
    device: str
    precision: str
    weight_quant: str
    threads: Optional[int]
    ggml_gpu: bool
    ggml_flash_attn: bool


def profile_names() -> tuple[str, ...]:
    return tuple(STT_PROFILES)


def resolve_stt_tuning(args: Any, env: Optional[Mapping[str, str]] = None) -> ResolvedSTTTuning:
    env = os.environ if env is None else env
    requested = str(getattr(args, "profile", None) or env.get("STT_PROFILE") or _DEFAULT.name).strip().lower()
    try:
        profile = STT_PROFILES[requested]
    except KeyError:
        raise ValueError(f"unknown STT profile {requested!r}; choose from: {', '.join(STT_PROFILES)}") from None

    def pick(cli_value: Any, env_name: str, default: Any) -> Any:
        if cli_value is not None:
            return cli_value
        value = _env_str(env_name, env)
        return default if value is None else value

    backend = str(pick(getattr(args, "backend", None), "STT_BACKEND", profile.backend)).lower()
    if backend not in ("torch", "ggml"):
        raise ValueError("STT backend must be one of torch, ggml")
    device = str(pick(getattr(args, "device", None), "STT_DEVICE", profile.device)).lower()
    precision = str(pick(getattr(args, "precision", None), "STT_PRECISION", profile.precision)).lower()
    if precision not in ("fp32", "fp16"):
        raise ValueError("STT precision must be fp32 or fp16")
    weight_quant = str(pick(getattr(args, "weight_quant", None), "STT_WEIGHT_QUANT",
                            profile.weight_quant)).lower()
    if weight_quant not in ("off", "half", "int8"):
        raise ValueError("STT weight_quant must be one of off, half, int8")
    if backend == "torch" and weight_quant != "off" and precision != "fp32":
        raise ValueError("weight-only quantization (half/int8) keeps FP32 compute; leave precision fp32")

    def bool_pick(cli_value: Any, env_name: str, default: bool) -> bool:
        if cli_value is not None:
            return bool(cli_value)
        env_value = _env_bool(env_name, env)
        return default if env_value is None else env_value

    ggml_gpu = bool_pick(getattr(args, "ggml_gpu", None), "STT_GGML_GPU", profile.ggml_gpu)
    ggml_flash = bool_pick(getattr(args, "ggml_flash_attn", None), "STT_GGML_FLASH_ATTN", profile.ggml_flash_attn)

    threads = getattr(args, "threads", None)
    if threads is None:
        threads = _env_number("STT_THREADS", int, env)
    if threads is None:
        threads = profile.threads
    if threads is not None:
        threads = int(threads)
        if threads < 1:
            raise ValueError("STT threads must be 1 or more")

    return ResolvedSTTTuning(
        profile=profile,
        backend=backend,
        device=device,
        precision=precision,
        weight_quant=weight_quant,
        threads=threads,
        ggml_gpu=ggml_gpu,
        ggml_flash_attn=ggml_flash,
    )
