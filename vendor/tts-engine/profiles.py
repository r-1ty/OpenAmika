"""Runtime tuning profiles for the OpenAmika voice engine.

A profile is the card-generation default for the server: precision, batching, attention backend, CUDA-graph
installers and the accelerator/kernel tuning. Deployment profiles choose one of these names and add only their
deployment-specific overrides (device, VRAM-driven batch size or prompt-encoder placement, thread count).

Resolution order is CLI > environment > profile > built-in fallback. ``TTS_PROFILE=auto`` selects a profile from
the CUDA compute capability (or CPU/MPS when no CUDA device is in use).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional

from accel.tuning import KernelTuning, select_tuning


def env_bool(name: str, env: Optional[Mapping[str, str]] = None) -> Optional[bool]:
    """Parse a boolean tuning env var (1/true/yes/on, 0/false/no/off); None when unset/blank/unknown."""
    source = os.environ if env is None else env
    raw = source.get(name)
    if raw is None or not str(raw).strip():
        return None
    value = str(raw).strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    return None


def env_number(name: str, cast: Any, default: Any = None, env: Optional[Mapping[str, str]] = None) -> Any:
    """Numeric tuning env var; default when unset or blank. Raises ValueError naming the env var when invalid."""
    source = os.environ if env is None else env
    raw = source.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return cast(str(raw).strip())
    except ValueError:
        raise ValueError(f"{name} must be a number (got {raw!r})") from None


@dataclass(frozen=True)
class TTSProfile:
    name: str
    description: str
    hardware: str
    half: bool
    batch_size: int
    prompt_cpu: bool
    sdpa: str
    cuda_graph: bool
    full_step_graph: bool
    fast_path: Optional[str] = None
    kernel_tuning: Optional[str] = None
    weight_quant: str = "off"
    weight_quant_scope: str = "all"
    min_compute_cap: Optional[tuple[int, int]] = None
    max_compute_cap: Optional[tuple[int, int]] = None


def _profile(base: TTSProfile, **changes: Any) -> TTSProfile:
    return replace(base, **changes)


_LEGACY_CUDA = TTSProfile(
    name="pascal-fp32",
    description="FP32 CUDA with the fused Triton AR-decoder fast path, batch 4, math SDPA",
    hardware="NVIDIA Maxwell/Pascal (sm_50-6.x)",
    half=False,
    batch_size=4,
    prompt_cpu=False,
    sdpa="math",
    cuda_graph=True,
    full_step_graph=True,
    fast_path="triton_fp32",
    kernel_tuning="pascal",
    weight_quant="off",
    weight_quant_scope="all",
    min_compute_cap=(5, 0),
    max_compute_cap=(7, 0),
)

TTS_PROFILES: dict[str, TTSProfile] = {
    _LEGACY_CUDA.name: _LEGACY_CUDA,
    "volta-fp32": _profile(
        _LEGACY_CUDA,
        name="volta-fp32",
        hardware="NVIDIA Volta (sm_70)",
        min_compute_cap=(7, 0),
        max_compute_cap=(7, 5),
    ),
    "turing-fp16": TTSProfile(
        name="turing-fp16",
        description="FP16 CUDA, batch 4, CUDA graphs, default SDPA",
        hardware="NVIDIA Turing / RTX 20xx and newer (sm_75+)",
        half=True,
        batch_size=4,
        prompt_cpu=False,
        sdpa="default",
        cuda_graph=True,
        full_step_graph=True,
        fast_path=None,
        kernel_tuning=None,
        weight_quant="off",
        weight_quant_scope="all",
        min_compute_cap=(7, 5),
        max_compute_cap=None,
    ),
    "cpu": TTSProfile(
        name="cpu",
        description="FP32 CPU (or MPS), batch 1, no CUDA graphs",
        hardware="CPU or Apple MPS",
        half=False,
        batch_size=1,
        prompt_cpu=False,
        sdpa="default",
        cuda_graph=False,
        full_step_graph=False,
        fast_path=None,
        kernel_tuning=None,
        weight_quant="off",
        weight_quant_scope="all",
    ),
}


@dataclass(frozen=True)
class ResolvedTuning:
    profile: TTSProfile
    half: bool
    batch_size: int
    prompt_cpu: bool
    sdpa: str
    sdpa_math: bool
    cuda_graph: bool
    full_step_graph: bool
    fast_path: Optional[str]
    kernel_tuning: Optional[KernelTuning]
    weight_quant: str
    weight_quant_scope: str
    threads: Optional[int]


def profile_names(include_auto: bool = True) -> tuple[str, ...]:
    names = tuple(TTS_PROFILES)
    return ("auto",) + names if include_auto else names


def get_profile(name: str) -> TTSProfile:
    key = (name or "auto").strip().lower()
    if key == "auto":
        raise ValueError("auto is not a concrete profile")
    try:
        return TTS_PROFILES[key]
    except KeyError:
        raise ValueError(f"unknown TTS profile {name!r}; choose from: {', '.join(profile_names())}") from None


def select_profile(name: str, device: str, capability: Optional[tuple[int, int]]) -> TTSProfile:
    """Choose the concrete profile for a named or ``auto`` selection."""
    key = (name or "auto").strip().lower()
    if key != "auto":
        return get_profile(key)
    if not device.startswith("cuda"):
        return TTS_PROFILES["cpu"]
    if capability is not None:
        candidates = [
            p for p in TTS_PROFILES.values()
            if p.min_compute_cap is not None
            and p.min_compute_cap <= capability
            and (p.max_compute_cap is None or capability < p.max_compute_cap)
        ]
        if candidates:
            # Prefer the most specific (highest minimum capability) match.
            return max(candidates, key=lambda p: p.min_compute_cap or (0, 0))
    # Unknown CUDA capability keeps the safe modern-default profile (FP16, graphs, no Pascal kernel tuning).
    return TTS_PROFILES["turing-fp16"]


def _resolve_bool(cli: Optional[bool], env_name: str, default: bool,
                  env: Mapping[str, str]) -> bool:
    if cli is not None:
        return bool(cli)
    value = env_bool(env_name, env)
    return default if value is None else value


def _resolve_str(cli: Optional[str], env_name: str, default: str, allowed: tuple[str, ...],
                 env: Mapping[str, str]) -> str:
    value = cli
    if value is None:
        raw = env.get(env_name)
        value = (str(raw).strip().lower() if raw is not None and str(raw).strip() else default)
    if value not in allowed:
        raise ValueError(f"{env_name} / --{env_name.lower().replace('_', '-')} must be one of "
                         f"{', '.join(allowed)} (got {value!r})")
    return value


def resolve_tuning(args: Any, device: str, capability: Optional[tuple[int, int]] = None,
                   env: Optional[Mapping[str, str]] = None) -> ResolvedTuning:
    """Resolve CLI/env/profile tuning for ``args`` and return the independent effective settings."""
    env = os.environ if env is None else env
    requested = getattr(args, "profile", None) or env.get("TTS_PROFILE") or "auto"
    profile = select_profile(str(requested), device, capability)

    env_half = env_bool("TTS_HALF", env)
    half = bool(getattr(args, "half", None) if getattr(args, "half", None) is not None
                else env_half if env_half is not None else profile.half)
    if not device.startswith("cuda"):
        half = False

    batch_cli = getattr(args, "batch_size", None)
    batch_size = (int(batch_cli) if batch_cli is not None
                  else env_number("TTS_BATCH_SIZE", int, None, env))
    if batch_size is None:
        batch_size = profile.batch_size
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be 1 or more")

    prompt_cpu = _resolve_bool(getattr(args, "prompt_cpu", None), "TTS_PROMPT_CPU", profile.prompt_cpu, env)
    if not device.startswith("cuda"):
        prompt_cpu = False

    weight_quant = _resolve_str(getattr(args, "weight_quant", None), "TTS_WEIGHT_QUANT",
                                profile.weight_quant, ("off", "half", "int8"), env)
    weight_quant_scope = _resolve_str(getattr(args, "weight_quant_scope", None), "TTS_WEIGHT_QUANT_SCOPE",
                                      profile.weight_quant_scope, ("all", "gpt", "sovits"), env)
    if weight_quant != "off":
        if not device.startswith("cuda"):
            weight_quant = "off"
        elif half:
            raise ValueError("weight-only quantization keeps FP32 compute; use TTS_HALF=0 / --no-half")

    sdpa = _resolve_str(getattr(args, "sdpa", None), "TTS_SDPA", profile.sdpa, ("auto", "math", "default"), env)
    sdpa_math = False
    if sdpa == "math":
        sdpa_math = True
    elif sdpa == "auto" and device.startswith("cuda"):
        if capability is not None:
            sdpa_math = capability < (7, 5)
        else:
            sdpa_math = False

    if getattr(args, "no_cuda_graph", None):
        cuda_graph = False
    else:
        env_graph = env_bool("TTS_CUDA_GRAPH", env)
        cuda_graph = profile.cuda_graph if env_graph is None else bool(env_graph)

    full_step_graph = _resolve_bool(getattr(args, "full_step_graph", None), "TTS_FULL_STEP_GRAPH",
                                    profile.full_step_graph, env)

    # Fast path is only meaningful for FP32 CUDA. Profile explicitly names its preferred backend; an explicit
    # on/off override can force the generic Triton FP32 backend even on a profile that leaves it off (for example
    # `turing-fp16 --no-half --cuda-fp32-fast-path`).
    env_fast = env_bool("TTS_CUDA_FP32_FAST_PATH", env)
    fast_override = getattr(args, "cuda_fp32_fast_path", None)
    if fast_override is None:
        fast_override = env_fast
    if fast_override is not None:
        fast_enabled = bool(fast_override)
        fast_name = profile.fast_path or "triton_fp32" if fast_enabled else None
    else:
        fast_enabled = profile.fast_path is not None or (device.startswith("cuda") and not half)
        fast_name = (profile.fast_path or "triton_fp32") if fast_enabled else None
    if not device.startswith("cuda") or half:
        fast_name = None
    kernel_tuning: Optional[KernelTuning] = None
    if fast_name:
        kernel_tuning = select_tuning(profile.kernel_tuning, capability)

    threads = getattr(args, "threads", None)
    if threads is None:
        threads = env_number("TTS_THREADS", int, None, env)
    if threads is not None:
        threads = int(threads)
        if threads < 1:
            raise ValueError("threads must be 1 or more")

    return ResolvedTuning(
        profile=profile,
        half=half,
        batch_size=batch_size,
        prompt_cpu=prompt_cpu,
        sdpa=sdpa,
        sdpa_math=sdpa_math,
        cuda_graph=cuda_graph,
        full_step_graph=full_step_graph,
        fast_path=fast_name,
        kernel_tuning=kernel_tuning,
        weight_quant=weight_quant,
        weight_quant_scope=weight_quant_scope,
        threads=threads,
    )
