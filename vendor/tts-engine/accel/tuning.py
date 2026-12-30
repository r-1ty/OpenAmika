"""Per-architecture kernel launch settings for the accelerated AR decoder.

A tuning profile names only the launch geometry; the kernel implementations themselves live in the backend modules.
Adding a card generation means adding a ``KernelTuning`` entry here (and optionally a ``TTSProfile`` in
``profiles.py``); it does not require editing the generic Triton kernels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class LinearTuning:
    block_n: int
    block_k: int
    num_warps: int


@dataclass(frozen=True)
class AttentionTuning:
    block_t: int
    num_warps: int


@dataclass(frozen=True)
class NormTuning:
    num_warps: int


@dataclass(frozen=True)
class KernelTuning:
    name: str
    linear: LinearTuning
    attention: AttentionTuning
    norm: NormTuning


# Measured on a GTX 1080 (sm_61) over the full 24-layer decoder weight set (> L2, real VRAM stream).
PASCAL = KernelTuning(
    name="pascal",
    linear=LinearTuning(block_n=8, block_k=512, num_warps=4),
    attention=AttentionTuning(block_t=256, num_warps=8),
    norm=NormTuning(num_warps=4),
)

# Safe fallback for cards that do not have a measured entry yet.
GENERIC = KernelTuning(
    name="generic",
    linear=LinearTuning(block_n=8, block_k=512, num_warps=4),
    attention=AttentionTuning(block_t=256, num_warps=8),
    norm=NormTuning(num_warps=4),
)

KERNEL_TUNINGS: dict[str, KernelTuning] = {p.name: p for p in (PASCAL, GENERIC)}
DEFAULT_TUNING = GENERIC


def select_tuning(name: Optional[str], capability: Optional[tuple[int, int]] = None) -> KernelTuning:
    """Resolve an explicit tuning name, else pick by compute capability with a generic fallback."""
    if name:
        if name not in KERNEL_TUNINGS:
            raise ValueError(f"unknown kernel tuning {name!r}; choose from: {', '.join(KERNEL_TUNINGS)}")
        return KERNEL_TUNINGS[name]
    if capability is not None and capability < (7, 0):
        return KERNEL_TUNINGS[PASCAL.name]
    return DEFAULT_TUNING
