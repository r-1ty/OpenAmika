"""Acceleration backends and generic CUDA-graph extensions for the voice engine.

Backends are imported lazily so CPU-only or torch-less environments can import ``profiles`` and ``main`` without
loading Triton or CUDA. Add a card generation/backend by registering its module in ``_BACKEND_MODULES`` and adding
its launch settings in ``accel.tuning``.
"""
from __future__ import annotations

import importlib
from typing import Any, Optional


_BACKEND_MODULES = {
    "triton_fp32": "accel.triton_fp32",
}


def install_eos_floor(min_tokens: int) -> str:
    from .graphs import install_eos_floor as install

    return install(min_tokens)


def install_full_step_graph(min_tokens: int) -> str:
    from .graphs import install_full_step_graph as install

    return install(min_tokens)


def install_fast_path(name: Optional[str], capability: Optional[tuple[int, int]] = None,
                      kernel_tuning: Optional[str] = None, fused_norm: bool = True) -> tuple[str, Optional[str]]:
    """Install the named decoder backend with the selected kernel tuning. Returns (health note, tuning name)."""
    if not name:
        return "off", None
    module_name = _BACKEND_MODULES.get(name)
    if module_name is None:
        raise ValueError(f"unknown accelerator backend {name!r}; choose from: {', '.join(_BACKEND_MODULES)}")
    from .tuning import select_tuning

    tuning = select_tuning(kernel_tuning, capability)
    module = importlib.import_module(module_name)
    note = module.install_fast_path(fused_norm=fused_norm, tuning=tuning)
    return note, tuning.name
