"""Weight-only quantization for the PyTorch SenseVoice engine.

Keeps the model's compute in FP32 (CUDA cuBLAS) while storing large Linear weights compressed in VRAM. Each forward
dequantizes one layer into a short-lived FP32 tensor, which PyTorch's caching allocator reuses. This is much faster on
old CUDA cards than running the model in FP16, where Pascal-class GPUs have very low FP16 throughput.

Callers should run inference under ``torch.inference_mode()``; otherwise autograd may retain the temporary FP32
weights and negate the memory saving.

Imports torch lazily so speech/asr_engine.py stays importable on the always-on host without a GPU stack.
"""
from __future__ import annotations

from typing import Any


def quantize_linear_weights(model: Any, mode: str) -> int:
    """Replace every nn.Linear in ``model`` with a quantized-weight wrapper; returns the number replaced.

    mode: "half" (FP16 weight storage) or "int8" (per-output-channel symmetric INT8 weight storage).
    Compute stays FP32 in both modes.
    """
    if mode not in ("half", "int8"):
        raise ValueError(f"weight quantization must be half or int8 (got {mode!r})")

    import torch
    from torch import nn
    from torch.nn import functional as F

    class QuantizedLinear(nn.Module):
        def __init__(self, linear: nn.Linear):
            super().__init__()
            weight = linear.weight.detach()
            if linear.bias is not None:
                self.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
            else:
                self.register_parameter("bias", None)
            if mode == "half":
                self.register_buffer("weight_q", weight.half())
                self.register_buffer("weight_scale", None)
            else:
                fp32 = weight.float()
                scale = fp32.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
                q = torch.round(fp32 / scale).clamp(-127, 127).to(torch.int8)
                self.register_buffer("weight_q", q)
                self.register_buffer("weight_scale", scale)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            weight = self.weight_q.to(dtype=x.dtype)
            if self.weight_scale is not None:
                weight.mul_(self.weight_scale.to(dtype=x.dtype, device=x.device))
            return F.linear(x, weight, self.bias)

    replaced = 0

    def walk(parent: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                setattr(parent, name, QuantizedLinear(child))
                replaced += 1
            else:
                walk(child)

    walk(model)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return replaced
