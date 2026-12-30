"""Weight-only compression for the GPT-SoVITS core models.

Keeps FP32 compute while storing large Linear/Conv weights compressed. Intended for Pascal-class CUDA cards where
FP16 compute is slow but FP32 is fast; "half" stores weights in FP16, "int8" stores per-output-channel symmetric
INT8 plus an FP32 scale. A forward dequantizes one layer into a short-lived FP32 tensor.

Quantization happens before the model moves to the GPU, so start-up does not need room for both copies. Callers
should run inference under ``torch.inference_mode()``; otherwise autograd may retain temporary weights.
"""
from __future__ import annotations

from typing import Any

MODES = ("off", "half", "int8")


def _prepare(torch: Any, weight: Any, mode: str, dim: int = 0) -> tuple[Any, Any]:
    """(stored weight, dequantization scale or None), per output channel along ``dim``."""
    if mode == "half":
        return weight.half(), None
    fp32 = weight.float()
    axis = tuple(i for i in range(fp32.dim()) if i != dim)
    scale = fp32.abs().amax(dim=axis, keepdim=True).clamp_min(1e-8) / 127.0
    return torch.round(fp32 / scale).clamp(-127, 127).to(torch.int8), scale


def _dequantize(weight_q: Any, weight_scale: Any, dtype: Any) -> Any:
    weight = weight_q.to(dtype=dtype)
    if weight_scale is not None:
        weight.mul_(weight_scale.to(dtype=dtype, device=weight.device))
    return weight


def _make_wrapper(torch: Any, nn: Any, F: Any, child: nn.Module, mode: str) -> nn.Module:
    # GPT-SoVITS' VITS modules apply weight normalization with forward pre-hooks; child.weight is not the effective
    # weight until those hooks run. Materialize it (or run the hooks) before copying, or the wrapper gets stale
    # weights and the decoder output collapses to near silence.
    if getattr(child, "_forward_pre_hooks", None):
        try:
            torch.nn.utils.remove_weight_norm(child)
        except Exception:  # noqa: BLE001
            for hook in list(child._forward_pre_hooks.values()):
                hook(child, ())
    weight = child.weight.detach()

    if isinstance(child, nn.Linear):
        q, scale = _prepare(torch, weight, mode)

        class QuantizedLinear(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("weight_q", q)
                self.register_buffer("weight_scale", scale)
                self.bias = (nn.Parameter(child.bias.detach().clone(), requires_grad=False)
                             if child.bias is not None else None)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return F.linear(x, _dequantize(self.weight_q, self.weight_scale, x.dtype), self.bias)

        return QuantizedLinear()

    if isinstance(child, nn.Conv1d) and child.groups == 1:
        q, scale = _prepare(torch, weight, mode)

        class QuantizedConv1d(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("weight_q", q)
                self.register_buffer("weight_scale", scale)
                self.bias = (nn.Parameter(child.bias.detach().clone(), requires_grad=False)
                             if child.bias is not None else None)
                self.stride, self.padding, self.dilation, self.groups = (
                    child.stride, child.padding, child.dilation, child.groups)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return F.conv1d(x, _dequantize(self.weight_q, self.weight_scale, x.dtype), self.bias,
                                self.stride, self.padding, self.dilation, self.groups)

        return QuantizedConv1d()

    if isinstance(child, nn.ConvTranspose1d) and child.groups == 1:
        q, scale = _prepare(torch, weight, mode, dim=1)

        class QuantizedConvTranspose1d(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("weight_q", q)
                self.register_buffer("weight_scale", scale)
                self.bias = (nn.Parameter(child.bias.detach().clone(), requires_grad=False)
                             if child.bias is not None else None)
                self.stride, self.padding, self.output_padding = (
                    child.stride, child.padding, child.output_padding)
                self.dilation, self.groups = child.dilation, child.groups

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return F.conv_transpose1d(
                    x, _dequantize(self.weight_q, self.weight_scale, x.dtype), self.bias,
                    self.stride, self.padding, self.output_padding, self.groups, self.dilation)

        return QuantizedConvTranspose1d()

    return child


def quantize_module_weights(model: Any, mode: str) -> int:
    """Replace eligible Linear/Conv1d/ConvTranspose1d layers in ``model``; returns how many were replaced."""
    if mode not in ("half", "int8"):
        raise ValueError(f"weight quantization must be half or int8 (got {mode!r})")
    import torch
    from torch import nn
    from torch.nn import functional as F

    replaced = 0

    def walk(parent: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(parent.named_children()):
            if isinstance(child, (nn.Linear, nn.Conv1d, nn.ConvTranspose1d)):
                wrapped = _make_wrapper(torch, nn, F, child, mode)
                if wrapped is not child:
                    setattr(parent, name, wrapped)
                    replaced += 1
            else:
                walk(child)

    walk(model)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return replaced
