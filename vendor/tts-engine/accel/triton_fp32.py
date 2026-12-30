"""Fused Triton kernels for the GPT-SoVITS AR decoder (single-sentence and batched fragments).

The accelerated AR decoder (``GPT_SoVITS.Accel.PyTorch.AR.backends.torch_static_cuda_graph.T2SDecoder``) is loaded
separately from the legacy ``t2s_model`` and is not touched by ``weight_quant``.  On Pascal-class CUDA cards its
FP32 token loop is dominated by many tiny kernels: the 96 transformer linears and the 24 attention layers each
run a CUDA-graph replay with host-like launch granularity on the GPU.  This module replaces those module forwards with
fused kernels that work in the existing CUDA graphs for both single-sentence and batched sentence fragments:

* ``TritonInt8Linear`` stores the decoder's transformer ``nn.Linear`` weights as per-row INT8 + FP32 scale and
  dequantizes them inside one fused kernel, cutting the weight stream from ~302 MB FP32 to ~76 MB INT8 per token.
  Decode with 2-4 rows shares each weight block across the batch rows; prefill (M > 4) is a real GEMM, so it
  dequantizes one layer at a time and uses cuBLAS.  The small output head and BERT projection stay FP32.
* ``_fused_attn_decode_kernel`` writes the new K/V cache entries and computes the causal attention (QK, online
  softmax, PV) in one kernel for up to a small batch of rows instead of scatter + SDPA + layout kernels.
* ``_fused_add_layernorm_kernel`` fuses the two residual adds and LayerNorms per transformer layer for every row,
  and the linear1 kernel folds FeedForward's ReLU.

The kernels read the current positions from the graph's ``input_pos`` buffer on the GPU, so replay does not synchronize
with the host.  Everything is optional: if Triton is unavailable or a kernel/capture fails, the server logs a warning
and leaves the upstream modules untouched, or falls back for shapes the fast path does not support (prefill uses
cuBLAS; attention falls back for unsupported layouts).
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Optional

from accel.tuning import DEFAULT_TUNING, KernelTuning, LinearTuning

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_IMPORT_ERROR: Optional[BaseException] = None
except Exception as exc:  # noqa: BLE001  (import can fail on Windows / unsupported builds)
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_IMPORT_ERROR = exc

LOG = logging.getLogger("voice")


def available() -> bool:
    return triton is not None and torch.cuda.is_available()


if triton is not None:

    @triton.jit
    def _int8_linear_kernel(
        x_ptr, w_ptr, scale_ptr, bias_ptr, out_ptr,
        M, N, K,
        stride_xm, stride_om,
        HAS_BIAS: tl.constexpr, RELU: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        x_row = x_ptr + pid_m * stride_xm
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        n_mask = offs_n < N
        for k0 in range(0, K, BLOCK_K):
            k = k0 + offs_k
            k_mask = k < K
            w = tl.load(
                w_ptr + offs_n[:, None] * K + k[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0,
            ).to(tl.float32)
            x = tl.load(x_row + k, mask=k_mask, other=0.0)
            acc += tl.sum(w * x[None, :], axis=1)
        out = acc * tl.load(scale_ptr + offs_n, mask=n_mask, other=0.0)
        if HAS_BIAS:
            out += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
        if RELU:
            out = tl.maximum(out, 0.0)
        tl.store(out_ptr + pid_m * stride_om + offs_n, out, mask=n_mask)

    @triton.jit
    def _int8_linear_batch_kernel(
        x_ptr, w_ptr, scale_ptr, bias_ptr, out_ptr,
        M, N, K,
        stride_xm, stride_om,
        HAS_BIAS: tl.constexpr, RELU: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        m_mask = offs_m < M
        n_mask = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k = k0 + offs_k
            k_mask = k < K
            w = tl.load(
                w_ptr + offs_n[:, None] * K + k[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0,
            ).to(tl.float32)
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + k[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
        out = acc * tl.load(scale_ptr + offs_n, mask=n_mask, other=0.0)[None, :]
        if HAS_BIAS:
            out += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)[None, :]
        if RELU:
            out = tl.maximum(out, 0.0)
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            out,
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _fused_attn_decode_kernel(
        qkv_ptr, k_cache_ptr, v_cache_ptr, input_pos_ptr, out_ptr,
        head_dim, max_seq_len, hidden, scale, n_head,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        h = tl.program_id(0)
        b = tl.program_id(1)
        pos = tl.load(input_pos_ptr + b)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < head_dim
        qkv_base = b * (3 * hidden) + h * head_dim
        q_off = qkv_base + offs_d
        q = tl.load(qkv_ptr + q_off, mask=d_mask, other=0.0) * scale
        k_new = tl.load(qkv_ptr + q_off + hidden, mask=d_mask, other=0.0)
        v_new = tl.load(qkv_ptr + q_off + 2 * hidden, mask=d_mask, other=0.0)
        head_base = (b * n_head + h) * max_seq_len * head_dim
        write_off = head_base + (pos - 1) * head_dim + offs_d
        tl.store(k_cache_ptr + write_off, k_new, mask=d_mask)
        tl.store(v_cache_ptr + write_off, v_new, mask=d_mask)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        offs_t = tl.arange(0, BLOCK_T)
        for t0 in range(0, pos, BLOCK_T):
            t = t0 + offs_t
            t_mask = t < pos
            tile_off = head_base + t[:, None] * head_dim + offs_d[None, :]
            mask = t_mask[:, None] & d_mask[None, :]
            k_tile = tl.load(k_cache_ptr + tile_off, mask=mask, other=0.0)
            logits = tl.sum(k_tile * q[None, :], axis=1)
            logits = tl.where(t_mask, logits, -float("inf"))
            m_block = tl.max(logits, axis=0)
            m_new = tl.maximum(m_i, m_block)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(logits - m_new)
            p = tl.where(t_mask, p, 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v_tile = tl.load(v_cache_ptr + tile_off, mask=mask, other=0.0)
            acc = acc * alpha + tl.sum(v_tile * p[:, None], axis=0)
            m_i = m_new
        tl.store(out_ptr + b * hidden + h * head_dim + offs_d, acc / l_i, mask=d_mask)

    @triton.jit
    def _fused_add_layernorm_kernel(
        residual_ptr, x_ptr, weight_ptr, bias_ptr, out_ptr,
        N, eps,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        base = row * N
        residual = tl.load(residual_ptr + base + offs, mask=mask, other=0.0)
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        values = residual + x
        # Masked lanes must not contribute to the mean/var; zero + divide by N (not BLOCK).
        mean = tl.sum(tl.where(mask, values, 0.0), axis=0) / N
        centered = tl.where(mask, values - mean, 0.0)
        var = tl.sum(centered * centered, axis=0) / N
        inv = tl.rsqrt(var + eps)
        weight = tl.load(weight_ptr + offs, mask=mask, other=0.0)
        bias = tl.load(bias_ptr + offs, mask=mask, other=0.0)
        tl.store(out_ptr + base + offs, centered * inv * weight + bias, mask=mask)



class TritonInt8Linear(nn.Module):
    """An ``nn.Linear`` replacement storing per-row symmetric INT8 weights and dequantizing in the GEMV kernel."""

    def __init__(self, weight_q: torch.Tensor, scale: torch.Tensor, bias: Optional[torch.Tensor],
                 tuning: LinearTuning) -> None:
        super().__init__()
        self.register_buffer("weight_q", weight_q.contiguous())
        self.register_buffer("scale", scale.reshape(-1).contiguous())
        self.register_buffer("bias", bias.contiguous() if bias is not None else None)
        self.block_n = int(tuning.block_n)
        self.block_k = int(tuning.block_k)
        self.num_warps = int(tuning.num_warps)
        self.in_features = int(weight_q.shape[1])
        self.out_features = int(weight_q.shape[0])
        self.output_relu = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        x2 = x.reshape(-1, orig[-1])
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        m, k = x2.shape
        n = self.out_features
        relu = bool(getattr(self, "output_relu", False))
        if m > 4:
            # Prefill is a real M x N x K GEMM (commonly M~100-200): fp32 cuBLAS runs it at ~5x the throughput of
            # the batch-1 GEMV kernel.  Dequantize one layer at a time; the temporary is at most one layer (~4 MB).
            with torch.no_grad():
                weight = self.weight_q.to(dtype=x.dtype)
                weight.mul_(self.scale.to(dtype=x.dtype).unsqueeze(1))
                out = F.linear(x2, weight, self.bias)
            if relu:
                out = F.relu(out)
            return out.view(*orig[:-1], n)
        out = torch.empty((m, n), device=x.device, dtype=x.dtype)
        bias = self.bias if self.bias is not None else self.scale
        if m == 1:
            grid = (1, triton.cdiv(n, self.block_n))
            _int8_linear_kernel[grid](
                x2, self.weight_q, self.scale, bias, out,
                m, n, k, x2.stride(0), out.stride(0),
                HAS_BIAS=self.bias is not None, RELU=relu,
                BLOCK_N=self.block_n, BLOCK_K=self.block_k,
                num_warps=self.num_warps,
            )
        else:
            # Decode rows of a sentence batch share each dequantized weight block, so the weight stream is read once
            # for the whole batch instead of once per row (as separate batch-1 GEMV launches would do).
            block_m = 2 if m <= 2 else 4
            grid = (triton.cdiv(m, block_m), triton.cdiv(n, self.block_n))
            _int8_linear_batch_kernel[grid](
                x2, self.weight_q, self.scale, bias, out,
                m, n, k, x2.stride(0), out.stride(0),
                HAS_BIAS=self.bias is not None, RELU=relu,
                BLOCK_M=block_m, BLOCK_N=self.block_n, BLOCK_K=self.block_k,
                num_warps=self.num_warps,
            )
        return out.view(*orig[:-1], n)


def _quantize_linear(child: nn.Linear, tuning: LinearTuning) -> Optional[TritonInt8Linear]:
    weight = child.weight
    if weight.dim() != 2 or weight.device.type != "cuda" or weight.dtype != torch.float32:
        return None
    with torch.no_grad():
        fp = weight.detach().float()
        scale = fp.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        q = torch.round(fp / scale).clamp(-127, 127).to(torch.int8)
        bias = child.bias.detach().clone() if child.bias is not None else None
    return TritonInt8Linear(q, scale, bias, tuning)


def replace_linear_modules(model: nn.Module, tuning: LinearTuning) -> int:
    """Replace eligible ``nn.Linear`` layers with ``TritonInt8Linear``; returns how many changed.

    Keep the small output head and BERT projection in FP32: the head directly shapes the sampling distribution, and
    both are tiny (a fraction of a percent of the decoder's weights), so quantizing them saved almost no time while
    adding avoidable quality risk.
    """
    replaced = 0
    keep_fp32 = {"ar_predict_layer", "bert_proj"}

    def walk(parent: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                if name in keep_fp32:
                    continue
                converted = _quantize_linear(child, tuning)
                if converted is not None:
                    setattr(parent, name, converted)
                    replaced += 1
            else:
                walk(child)

    walk(model)
    return replaced


def _fast_attention_call(self: Any, x: torch.Tensor, input_pos: torch.Tensor, kv_cache: Any,
                         attn_mask: torch.Tensor) -> torch.Tensor:
    original = getattr(type(self), "_openamika_original_call")
    tuning = getattr(self, "_openamika_tuning", DEFAULT_TUNING)
    k_cache, v_cache = kv_cache
    if (x.is_cuda and x.dtype == torch.float32 and x.dim() == 3 and x.shape[1] == 1
            and x.shape[0] >= 1 and x.shape[0] <= 8
            and self.head_dim <= 128 and self.hidden_dim == self.n_head * self.head_dim
            and k_cache.dim() == 4 and k_cache.shape[1] == self.n_head and k_cache.shape[3] == self.head_dim):
        bsz = int(x.shape[0])
        qkv = self.in_proj(x)
        out = torch.empty((bsz, 1, self.hidden_dim), device=x.device, dtype=x.dtype)
        block_d = 1 << max(0, int(self.head_dim - 1).bit_length())
        _fused_attn_decode_kernel[(int(self.n_head), bsz)](
            qkv, k_cache, v_cache, input_pos, out,
            int(self.head_dim), int(k_cache.shape[2]), int(self.hidden_dim), float(self.head_dim ** -0.5),
            int(self.n_head), BLOCK_T=tuning.attention.block_t, BLOCK_D=block_d,
            num_warps=tuning.attention.num_warps,
        )
        return self.out_proj(out)
    return original(self, x, input_pos, kv_cache, attn_mask)


def patch_attention(decoder: nn.Module) -> bool:
    try:
        attention_cls = type(decoder.h.layers[0].attention)
    except Exception:  # noqa: BLE001
        return False
    if not hasattr(attention_cls, "_openamika_original_call"):
        attention_cls._openamika_original_call = attention_cls.__call__
        attention_cls.__call__ = _fast_attention_call
        attention_cls._openamika_fast_attention = True
    return True


def mark_relu_linears(decoder: nn.Module) -> None:
    """The AR decoder's FeedForward applies ReLU in place after linear1; fold it into linear1's kernel."""
    try:
        layers = decoder.h.layers
    except Exception:  # noqa: BLE001
        return
    for layer in layers:
        try:
            linear1 = layer.feed_forward.linear1
        except AttributeError:
            continue
        if isinstance(linear1, TritonInt8Linear):
            linear1.output_relu = True


def patch_feed_forward() -> bool:
    try:
        from GPT_SoVITS.Accel.PyTorch.AR import t2s_model_abc as abc
    except Exception:  # noqa: BLE001
        return False
    cls = abc.FeedForward
    if getattr(cls, "_openamika_fused_relu", False):
        return True
    original_call = cls.__call__

    def fast_call(self: Any, x: torch.Tensor) -> torch.Tensor:
        if getattr(self.linear1, "output_relu", False):
            return self.linear2(self.linear1(x))
        return original_call(self, x)

    cls.__call__ = fast_call
    cls._openamika_fused_relu = True
    return True


# Fused residual + LayerNorm support: patch TransformerBlockABC.__call__ at first ModelRunner init.
def _patch_add_layernorm() -> bool:
    try:
        from GPT_SoVITS.Accel.PyTorch.AR import t2s_model_abc as abc
    except Exception:  # noqa: BLE001
        return False
    cls = abc.TransformerBlockABC
    if getattr(cls, "_openamika_fused_norm", False):
        return True
    original_call = cls.__call__

    def fast_call(self: Any, x: torch.Tensor, input_pos: torch.Tensor, kv_cache: Any, *args: Any, **kwds: Any):
        if (x.is_cuda and x.dtype == torch.float32 and x.shape[1] == 1
                and x.shape[0] >= 1 and x.shape[0] <= 8):
            rows = int(x.shape[0])
            tuning = getattr(self, "_openamika_tuning", DEFAULT_TUNING)
            attn = self.attention(x, input_pos, kv_cache, *args, **kwds)
            h = torch.empty_like(x)
            _fused_add_layernorm_kernel[(rows,)](
                x, attn, self.attention_norm.weight, self.attention_norm.bias, h,
                int(self.hidden_dim), float(self.attention_norm.eps),
                BLOCK=max(64, 1 << max(0, int(self.hidden_dim - 1).bit_length())),
                num_warps=tuning.norm.num_warps,
            )
            ffn = self.feed_forward(h)
            out = torch.empty_like(h)
            _fused_add_layernorm_kernel[(rows,)](
                h, ffn, self.ffn_norm.weight, self.ffn_norm.bias, out,
                int(self.hidden_dim), float(self.ffn_norm.eps),
                BLOCK=max(64, 1 << max(0, int(self.hidden_dim - 1).bit_length())),
                num_warps=tuning.norm.num_warps,
            )
            return out
        return original_call(self, x, input_pos, kv_cache, *args, **kwds)

    cls.__call__ = fast_call
    cls._openamika_fused_norm = True
    return True


def prepare_decoder(decoder: nn.Module, tuning: KernelTuning,
                     fused_norm: bool = True) -> str:
    """Prepare a freshly created AR decoder before its CUDA graphs are captured."""
    replaced = replace_linear_modules(decoder, tuning.linear)
    mark_relu_linears(decoder)
    patched_attn = patch_attention(decoder)
    patched_norm = _patch_add_layernorm() if fused_norm else False
    patched_relu = patch_feed_forward()
    for layer in getattr(getattr(decoder, "h", None), "layers", []):
        setattr(layer, "_openamika_tuning", tuning)
        setattr(layer.attention, "_openamika_tuning", tuning)
    if not (patched_attn or replaced):
        return "not applicable"
    parts = [f"{replaced} int8 linears", f"tuning={tuning.name}"]
    if patched_attn:
        parts.append("fused attention")
    if patched_norm:
        parts.append("fused add+norm")
    if patched_relu:
        parts.append("fused relu")
    note = ", ".join(parts)
    LOG.info("CUDA FP32 fast path (Triton): %s", note)
    return note


def install_model_hook(previous_init: Any, runner_cls: Any, tuning: KernelTuning,
                       fused_norm: bool = True) -> Any:
    """Return a ModelRunner.__init__ wrapper that prepares the decoder before upstream captures its graphs."""

    def patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        decoder = args[0] if args else kwargs.get("decoder")
        if decoder is not None:
            try:
                runner_cls._openamika_prepared_note = prepare_decoder(decoder, tuning, fused_norm)
            except Exception as exc:  # noqa: BLE001
                runner_cls._openamika_prepared_note = f"failed ({type(exc).__name__}: {exc})"
                LOG.warning("CUDA FP32 fast path failed; using upstream modules: %s", exc)
        previous_init(self, *args, **kwargs)

    return patched_init


def install_fast_path(fused_norm: bool = True, tuning: Optional[KernelTuning] = None) -> str:
    """Hook the AR ModelRunner so its separate decoder gets this fast path before CUDA-graph capture."""
    try:
        if str(Path(__file__).resolve().parent.parent) not in sys.path:
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        if not available():
            err = _TRITON_IMPORT_ERROR
            return f"not available ({type(err).__name__}: {err})" if err else "not available"
        from GPT_SoVITS.Accel.PyTorch.AR import runner as ar_runner
        if getattr(ar_runner.ModelRunner, "_openamika_triton", False):
            return getattr(ar_runner.ModelRunner, "_openamika_prepared_note", "installed")
        tuning = tuning or DEFAULT_TUNING
        previous_init = ar_runner.ModelRunner.__init__
        ar_runner.ModelRunner.__init__ = install_model_hook(
            previous_init, ar_runner.ModelRunner, tuning, fused_norm=fused_norm)
        ar_runner.ModelRunner._openamika_triton = True
        ar_runner.ModelRunner._openamika_prepared_note = None
        return "installed"
    except Exception as e:  # noqa: BLE001
        LOG.warning("CUDA FP32 fast path is unavailable (%s: %s); using upstream modules", type(e).__name__, e)
        return f"not installed ({type(e).__name__})"
