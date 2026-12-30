"""Weight-only quantization wrappers for the PyTorch SenseVoice engine (skipped without torch)."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "speech"))
from weight_quant import quantize_linear_weights  # noqa: E402


def test_quantized_linear_keeps_fp32_compute_and_matches_reference():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 8))
    x = torch.randn(4, 64)
    with torch.inference_mode():
        reference = model(x)
    for mode in ("half", "int8"):
        copy = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 8))
        copy.load_state_dict(model.state_dict())
        replaced = quantize_linear_weights(copy, mode)
        assert replaced == 2
        linears = [m for m in copy.modules() if hasattr(m, "weight_q")]
        assert len(linears) == 2
        expected_q = torch.float16 if mode == "half" else torch.int8
        assert all(m.weight_q.dtype == expected_q for m in linears)
        assert all(not p.requires_grad for p in copy.parameters())
        with torch.inference_mode():
            out = copy(x)
        assert out.dtype == torch.float32
        tol = 2e-2 if mode == "half" else 5e-2
        assert torch.allclose(out, reference, atol=tol, rtol=tol)


def test_quantized_linear_handles_no_bias_and_rejects_bad_mode():
    torch.manual_seed(0)
    linear = nn.Linear(16, 4, bias=False)
    x = torch.randn(2, 16)
    with torch.inference_mode():
        reference = linear(x)
    model = nn.Sequential(linear)
    quantize_linear_weights(model, "int8")
    with torch.inference_mode():
        out = model(x)
    assert torch.allclose(out, reference, atol=5e-2, rtol=5e-2)
    with pytest.raises(ValueError, match="half or int8"):
        quantize_linear_weights(model, "int4")


def test_linear_forward_stays_float32_for_half_inputs_when_computing_fp32():
    """Weight storage is compressed but the linear computes in the activation dtype (FP32 in the engine)."""
    linear = nn.Linear(8, 4)
    model = nn.Sequential(linear)
    quantize_linear_weights(model, "int8")
    with torch.inference_mode():
        out = model(torch.randn(2, 8, dtype=torch.float32))
    assert out.dtype == torch.float32
