"""TTS weight-only compression wrappers (vendor/tts-engine/weight_quant.py)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "tts-engine"))
weight_quant = pytest.importorskip("weight_quant")
torch = pytest.importorskip("torch")


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(7, 5)
        self.conv = torch.nn.Conv1d(3, 4, kernel_size=3, padding=1)
        self.deconv = torch.nn.ConvTranspose1d(4, 2, kernel_size=4, stride=2, padding=1)
        self.grouped = torch.nn.Conv1d(4, 4, kernel_size=3, groups=2)

    def forward(self, x, y):
        y = self.conv(y)
        y = self.deconv(y)
        return self.linear(x), y


@pytest.mark.parametrize("mode,tol", [("int8", 0.08), ("half", 2e-3)])
def test_weight_quant_preserves_forward_shape_and_float_compute(mode, tol):
    torch.manual_seed(1)
    model = TinyNet().eval()
    x = torch.randn(2, 7)
    y = torch.randn(2, 3, 9)
    with torch.inference_mode():
        before_x, before_y = model(x, y)
    replaced = weight_quant.quantize_module_weights(model, mode)
    assert replaced == 3                              # grouped conv stays FP32
    assert not isinstance(model.grouped, type(None)) and hasattr(model.grouped, "weight")
    assert model.grouped.weight.dtype == torch.float32
    assert model.linear.weight_q.dtype == (torch.int8 if mode == "int8" else torch.float16)
    if mode == "int8":
        assert model.linear.weight_q.shape == (5, 7)
        assert model.linear.weight_scale.shape == (5, 1)
        assert model.deconv.weight_q.shape == (4, 2, 4)
        assert model.deconv.weight_scale.shape == (1, 2, 1)
    assert all(not p.requires_grad for p in model.parameters())
    with torch.inference_mode():
        after_x, after_y = model(x, y)
    assert after_x.dtype == torch.float32 and after_y.dtype == torch.float32
    assert after_x.shape == before_x.shape and after_y.shape == before_y.shape
    assert torch.allclose(after_x, before_x, atol=tol)
    assert torch.allclose(after_y, before_y, atol=tol)


def test_weight_norm_conv_is_materialized_before_copying():
    """VITS keeps weight_norm as forward pre-hooks; copying the stale .weight would nearly silence the decoder."""
    class NormNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.utils.weight_norm(torch.nn.Conv1d(2, 3, 3, padding=1))
            with torch.no_grad():
                self.conv.weight_g.fill_(3.0)      # far from the stale backing weight

        def forward(self, x):
            return self.conv(x)

    torch.manual_seed(2)
    model = NormNet().eval()
    x = torch.randn(1, 2, 8)
    with torch.inference_mode():
        before = model(x)
    weight_quant.quantize_module_weights(model, "half")
    with torch.inference_mode():
        after = model(x)
    assert torch.allclose(after, before, atol=3e-3)
    assert after.abs().max() > 0.5 * before.abs().max()


def test_unknown_quant_mode_rejected():
    with pytest.raises(ValueError, match="half or int8"):
        weight_quant.quantize_module_weights(torch.nn.Linear(2, 2), "int4")
