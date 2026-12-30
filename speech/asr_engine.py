"""SenseVoice inference shared by the local gateway path and the standalone STT service (stt_api.py).

Heavy imports (torch, the SenseVoice model wrapper, funasr) happen only when an engine is constructed, so a
gateway configured with AMIKA_STT_URL and the test suite do not need the speech GPU stack to import this module.
"""
from __future__ import annotations

import gc
import re
import threading
from typing import Optional

import numpy as np

from weight_quant import quantize_linear_weights

TARGET_FS = 16000
WEIGHT_QUANTS = ("off", "half", "int8")
TAG_RE = re.compile(r"<\|.*?\|>")


def pcm16_to_float32(data: bytes) -> np.ndarray:
    """Raw signed 16-bit little-endian mono PCM -> float32 in [-1, 1)."""
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    """Float32 samples in [-1, 1] -> raw signed 16-bit little-endian mono PCM."""
    clip = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    return (clip * 32767.0).astype("<i2").tobytes()


def strip_tags(raw: str) -> str:
    return TAG_RE.sub("", raw or "").strip()


def language_tag(raw: str) -> str | None:
    """The language tag of a SenseVoice raw transcript (`< |en| >` style), when it carries one."""
    for tag in re.findall(r"<\|([^|]+)\|>", raw or ""):
        if tag in ("zh", "en", "yue", "ja", "ko", "nospeech"):
            return tag
    return None


def resolve_torch_device(device: str, cuda_available: bool) -> str:
    """Resolve ``auto`` to cuda:0 when torch sees a CUDA device, else cpu."""
    want = (device or "auto").strip().lower()
    if want == "auto":
        return "cuda:0" if cuda_available else "cpu"
    return want


class SenseVoiceEngine:
    """One loaded SenseVoiceSmall model; inference calls are serialized with a lock."""

    def __init__(self, model_dir: str, device: str = "auto", precision: str = "fp32",
                 threads: Optional[int] = None, weight_quant: str = "off"):
        import torch
        from model import SenseVoiceSmall

        self._torch = torch
        if threads:
            torch.set_num_threads(int(threads))
        self.device = resolve_torch_device(device, torch.cuda.is_available())
        self.precision = (precision or "fp32").strip().lower()
        self.weight_quant = (weight_quant or "off").strip().lower()
        if self.weight_quant not in WEIGHT_QUANTS:
            raise ValueError(f"weight_quant must be one of {', '.join(WEIGHT_QUANTS)} (got {weight_quant!r})")
        if self.weight_quant != "off" and self.precision != "fp32":
            raise ValueError("weight-only quantization (half/int8) keeps FP32 compute; leave precision fp32")
        self.model_dir = model_dir
        self._lock = threading.Lock()
        # Weight compression happens on the CPU before moving the model to the GPU, so a low-VRAM host never has to
        # hold both the full FP32 weights and the compressed copies on the card, even briefly during start-up.
        quantizing_gpu = self.weight_quant != "off" and self.device.startswith("cuda")
        load_device = "cpu" if quantizing_gpu else self.device
        model, kwargs = SenseVoiceSmall.from_pretrained(model=model_dir, device=load_device)
        model.eval()
        kwargs = kwargs or {}
        self.quantized_layers = 0
        if self.precision == "fp16" and self.device.startswith("cuda"):
            model = model.half()
        elif self.weight_quant != "off":
            self.quantized_layers = quantize_linear_weights(model, self.weight_quant)
            gc.collect()
            if quantizing_gpu:
                model = model.to(self.device)
                kwargs["device"] = self.device
                torch.cuda.empty_cache()
        self.model = model
        self.kwargs = kwargs

    def transcribe(self, audio_np: np.ndarray, *, language: str = "auto", use_itn: bool = True):
        """(clean_text, raw_text) for one float32 mono utterance at 16 kHz."""
        if audio_np is None or len(audio_np) == 0:
            return "", ""
        with self._lock, self._torch.inference_mode():
            tensor = self._torch.from_numpy(np.asarray(audio_np, dtype=np.float32))
            if self.precision == "fp16" and self.device.startswith("cuda"):
                tensor = tensor.half()
            res = self.model.inference(
                data_in=[tensor],
                language=language,
                use_itn=use_itn,
                ban_emo_unk=False,
                key=["dlg"],
                fs=TARGET_FS,
                **self.kwargs,
            )
        if not res or not res[0]:
            return "", ""
        raw = res[0][0]["text"]
        return strip_tags(raw), raw

    def transcribe_many(self, audios, *, language: str = "auto", use_itn: bool = True, keys=None):
        """Batch inference for the /api/v1/asr upload route (keeps the original result shape)."""
        if not audios:
            return []
        with self._lock, self._torch.inference_mode():
            tensors = []
            for a in audios:
                tensor = self._torch.from_numpy(np.asarray(a, dtype=np.float32))
                if self.precision == "fp16" and self.device.startswith("cuda"):
                    tensor = tensor.half()
                tensors.append(tensor)
            res = self.model.inference(
                data_in=tensors,
                language=language,
                use_itn=use_itn,
                ban_emo_unk=False,
                key=keys or ["asr"],
                fs=TARGET_FS,
                **self.kwargs,
            )
        return res[0] if res else []
