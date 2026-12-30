"""TTS deployment profiles; engine tuning lives in ``vendor/tts-engine/profiles.py``."""
from __future__ import annotations

import os

from .models import Profile


def _threads_default() -> str:
    return str(max(1, (os.cpu_count() or 2) // 2))


TTS_PROFILES: dict[str, Profile] = {
    "tts-cuda128": Profile(
        name="tts-cuda128",
        service="tts",
        extra="cu128",
        hardware="NVIDIA Turing / RTX 20xx and newer (sm_75+)",
        summary="GPT-SoVITS CUDA 12.8, fp16 profile, batch 4, CUDA graphs",
        engine_profile="turing-fp16",
        env={"TTS_DEVICE": "cuda:0", "TTS_BATCH_SIZE": "4", "TTS_PROMPT_CPU": "0"},
    ),
    "tts-cuda126-8g": Profile(
        name="tts-cuda126-8g",
        service="tts",
        extra="cu126",
        hardware="NVIDIA Maxwell/Pascal/Volta with 8 GB+ (GTX 1070/1080, P100; driver R560-R580)",
        summary="GPT-SoVITS CUDA 12.6, pascal-fp32 profile, batch 4, fused CUDA FP32 fast path",
        engine_profile="pascal-fp32",
        env={"TTS_DEVICE": "cuda:0", "TTS_BATCH_SIZE": "4", "TTS_PROMPT_CPU": "0"},
    ),
    "tts-cuda126": Profile(
        name="tts-cuda126",
        service="tts",
        extra="cu126",
        hardware="NVIDIA Maxwell/Pascal/Volta with under 8 GB (driver R560-R580)",
        summary="GPT-SoVITS CUDA 12.6, pascal-fp32 profile, batch 1, prompt encoders on CPU",
        engine_profile="pascal-fp32",
        env={"TTS_DEVICE": "cuda:0", "TTS_BATCH_SIZE": "1", "TTS_PROMPT_CPU": "1"},
    ),
    "tts-cpu": Profile(
        name="tts-cpu",
        service="tts",
        extra="cpu",
        hardware="No supported GPU (Polaris gfx803, CPU-only host)",
        summary="GPT-SoVITS CPU fp32, batch 1, threads = physical cores",
        engine_profile="cpu",
        env={"TTS_DEVICE": "cpu", "TTS_BATCH_SIZE": "1", "TTS_THREADS": _threads_default()},
    ),
}
