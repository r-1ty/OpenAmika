"""STT deployment profiles; engine tuning lives in ``speech/profiles.py``."""
from __future__ import annotations

from .models import Profile

STT_PROFILES: dict[str, Profile] = {
    "stt-cuda128": Profile(
        name="stt-cuda128",
        service="stt",
        extra="cu128",
        hardware="NVIDIA Turing / RTX 20xx and newer (sm_75+)",
        summary="SenseVoice PyTorch on CUDA 12.8, FP32 (default)",
        engine_profile="cuda-fp32",
        env={},
    ),
    "stt-cuda126": Profile(
        name="stt-cuda126",
        service="stt",
        extra="cu126",
        hardware="NVIDIA Maxwell / Pascal / Volta (GTX 9xx/10xx; driver R560-R580)",
        summary="SenseVoice PyTorch on legacy CUDA 12.6 wheels (Pascal kernels included), int8 weight storage",
        engine_profile="pascal-fp32",
        env={},
    ),
    "stt-vulkan": Profile(
        name="stt-vulkan",
        service="stt",
        extra="ggml",
        hardware="Any Vulkan GPU (Polaris gfx803, older AMD/Intel, GTX 10 alternative)",
        summary="SenseVoice.cpp ggml Vulkan worker, q8_0 GGUF (scripts/setup_stt_ggml.py)",
        engine_profile="vulkan",
        env={},
    ),
    "stt-cpu": Profile(
        name="stt-cpu",
        service="stt",
        extra="ggml",
        hardware="No usable GPU (CPU-only host)",
        summary="SenseVoice.cpp ggml CPU worker (or use a torch cpu extra with --backend torch)",
        engine_profile="cpu",
        env={},
    ),
}
