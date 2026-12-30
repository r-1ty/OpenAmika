"""Profile registry, hardware matching and the deployment env-file merger."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Optional

from .models import Profile, Target
from .stt import STT_PROFILES
from .tts import TTS_PROFILES

ROOT = Path(__file__).resolve().parents[2]
PROFILES: dict[str, Profile] = {**STT_PROFILES, **TTS_PROFILES}

# Keys a profile owns; when switching profiles, stale values from the previous profile are removed so they cannot
# silently override the new engine profile. Non-tuning user settings (paths, tokens, model choices) are preserved.
MANAGED_ENV_KEYS: dict[str, set[str]] = {
    "stt": {
        "STT_PROFILE", "STT_BACKEND", "STT_DEVICE", "STT_PRECISION", "STT_WEIGHT_QUANT",
        "STT_GGML_GPU", "STT_GGML_FLASH_ATTN", "STT_THREADS",
    },
    "tts": {
        "TTS_PROFILE", "TTS_DEVICE", "TTS_HALF", "TTS_BATCH_SIZE", "TTS_CUDA_GRAPH", "TTS_THREADS",
        "TTS_PROMPT_CPU", "TTS_WEIGHT_QUANT", "TTS_WEIGHT_QUANT_SCOPE", "TTS_SDPA",
        "TTS_FULL_STEP_GRAPH", "TTS_CUDA_FP32_FAST_PATH",
    },
}

TARGETS: tuple[Target, ...] = (
    Target(
        name="nvidia-turing-plus",
        nvidia_min_cap=7.0,
        profiles={"stt": "stt-cuda128", "tts": "tts-cuda128"},
    ),
    Target(
        name="nvidia-pascal-8g",
        nvidia_min_cap=6.0,
        min_memory_gb=7.5,
        profiles={"stt": "stt-cuda126", "tts": "tts-cuda126-8g"},
    ),
    Target(
        name="nvidia-pascal-small",
        nvidia_min_cap=6.0,
        max_memory_gb=7.5,
        profiles={"stt": "stt-cuda126", "tts": "tts-cuda126"},
    ),
    Target(
        name="vulkan",
        vulkan=True,
        profiles={"stt": "stt-vulkan", "tts": "tts-cpu"},
    ),
    Target(
        name="cpu",
        profiles={"stt": "stt-cpu", "tts": "tts-cpu"},
    ),
)


def profile_names() -> list[str]:
    return list(PROFILES)


def validate_registry() -> None:
    """Check profile schema and that TTS profiles reference real engine profiles."""
    services = {"stt", "tts"}
    for name, profile in PROFILES.items():
        if name != profile.name:
            raise ValueError(f"profile key {name!r} does not match profile name {profile.name!r}")
        if profile.service not in services:
            raise ValueError(f"profile {name!r} has unknown service {profile.service!r}")
        if not profile.extra:
            raise ValueError(f"profile {name!r} is missing a wheel extra")
        rendered = profile.rendered_env()
        if profile.service == "tts" and "TTS_PROFILE" not in rendered:
            raise ValueError(f"TTS profile {name!r} must name an engine_profile")
        if profile.service == "stt" and "STT_PROFILE" not in rendered:
            raise ValueError(f"STT profile {name!r} must name an engine_profile")
    for target in TARGETS:
        for service, profile_name in target.profiles.items():
            if profile_name not in PROFILES:
                raise ValueError(f"target {target.name!r} references unknown {service} profile {profile_name!r}")
            if PROFILES[profile_name].service != service:
                raise ValueError(f"target {target.name!r} uses {profile_name!r} for service {service!r}")

    def load_profile_module(module_name: str, path: Path) -> dict:
        import importlib.util

        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot load profile module {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return {p.name for p in module.TTS_PROFILES.values()} if hasattr(module, "TTS_PROFILES") else {
            p.name for p in module.STT_PROFILES.values()
        }

    engine_dir = ROOT / "vendor" / "tts-engine"
    if engine_dir.is_dir():
        if str(engine_dir) not in sys.path:
            sys.path.insert(0, str(engine_dir))
        engine_profiles = load_profile_module("openamika_tts_profiles_check", engine_dir / "profiles.py")
        for name, profile in PROFILES.items():
            if profile.service == "tts" and profile.engine_profile not in engine_profiles:
                raise ValueError(
                    f"profile {name!r} references unknown engine profile {profile.engine_profile!r}"
                )
    speech_dir = ROOT / "speech"
    if speech_dir.is_dir():
        speech_profiles = load_profile_module("openamika_stt_profiles_check", speech_dir / "stt_profiles.py")
        for name, profile in PROFILES.items():
            if profile.service == "stt" and profile.engine_profile not in speech_profiles:
                raise ValueError(
                    f"profile {name!r} references unknown engine profile {profile.engine_profile!r}"
                )


def apply_profiles(names: list[str], env_file: Path) -> dict[str, str]:
    """Merge selected profiles into env_file; removes stale managed tuning keys for the selected services."""
    updates: dict[str, str] = {}
    selected_services: set[str] = set()
    for name in names:
        if name not in PROFILES:
            raise SystemExit(f"unknown profile {name!r}; choose from: {', '.join(PROFILES)}")
        profile = PROFILES[name]
        selected_services.add(profile.service)
        updates.update(profile.rendered_env())
    managed: set[str] = set()
    for service in selected_services:
        managed.update(MANAGED_ENV_KEYS.get(service, ()))
    existing = env_file.read_text(encoding="utf-8").splitlines() if env_file.exists() else []
    written: set[str] = set()
    out: list[str] = []
    key_re = re.compile(r"^([A-Z][A-Z0-9_]*)=(.*)$")
    for line in existing:
        match = key_re.match(line.strip())
        if match:
            key = match.group(1)
            if key in updates:
                out.append(f"{key}={updates[key]}")
                written.add(key)
                continue
            if key in managed:
                # A previous profile's tuning key (or a legacy explicit flag): drop it so the new profile is effective.
                continue
        out.append(line)
    missing = [key for key in updates if key not in written]
    if missing:
        if out and out[-1].strip():
            out.append("")
        out.append(f"# GPU profiles: {' '.join(names)} (scripts/gpu_profile.py)")
        out.extend(f"{key}={updates[key]}" for key in missing)
    env_file.parent.mkdir(parents=True, exist_ok=True)
    env_file.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
    return updates


def sync_commands(names: list[str]) -> list[str]:
    out = []
    for name in names:
        p = PROFILES[name]
        out.append(f"uv sync --project deploy/services/{p.service} --frozen --extra {p.extra}")
    return out


def _target_for(nvidia_cap: Optional[float], vulkan_gpu: bool,
                nvidia_memory_gb: Optional[float]) -> Target:
    if nvidia_cap is not None:
        candidates: list[tuple[tuple, Target]] = []
        for index, target in enumerate(TARGETS):
            if target.nvidia_min_cap is None or nvidia_cap < target.nvidia_min_cap:
                continue
            if target.nvidia_max_cap is not None and nvidia_cap >= target.nvidia_max_cap:
                continue
            if target.min_memory_gb is not None and (nvidia_memory_gb is None
                                                    or nvidia_memory_gb < target.min_memory_gb):
                continue
            if (target.max_memory_gb is not None and nvidia_memory_gb is not None
                    and nvidia_memory_gb >= target.max_memory_gb):
                continue
            rank = (target.nvidia_min_cap, target.min_memory_gb or 0.0, -index)
            candidates.append((rank, target))
        if candidates:
            return max(candidates, key=lambda item: item[0])[1]
    elif vulkan_gpu:
        for target in TARGETS:
            if target.vulkan is True:
                return target
    for target in TARGETS:
        if target.nvidia_min_cap is None and target.vulkan is None:
            return target
    raise RuntimeError("no CPU fallback target is configured")


def recommend(nvidia_cap: float | None, vulkan_gpu: bool,
              nvidia_memory_gb: float | None = None) -> tuple[str, str]:
    target = _target_for(nvidia_cap, vulkan_gpu, nvidia_memory_gb)
    return target.profiles["stt"], target.profiles["tts"]
