#!/usr/bin/env python3
"""Deployment GPU profiles for the split STT/TTS services (deploy/gpu/.env).

    python scripts/gpu_profile.py list
    python scripts/gpu_profile.py show stt-vulkan tts-cpu
    python scripts/gpu_profile.py apply stt-vulkan tts-cpu        # merge into deploy/gpu/.env
    python scripts/gpu_profile.py detect                          # recommend profiles for this machine

Profiles are per service and can be mixed on one host (e.g. stt-vulkan + tts-cpu on Polaris gfx803, stt-cuda126 +
tts-cuda126 on GTX 10). Only the PyTorch accelerator extras that have been tested are offered: cu128, cu126 and CPU;
there is no ROCm profile. TTS tuning lives in vendor/tts-engine/profiles.py; deployment profiles select an engine
profile and carry only deployment-specific overrides (VRAM-driven batch size, prompt placement, thread count).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = ROOT / "deploy" / "gpu" / ".env"

from gpu_profiles import (  # noqa: E402
    MANAGED_ENV_KEYS,
    PROFILES,
    TARGETS,
    Profile,
    Target,
    apply_profiles,
    profile_names,
    recommend,
    sync_commands,
    validate_registry,
)


def _nvidia_query(field: str) -> list[str]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def detect_nvidia_cap() -> float | None:
    for line in _nvidia_query("compute_cap"):
        try:
            return float(line)
        except ValueError:
            continue
    return None


def detect_nvidia_memory_gb() -> float | None:
    values = []
    for line in _nvidia_query("memory.total"):
        try:
            values.append(float(line))
        except ValueError:
            continue
    return max(values) / 1024.0 if values else None


def detect_vulkan_gpu() -> bool:
    if not shutil.which("vulkaninfo"):
        return False
    try:
        result = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return False
    text = result.stdout.lower()
    if "llvmpipe" in text or "lavapipe" in text:
        without_sw = text.replace("llvmpipe", "").replace("lavapipe", "")
        if "device_name" not in without_sw and "devicename" not in without_sw:
            return False
    return "device_name" in text or "devicename" in text or "gpu0" in text


def main(argv=None) -> int:
    validate_registry()
    parser = argparse.ArgumentParser(description="List, apply and detect OpenAmika GPU deployment profiles")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="show all per-service profiles")
    show = sub.add_parser("show", help="show profiles and sync commands")
    show.add_argument("names", nargs="+")
    apply_cmd = sub.add_parser("apply", help="merge profiles into deploy/gpu/.env")
    apply_cmd.add_argument("names", nargs="+")
    apply_cmd.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    detect = sub.add_parser("detect", help="recommend profiles for this machine")
    detect.add_argument("--compute-cap", type=float, default=None,
                        help="override NVIDIA compute capability (e.g. 6.1 for GTX 10)")
    detect.add_argument("--no-detect", action="store_true", help="do not run nvidia-smi/vulkaninfo")
    args = parser.parse_args(argv)

    if args.command == "list":
        for name, p in PROFILES.items():
            print(f"{name:14} {p.service} --extra {p.extra:5} {p.hardware}")
        return 0
    if args.command == "show":
        for name in args.names:
            p = PROFILES.get(name)
            if not p:
                raise SystemExit(f"unknown profile {name!r}; choose from: {', '.join(PROFILES)}")
            print(f"[{name}] {p.summary}\n  hardware: {p.hardware}\n  sync: {sync_commands([name])[0]}")
            if p.engine_profile:
                print(f"  engine_profile={p.engine_profile}")
            for key, value in p.rendered_env().items():
                print(f"  {key}={value}")
        return 0
    if args.command == "apply":
        updates = apply_profiles(args.names, args.env_file)
        print(f"updated {args.env_file} ({len(updates)} keys)")
        for cmd in sync_commands(args.names):
            print(f"  {cmd}")
        return 0
    if args.command == "detect":
        cap = args.compute_cap
        memory_gb = None
        vulkan = False
        if not args.no_detect:
            if cap is None:
                cap = detect_nvidia_cap()
            memory_gb = detect_nvidia_memory_gb()
            vulkan = detect_vulkan_gpu()
        stt_name, tts_name = recommend(cap, vulkan, memory_gb)
        print(f"detected: nvidia_compute_cap={cap} nvidia_memory_gb={memory_gb} vulkan_gpu={vulkan}")
        print(f"recommended: {stt_name} {tts_name}")
        for cmd in sync_commands([stt_name, tts_name]):
            print(f"  {cmd}")
        print(f"  python scripts/gpu_profile.py apply {stt_name} {tts_name}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
