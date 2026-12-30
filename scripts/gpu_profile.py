#!/usr/bin/env python3
"""Deployment GPU profiles for the split STT/TTS services (deploy/gpu/.env).

    python scripts/gpu_profile.py list
    python scripts/gpu_profile.py show stt-vulkan tts-cpu
    python scripts/gpu_profile.py apply stt-vulkan tts-cpu        # merge into deploy/gpu/.env
    python scripts/gpu_profile.py detect                          # recommend profiles for this machine

Profiles are per service and can be mixed on one host (e.g. stt-vulkan + tts-cpu on Polaris gfx803, stt-cuda126 +
tts-cuda126 on GTX 10). Only the PyTorch accelerator extras that have been tested are offered: cu128, cu126 and CPU;
there is no ROCm profile.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = ROOT / "deploy" / "gpu" / ".env"

PROFILES: dict[str, dict] = {
    "stt-cuda128": {
        "service": "stt", "extra": "cu128",
        "hardware": "NVIDIA Turing / RTX 20xx and newer (sm_75+)",
        "summary": "SenseVoice PyTorch on CUDA 12.8 (default)",
        "env": {
            "STT_BACKEND": "torch", "STT_DEVICE": "cuda:0", "STT_PRECISION": "fp32",
            "STT_WEIGHT_QUANT": "off", "STT_GGML_GPU": "1", "STT_GGML_FLASH_ATTN": "0", "STT_THREADS": "",
        },
    },
    "stt-cuda126": {
        "service": "stt", "extra": "cu126",
        "hardware": "NVIDIA Maxwell / Pascal / Volta (GTX 9xx/10xx; driver R560-R580)",
        "summary": "SenseVoice PyTorch on legacy CUDA 12.6 wheels (Pascal kernels included), int8 weight storage",
        "env": {
            "STT_BACKEND": "torch", "STT_DEVICE": "cuda:0", "STT_PRECISION": "fp32",
            "STT_WEIGHT_QUANT": "int8", "STT_GGML_GPU": "1", "STT_GGML_FLASH_ATTN": "0", "STT_THREADS": "",
        },
    },
    "stt-vulkan": {
        "service": "stt", "extra": "ggml",
        "hardware": "Any Vulkan GPU (Polaris gfx803, older AMD/Intel, GTX 10 alternative)",
        "summary": "SenseVoice.cpp ggml Vulkan worker, q8_0 GGUF (scripts/setup_stt_ggml.py)",
        "env": {
            "STT_BACKEND": "ggml", "STT_DEVICE": "vulkan", "STT_PRECISION": "fp32",
            "STT_WEIGHT_QUANT": "off", "STT_GGML_GPU": "1", "STT_GGML_FLASH_ATTN": "0", "STT_THREADS": "4",
        },
    },
    "stt-cpu": {
        "service": "stt", "extra": "ggml",
        "hardware": "No usable GPU (CPU-only host)",
        "summary": "SenseVoice.cpp ggml CPU worker (or use a torch cpu extra with --backend torch)",
        "env": {
            "STT_BACKEND": "ggml", "STT_DEVICE": "cpu", "STT_PRECISION": "fp32",
            "STT_WEIGHT_QUANT": "off", "STT_GGML_GPU": "0", "STT_GGML_FLASH_ATTN": "0", "STT_THREADS": "4",
        },
    },
    "tts-cuda128": {
        "service": "tts", "extra": "cu128",
        "hardware": "NVIDIA Turing / RTX 20xx and newer (sm_75+)",
        "summary": "GPT-SoVITS PyTorch on CUDA 12.8, fp16, batch 4, CUDA graphs (default)",
        "env": {
            "TTS_DEVICE": "cuda:0", "TTS_HALF": "1", "TTS_BATCH_SIZE": "4",
            "TTS_CUDA_GRAPH": "1", "TTS_THREADS": "",
        },
    },
    "tts-cuda126": {
        "service": "tts", "extra": "cu126",
        "hardware": "NVIDIA Maxwell / Pascal / Volta (GTX 9xx/10xx; driver R560-R580)",
        "summary": "GPT-SoVITS on legacy CUDA 12.6 wheels; fp32 (Pascal fp16 is slow), batch 2",
        "env": {
            "TTS_DEVICE": "cuda:0", "TTS_HALF": "0", "TTS_BATCH_SIZE": "2",
            "TTS_CUDA_GRAPH": "1", "TTS_THREADS": "",
        },
    },
    "tts-cpu": {
        "service": "tts", "extra": "cpu",
        "hardware": "No supported GPU (Polaris gfx803, CPU-only host)",
        "summary": "GPT-SoVITS CPU fp32, batch 1, threads = physical cores (tune TTS_THREADS)",
        "env": {
            "TTS_DEVICE": "cpu", "TTS_HALF": "0", "TTS_BATCH_SIZE": "1",
            "TTS_CUDA_GRAPH": "0", "TTS_THREADS": str(max(1, (os.cpu_count() or 2) // 2)),
        },
    },
}


def profile_names() -> list[str]:
    return list(PROFILES)


def apply_profiles(names: list[str], env_file: Path) -> dict[str, str]:
    """Merge the profiles' keys into env_file, preserving unknown lines/comments; returns applied keys."""
    updates: dict[str, str] = {}
    for name in names:
        if name not in PROFILES:
            raise SystemExit(f"unknown profile {name!r}; choose from: {', '.join(PROFILES)}")
        updates.update(PROFILES[name]["env"])
    existing = env_file.read_text(encoding="utf-8").splitlines() if env_file.exists() else []
    written: set[str] = set()
    out: list[str] = []
    key_re = re.compile(r"^([A-Z][A-Z0-9_]*)=(.*)$")
    for line in existing:
        match = key_re.match(line.strip())
        if match and match.group(1) in updates:
            key = match.group(1)
            out.append(f"{key}={updates[key]}")
            written.add(key)
        else:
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
        out.append(f"uv sync --project deploy/services/{p['service']} --frozen --extra {p['extra']}")
    return out


def recommend(nvidia_cap: float | None, vulkan_gpu: bool) -> tuple[str, str]:
    if nvidia_cap is not None:
        if nvidia_cap >= 7.0:
            return "stt-cuda128", "tts-cuda128"
        if nvidia_cap >= 6.0:
            return "stt-cuda126", "tts-cuda126"
        return "stt-cpu", "tts-cpu"
    if vulkan_gpu:
        return "stt-vulkan", "tts-cpu"
    return "stt-cpu", "tts-cpu"


def detect_nvidia_cap() -> float | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in result.stdout.splitlines():
        try:
            return float(line.strip())
        except ValueError:
            continue
    return None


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
            print(f"{name:14} {p['service']} --extra {p['extra']:5} {p['hardware']}")
        return 0
    if args.command == "show":
        for name in args.names:
            p = PROFILES.get(name)
            if not p:
                raise SystemExit(f"unknown profile {name!r}; choose from: {', '.join(PROFILES)}")
            print(f"[{name}] {p['summary']}\n  hardware: {p['hardware']}\n  sync: {sync_commands([name])[0]}")
            for key, value in p["env"].items():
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
        vulkan = False
        if cap is None and not args.no_detect:
            cap = detect_nvidia_cap()
        if not args.no_detect:
            vulkan = detect_vulkan_gpu()
        stt_name, tts_name = recommend(cap, vulkan)
        print(f"detected: nvidia_compute_cap={cap} vulkan_gpu={vulkan}")
        print(f"recommended: {stt_name} {tts_name}")
        for cmd in sync_commands([stt_name, tts_name]):
            print(f"  {cmd}")
        print(f"  python scripts/gpu_profile.py apply {stt_name} {tts_name}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
