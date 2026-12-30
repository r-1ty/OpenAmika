#!/usr/bin/env python3
"""Build the SenseVoice.cpp ggml/Vulkan worker and download a pinned GGUF model for the STT ggml backend.

    python scripts/setup_stt_ggml.py                  # Vulkan build + q8_0 model (default)
    python scripts/setup_stt_ggml.py --model fp16     # higher accuracy, larger
    python scripts/setup_stt_ggml.py --cpu-only       # build without Vulkan (CPU inference)
    python scripts/setup_stt_ggml.py --skip-build --skip-model

Outputs:
    vendor/stt-ggml/SenseVoice.cpp/build/bin/sense-voice-worker
    speech/models/ggml/sense-voice-small-<model>.gguf

Standard library only. The source checkout is pinned to a commit of lovemefan/SenseVoice.cpp (MIT) and its ggml
submodule; Model weights are under the FunASR Model Open Source License Agreement. Build prerequisites on Linux:
git, cmake, a C++17 compiler, and for Vulkan the Vulkan headers/loader and glslc (vulkan-sdk or the distro packages
libvulkan-dev + glslang-tools / vulkan-devel + shaderc).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "stt-ggml"
SRC = VENDOR / "SenseVoice.cpp"
BUILD = SRC / "build"
WORKER_SRC = ROOT / "deploy" / "services" / "stt" / "ggml" / "sensevoice_worker.cc"
MODELS = ROOT / "speech" / "models" / "ggml"
BUILD_CANDIDATES = (
    (BUILD / "bin" / "sense-voice-worker",) if os.name != "nt" else
    (BUILD / "bin" / "Release" / "sense-voice-worker.exe", BUILD / "bin" / "sense-voice-worker.exe")
)
WORKER_BIN = BUILD_CANDIDATES[0]

SENSEVOICE_CPP_GIT = "https://github.com/lovemefan/SenseVoice.cpp.git"
SENSEVOICE_CPP_COMMIT = "6503f51c2357034e1443c86dabeb24ad026c4b45"  # main @ 2025-12-19

MODEL_REPO = "https://huggingface.co/lovemefan/sense-voice-gguf/resolve/main"
MODELS_INFO = {
    # name: (file, size, sha256)
    "q8_0": ("sense-voice-small-q8_0.gguf", 291985952,
             "f92beb119d07e42a96e3fbe6fbbb172910026f26b724c2b10fd75654c23d6912"),
    "fp16": ("sense-voice-small-fp16.gguf", 470292448,
             "c49cf06c38af3d679d4d0ce6fece0c74cabfc911c521a5b9c25469595f9d0be5"),
    "q5_k": ("sense-voice-small-q5_k.gguf", 209705504,
             "1065887307d47b91e2c9d0e1f5080f9f9f80049a4ae1658659e4b1283b6a1112"),
}
CHUNK = 1 << 20


def log(msg: str) -> None:
    print(f"[ggml-stt] {msg}", flush=True)


def run(cmd: list[str], cwd: Path | None = None) -> None:
    log("$ " + " ".join(cmd))
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode != 0:
        raise SystemExit(f"command failed ({result.returncode}): {' '.join(cmd)}")


def require_tool(name: str, hint: str) -> str:
    path = shutil.which(name)
    if not path:
        raise SystemExit(f"missing {name}: {hint}")
    return path


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def source_commit() -> str:
    try:
        result = subprocess.run(["git", "-C", str(SRC), "rev-parse", "HEAD"], capture_output=True, text=True)
        return result.stdout.strip()
    except OSError:
        return ""


def checkout_source() -> None:
    require_tool("git", "install git to fetch SenseVoice.cpp")
    if SRC.exists() and not (SRC / ".git").exists():
        raise SystemExit(f"{SRC} exists but is not a git checkout; move it away and re-run")
    if not SRC.exists():
        VENDOR.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", SENSEVOICE_CPP_GIT, str(SRC)])
    elif source_commit() != SENSEVOICE_CPP_COMMIT:
        run(["git", "-C", str(SRC), "fetch", "--depth", "1", "origin", SENSEVOICE_CPP_COMMIT])
        run(["git", "-C", str(SRC), "checkout", "--force", SENSEVOICE_CPP_COMMIT])
    run(["git", "-C", str(SRC), "submodule", "update", "--init", "--recursive"])
    log(f"SenseVoice.cpp @ {source_commit()[:10]}")


def install_worker_source() -> None:
    target = SRC / "sense-voice" / "csrc" / "sensevoice_worker.cc"
    shutil.copyfile(WORKER_SRC, target)
    cmake_file = SRC / "sense-voice" / "CMakeLists.txt"
    text = cmake_file.read_text(encoding="utf-8")
    if "sense-voice-worker" not in text:
        text += ("\nadd_executable(sense-voice-worker csrc/sensevoice_worker.cc)\n"
                 "target_link_libraries(sense-voice-worker PRIVATE sense-voice-core ggml)\n")
        cmake_file.write_text(text, encoding="utf-8")
    # Upstream passes a hardcoded `true` as the debug flag in single-utterance feature extraction, writing a
    # multi-megabyte fbank_lfr_cmvn_feature.json into the service's working directory on every request. Respect the
    # caller's debug flag instead (pinned upstream commit has this exact call).
    frontend_call = SRC / "sense-voice" / "csrc" / "sense-voice.cc"
    source_text = frontend_call.read_text(encoding="utf-8")
    old = "n_threads, true, cmvn, state->feature);"
    if old in source_text:
        fixed = source_text.replace(old, "n_threads, debug, cmvn, state->feature);", 1)
        frontend_call.write_text(fixed, encoding="utf-8")


def build_worker(cpu_only: bool) -> None:
    require_tool("cmake", "install cmake (3.12+), a C++17 compiler and git")
    if not cpu_only:
        require_tool("glslc", "install a Vulkan SDK / glslang-tools to build the Vulkan backend "
                             "(or pass --cpu-only)")
    configure = [
        "cmake", "-S", str(SRC), "-B", str(BUILD),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSENSE_VOICE_BUILD_EXAMPLES=OFF",
        f"-DGGML_VULKAN={'OFF' if cpu_only else 'ON'}",
    ]
    run(configure)
    jobs = max(1, (os.cpu_count() or 2) // 2)
    run(["cmake", "--build", str(BUILD), "--config", "Release", "--target", "sense-voice-worker",
         "--parallel", str(jobs)])
    built = next((path for path in BUILD_CANDIDATES if path.is_file()), None)
    if built is None:
        raise SystemExit(f"build finished but no sense-voice-worker binary was found under {BUILD / 'bin'}")
    log(f"built {built}")


def download_model(name: str) -> Path:
    filename, size, sha = MODELS_INFO[name]
    MODELS.mkdir(parents=True, exist_ok=True)
    target = MODELS / filename
    if target.is_file() and target.stat().st_size == size and sha256_of(target) == sha:
        log(f"model already present and verified: {target}")
        return target
    part = MODELS / (filename + ".part")
    url = f"{MODEL_REPO}/{filename}"
    log(f"downloading {filename} ({size / 1e6:.0f} MB) from Hugging Face")
    request = urllib.request.Request(url, headers={"User-Agent": "OpenAmika-setup/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
            done = 0
            last = 0
            while True:
                block = response.read(CHUNK)
                if not block:
                    break
                out.write(block)
                done += len(block)
                if size > 10 * CHUNK and done - last >= 16 * CHUNK:
                    last = done
                    sys.stdout.write(f"\r    {done * 100 // size:3d}%  {done / 1e6:,.0f} / {size / 1e6:,.0f} MB")
                    sys.stdout.flush()
            if size > 10 * CHUNK:
                sys.stdout.write("\n")
    except (urllib.error.URLError, OSError, TimeoutError) as error:
        part.unlink(missing_ok=True)
        raise SystemExit(f"download failed: {error}") from None
    if part.stat().st_size != size or sha256_of(part) != sha:
        part.unlink(missing_ok=True)
        raise SystemExit(f"{filename}: size or SHA-256 does not match the pinned SenseVoice GGUF; download discarded")
    part.replace(target)
    log(f"model ready: {target}")
    return target


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the SenseVoice.cpp ggml worker and download a GGUF model")
    parser.add_argument("--model", choices=sorted(MODELS_INFO), default="q8_0",
                        help="GGUF quantization to download (default: q8_0)")
    parser.add_argument("--cpu-only", action="store_true", help="build without the Vulkan backend")
    parser.add_argument("--skip-build", action="store_true", help="do not clone/configure/build the worker")
    parser.add_argument("--skip-model", action="store_true", help="do not download the model")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    if not args.skip_build:
        checkout_source()
        install_worker_source()
        build_worker(cpu_only=args.cpu_only)
    model_path = None if args.skip_model else download_model(args.model)
    log("")
    log("ggml STT ready. On the GPU host .env set:")
    log("  STT_BACKEND=ggml")
    built = next((path for path in BUILD_CANDIDATES if path.is_file()), WORKER_BIN)
    log(f"  STT_GGML_BIN={built}")
    if model_path:
        log(f"  STT_GGML_MODEL={model_path}")
    if args.cpu_only:
        log("  STT_GGML_GPU=0")
    log("and sync the torch-free STT environment: uv sync --project deploy/services/stt --frozen --extra ggml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
