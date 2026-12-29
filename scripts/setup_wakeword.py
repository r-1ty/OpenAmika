#!/usr/bin/env python3
"""Download the browser wake-word models (openWakeWord ONNX assets) into ui/vendor/wake/models/.

The models are not committed (see .gitignore); the openWakeWord browser runtime in ui/vendor/wake/ is. Run this once
on the machine that serves the UI (the always-on host with the speech gateway):

    python scripts/setup_wakeword.py            # melspectrogram, embedding and the hey_jarvis classifier
    python scripts/setup_wakeword.py --list     # what is already there

A custom wake word ("hey amika") is a classifier .onnx trained with openWakeWord's automatic training notebook and
placed in the same folder as ``hey_amika.onnx``. Pick it in Use → Settings → Microphone mode → Wake word.

Downloads come from the openWakeWord v0.5.1 GitHub release (Apache-2.0; the model files are published there for this
purpose). Existing files are kept.
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "ui" / "vendor" / "wake" / "models"
BASE = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1"
DEFAULT_MODELS = ("melspectrogram.onnx", "embedding_model.onnx", "hey_jarvis_v0.1.onnx")


def download(name: str) -> bool:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODELS_DIR / name
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"  ok    {name} ({dest.stat().st_size // 1024} KB, already present)")
        return True
    url = f"{BASE}/{name}"
    print(f"  fetch {name} ...", end="", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(dest.with_suffix(dest.suffix + ".part"), "wb") as f:
            while True:
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                f.write(chunk)
        dest.with_suffix(dest.suffix + ".part").replace(dest)
        print(f" {dest.stat().st_size // 1024} KB")
        return True
    except Exception as error:  # noqa: BLE001
        part = dest.with_suffix(dest.suffix + ".part")
        # Some Python installs on Windows reject GitHub's certificate chain; curl uses the system store.
        import shutil
        import subprocess
        curl = shutil.which("curl")
        if curl:
            try:
                done = subprocess.run([curl, "-fsSL", "-o", str(part), url], timeout=120)
                if done.returncode == 0 and part.is_file() and part.stat().st_size > 0:
                    part.replace(dest)
                    print(f" {dest.stat().st_size // 1024} KB")
                    return True
            except Exception:
                pass
        print(f" failed: {error}")
        try:
            part.unlink()
        except OSError:
            pass
        return False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="list the model files present")
    parser.add_argument("models", nargs="*", help="specific model files to fetch (default: mel, embedding, hey_jarvis)")
    args = parser.parse_args(argv)
    if args.list:
        have = sorted(p.name for p in MODELS_DIR.glob("*.onnx")) if MODELS_DIR.is_dir() else []
        print("\n".join(have) if have else "no wake-word models downloaded yet")
        return 0
    names = args.models or DEFAULT_MODELS
    ok = all(download(name) for name in names)
    if ok:
        print(f"Wake-word models are in {MODELS_DIR}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
