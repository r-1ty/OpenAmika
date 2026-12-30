"""Tracked voice-engine modules stay in sync with the installer's engine file list."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_setup_tts_syncs_tracked_engine_modules_and_directories():
    setup = (ROOT / "scripts" / "setup_tts.py").read_text(encoding="utf-8")
    for name in ("main.py", "profiles.py", "weight_quant.py", "accel/__init__.py",
                 "accel/tuning.py", "accel/graphs.py", "accel/triton_fp32.py"):
        assert f'"{name}"' in setup, f"{name} is missing from ENGINE_FILES"
        assert (ROOT / "vendor" / "tts-engine" / name).is_file(), f"{name} does not exist"
    assert "dst.parent.mkdir(parents=True, exist_ok=True)" in setup


def test_gitignore_tracks_engine_profile_and_accel_files():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for line in ("!vendor/tts-engine/main.py", "!vendor/tts-engine/profiles.py",
                 "!vendor/tts-engine/weight_quant.py", "!vendor/tts-engine/accel/",
                 "!vendor/tts-engine/accel/*.py"):
        assert line in ignore
    assert "!vendor/tts-engine/triton_kernels.py" not in ignore
