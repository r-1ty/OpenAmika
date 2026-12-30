"""Deployment GPU profile helper (scripts/gpu_profile.py): no ROCm profile, env merge, recommendations."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gpu_profile  # noqa: E402


def test_profiles_cover_legacy_cards_without_rocm():
    names = gpu_profile.profile_names()
    assert "stt-cuda126" in names and "tts-cuda126" in names
    assert "stt-vulkan" in names and "tts-cpu" in names
    assert not any("rocm" in name for name in names)
    assert gpu_profile.PROFILES["stt-vulkan"]["service"] == "stt"
    assert gpu_profile.PROFILES["stt-vulkan"]["extra"] == "ggml"
    assert gpu_profile.PROFILES["stt-cuda126"]["env"]["STT_WEIGHT_QUANT"] == "int8"
    assert gpu_profile.PROFILES["stt-cuda128"]["env"]["STT_WEIGHT_QUANT"] == "off"
    assert gpu_profile.PROFILES["tts-cuda126"]["env"]["TTS_HALF"] == "0"
    assert gpu_profile.PROFILES["tts-cuda126"]["env"]["TTS_BATCH_SIZE"] == "1"
    assert gpu_profile.PROFILES["tts-cuda126"]["env"]["TTS_PROMPT_CPU"] == "1"
    eight = gpu_profile.PROFILES["tts-cuda126-8g"]["env"]
    assert eight["TTS_HALF"] == "0" and eight["TTS_BATCH_SIZE"] == "4"
    assert eight["TTS_PROMPT_CPU"] == "0" and eight["TTS_WEIGHT_QUANT"] == "off"
    assert eight["TTS_SDPA"] == "auto" and eight["TTS_FULL_STEP_GRAPH"] == "1"
    assert eight["TTS_CUDA_FP32_FAST_PATH"] == "1"
    low = gpu_profile.PROFILES["tts-cuda126"]["env"]
    assert low["TTS_CUDA_FP32_FAST_PATH"] == "1" and low["TTS_WEIGHT_QUANT"] == "off"
    assert gpu_profile.PROFILES["tts-cuda128"]["env"]["TTS_CUDA_FP32_FAST_PATH"] == "0"
    assert gpu_profile.PROFILES["tts-cpu"]["env"]["TTS_CUDA_FP32_FAST_PATH"] == "0"


def test_apply_profiles_merges_env_and_preserves_other_lines(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("STT_PYTHON=/py/stt\nAMIKA_SERVICE_TOKEN=secret\nTTS_DEVICE=cuda:0\n# comment\n",
                        encoding="utf-8")
    updates = gpu_profile.apply_profiles(["stt-vulkan", "tts-cpu"], env_file)
    assert updates["STT_BACKEND"] == "ggml" and updates["TTS_DEVICE"] == "cpu" and updates["TTS_HALF"] == "0"
    text = env_file.read_text(encoding="utf-8")
    assert "STT_PYTHON=/py/stt" in text and "AMIKA_SERVICE_TOKEN=secret" in text and "# comment" in text
    assert "TTS_DEVICE=cpu" in text and "TTS_DEVICE=cuda:0" not in text
    assert text.count("STT_BACKEND=") == 1
    # a second apply replaces the managed keys instead of duplicating them
    gpu_profile.apply_profiles(["stt-cuda126", "tts-cuda126"], env_file)
    text = env_file.read_text(encoding="utf-8")
    assert text.count("STT_BACKEND=") == 1 and "STT_BACKEND=torch" in text
    assert text.count("TTS_DEVICE=") == 1 and "TTS_DEVICE=cuda:0" in text
    assert "TTS_DEVICE=cpu" not in text


def test_recommend_by_hardware():
    assert gpu_profile.recommend(7.5, False) == ("stt-cuda128", "tts-cuda128")
    assert gpu_profile.recommend(6.1, False) == ("stt-cuda126", "tts-cuda126")
    assert gpu_profile.recommend(6.1, False, 8.0) == ("stt-cuda126", "tts-cuda126-8g")
    assert gpu_profile.recommend(6.1, False, 3.0) == ("stt-cuda126", "tts-cuda126")
    assert gpu_profile.recommend(5.2, False) == ("stt-cpu", "tts-cpu")
    assert gpu_profile.recommend(None, True) == ("stt-vulkan", "tts-cpu")
    assert gpu_profile.recommend(None, False) == ("stt-cpu", "tts-cpu")


def test_sync_commands_use_the_profile_extra():
    assert gpu_profile.sync_commands(["stt-vulkan"]) == [
        "uv sync --project deploy/services/stt --frozen --extra ggml"]
    assert gpu_profile.sync_commands(["tts-cuda126"]) == [
        "uv sync --project deploy/services/tts --frozen --extra cu126"]
