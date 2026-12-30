"""Deployment GPU profile registry (scripts/gpu_profiles): profiles, matching, env merge and engine links."""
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
    assert gpu_profile.PROFILES["stt-vulkan"].service == "stt"
    assert gpu_profile.PROFILES["stt-vulkan"].extra == "ggml"
    assert gpu_profile.PROFILES["stt-cuda126"].engine_profile == "pascal-fp32"
    assert gpu_profile.PROFILES["stt-cuda128"].engine_profile == "cuda-fp32"
    assert gpu_profile.PROFILES["stt-vulkan"].rendered_env() == {"STT_PROFILE": "vulkan"}
    assert gpu_profile.PROFILES["stt-cpu"].rendered_env() == {"STT_PROFILE": "cpu"}

    low = gpu_profile.PROFILES["tts-cuda126"]
    assert low.extra == "cu126" and low.engine_profile == "pascal-fp32"
    assert low.rendered_env() == {
        "TTS_PROFILE": "pascal-fp32", "TTS_DEVICE": "cuda:0",
        "TTS_BATCH_SIZE": "1", "TTS_PROMPT_CPU": "1",
    }
    eight = gpu_profile.PROFILES["tts-cuda126-8g"]
    assert eight.extra == "cu126" and eight.engine_profile == "pascal-fp32"
    assert eight.rendered_env()["TTS_BATCH_SIZE"] == "4" and eight.rendered_env()["TTS_PROMPT_CPU"] == "0"
    new = gpu_profile.PROFILES["tts-cuda128"]
    assert new.extra == "cu128" and new.engine_profile == "turing-fp16"
    assert new.rendered_env()["TTS_PROFILE"] == "turing-fp16"
    assert gpu_profile.PROFILES["tts-cpu"].engine_profile == "cpu"
    assert gpu_profile.PROFILES["tts-cpu"].rendered_env()["TTS_DEVICE"] == "cpu"


def test_registry_references_valid_engine_profiles_and_extras():
    gpu_profile.validate_registry()
    assert len(gpu_profile.PROFILES) == 8
    assert all(p.extra for p in gpu_profile.PROFILES.values())
    assert {t.name for t in gpu_profile.TARGETS} == {
        "nvidia-turing-plus", "nvidia-pascal-8g", "nvidia-pascal-small", "vulkan", "cpu",
    }


def test_apply_profiles_merges_env_and_removes_stale_service_keys(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "STT_PYTHON=/py/stt\nAMIKA_SERVICE_TOKEN=secret\nTTS_HALF=0\nTTS_SDPA=math\n"
        "TTS_WEIGHT_QUANT=int8\nSTT_BACKEND=torch\n# comment\n",
        encoding="utf-8",
    )
    updates = gpu_profile.apply_profiles(["stt-vulkan", "tts-cpu"], env_file)
    assert updates["STT_PROFILE"] == "vulkan" and updates["TTS_PROFILE"] == "cpu"
    assert updates["TTS_DEVICE"] == "cpu"
    text = env_file.read_text(encoding="utf-8")
    assert "STT_PYTHON=/py/stt" in text and "AMIKA_SERVICE_TOKEN=secret" in text and "# comment" in text
    assert "TTS_DEVICE=cpu" in text and "TTS_DEVICE=cuda:0" not in text
    assert "STT_BACKEND=" not in text and "STT_WEIGHT_QUANT=" not in text
    assert "TTS_HALF=" not in text and "TTS_SDPA=" not in text and "TTS_WEIGHT_QUANT=" not in text
    assert text.count("STT_PROFILE=") == 1

    # Applying only a TTS profile preserves the STT service configuration.
    gpu_profile.apply_profiles(["tts-cuda128"], env_file)
    text = env_file.read_text(encoding="utf-8")
    assert "TTS_PROFILE=turing-fp16" in text and "STT_PROFILE=vulkan" in text
    assert text.count("TTS_PROFILE=") == 1 and "TTS_DEVICE=cpu" not in text
    assert "TTS_BATCH_SIZE=4" in text

    # A second apply replaces managed keys instead of duplicating them.
    gpu_profile.apply_profiles(["stt-cuda126", "tts-cuda126"], env_file)
    text = env_file.read_text(encoding="utf-8")
    assert text.count("STT_PROFILE=") == 1 and "STT_PROFILE=pascal-fp32" in text
    assert "STT_BACKEND=" not in text
    assert text.count("TTS_PROFILE=") == 1 and "TTS_PROFILE=pascal-fp32" in text
    assert "TTS_BATCH_SIZE=1" in text and "TTS_PROMPT_CPU=1" in text
    assert "TTS_BATCH_SIZE=4" not in text


def test_profile_managed_keys_do_not_include_user_paths():
    tts = gpu_profile.MANAGED_ENV_KEYS["tts"]
    stt = gpu_profile.MANAGED_ENV_KEYS["stt"]
    assert "TTS_PYTHON" not in tts and "TTS_REF_MAX_S" not in tts
    assert "STT_PYTHON" not in stt and "STT_MODEL" not in stt
    assert gpu_profile.MANAGED_ENV_KEYS["tts"] >= {
        "TTS_PROFILE", "TTS_HALF", "TTS_BATCH_SIZE", "TTS_SDPA", "TTS_CUDA_FP32_FAST_PATH",
    }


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
