"""Split-deployment packaging: service-scoped uv projects, no VLM environment and no full-stack setup on either host."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVICES = ROOT / "deploy" / "services"


def project(name):
    return tomllib.loads((SERVICES / name / "pyproject.toml").read_text(encoding="utf-8"))


def test_each_split_service_has_an_independent_uv_project_and_lock():
    assert sorted(p.name for p in SERVICES.iterdir() if p.is_dir()) == ["brain", "embedder", "gateway", "stt", "tts"]
    for name in ("brain", "embedder", "gateway", "stt", "tts"):
        assert (SERVICES / name / "pyproject.toml").is_file()
        assert (SERVICES / name / "uv.lock").is_file()
        data = project(name)
        assert data["tool"]["uv"]["package"] is False
        assert data["project"]["requires-python"]


def test_gateway_has_no_stt_or_vlm_runtime_and_brain_has_no_gpu_stack():
    gateway = " ".join(project("gateway")["project"]["dependencies"]).lower()
    assert "funasr" not in gateway and "modelscope" not in gateway and "transformers" not in gateway
    assert "torch==2.10.0" in gateway and "opencv-python-headless" in gateway
    brain = " ".join(project("brain")["project"]["dependencies"]).lower()
    assert "torch" not in brain and "sentence-transformers" not in brain
    assert "discord.py" in " ".join(project("brain")["project"]["optional-dependencies"]["messengers"]).lower()
    stt = project("stt")
    stt_base = " ".join(stt["project"]["dependencies"]).lower()
    assert "fastapi" in stt_base and "torch" not in stt_base and "funasr" not in stt_base
    stt_extras = stt["project"]["optional-dependencies"]
    assert set(stt_extras) == {"cu128", "cu126", "cpu", "ggml"}
    for extra in ("cu128", "cu126", "cpu"):
        deps = " ".join(stt_extras[extra]).lower()
        assert "torch==2.10.0" in deps and "torchaudio==2.10.0" in deps
        assert "funasr" in deps and "modelscope" in deps
    assert stt_extras["ggml"] == []
    embedder = project("embedder")
    embedder_base = " ".join(embedder["project"]["dependencies"]).lower()
    assert "torch" not in embedder_base and "sentence-transformers" not in embedder_base
    embedder_extras = embedder["project"]["optional-dependencies"]
    assert set(embedder_extras) == {"cu128", "cu126"}
    for extra in ("cu128", "cu126"):
        deps = " ".join(embedder_extras[extra]).lower()
        assert "torch==2.10.0" in deps and "sentence-transformers" in deps
    tts = project("tts")
    assert tts["project"]["requires-python"] == ">=3.11,<3.12"
    tts_base = " ".join(tts["project"]["dependencies"]).lower()
    assert "numpy==1.26.4" in tts_base and "torch" not in tts_base
    tts_extras = tts["project"]["optional-dependencies"]
    assert set(tts_extras) == {"cu128", "cu126", "cpu"}
    for extra in ("cu128", "cu126", "cpu"):
        deps = " ".join(tts_extras[extra]).lower()
        assert "torch==2.9.1" in deps and "torchaudio==2.9.1" in deps and "transformers==4.57.6" in deps
    # uv conflicting extras: accelerator builds are mutually exclusive; no ROCm profile was added
    for name in ("stt", "embedder", "tts"):
        data = project(name)
        assert data["tool"]["uv"]["conflicts"]
        indexes = " ".join(i["url"] for i in data["tool"]["uv"]["index"])
        assert "cu128" in indexes and "cu126" in indexes and "rocm" not in indexes
        if name != "embedder":
            assert "cpu" in indexes
    # The STT lock must stay installable on Linux Python 3.11/3.12: old source-only numba/llvmlite fail to build there.
    stt_lock = (SERVICES / "stt" / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "numba"\nversion = "0.53.1"' not in stt_lock
    assert 'name = "llvmlite"\nversion = "0.36.0"' not in stt_lock
    assert "numpy<2.6" in " ".join(project("stt")["project"]["dependencies"])


def test_compose_templates_use_service_environments_and_have_no_vlm_unit():
    always = (ROOT / "deploy" / "always-on" / "systemd-compose.yaml.example").read_text(encoding="utf-8")
    gpu = (ROOT / "deploy" / "gpu" / "systemd-compose.yaml.example").read_text(encoding="utf-8")
    assert "${GATEWAY_PYTHON" in always and "${BRAIN_PYTHON" in always
    assert "${PYTHON" not in always
    assert "vision:" not in gpu and "VISION_PYTHON" not in gpu
    for service in ("stt:", "tts:", "embedder:"):
        assert service in gpu
    gpu_env = (ROOT / "deploy" / "gpu" / ".env.example").read_text(encoding="utf-8")
    assert "VISION_PYTHON" not in gpu_env and "VLM_FEED_MODE" not in gpu_env
    assert "AMIKA_VLM_*" in gpu_env
    always_env = (ROOT / "deploy" / "always-on" / ".env.example").read_text(encoding="utf-8")
    assert "AMIKA_VLM_ENDPOINT" in always_env and "AMIKA_VLM_MODEL" in always_env
    assert "\nAMIKA_VLM_URL=" not in always_env.replace("# AMIKA_VLM_URL=", "")


def test_deploy_readme_uses_uv_and_describes_the_vlm_contract():
    text = (ROOT / "deploy" / "README.md").read_text(encoding="utf-8")
    assert "uv sync --project deploy/services/gateway --frozen" in text
    assert "uv sync --project deploy/services/stt --frozen" in text
    assert "--extra cu128" in text and "--extra cu126" in text and "--extra ggml" in text
    assert "setup_core.py" in text and "Do not run" in text
    assert "POST {AMIKA_VLM_ENDPOINT}/chat/completions" in text
    assert "image_url" in text and "bring-your-own" in text.lower()
    assert "--managed-python" in text
    assert "GPU compatibility and profiles" in text
    assert "scripts/setup_stt_ggml.py" in text and "gpu_profile.py" in text
    assert "no rocm profile" in text.lower()
