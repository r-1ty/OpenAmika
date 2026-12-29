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
    stt = " ".join(project("stt")["project"]["dependencies"]).lower()
    assert "funasr" in stt and "fastapi" in stt
    embedder = " ".join(project("embedder")["project"]["dependencies"]).lower()
    assert "sentence-transformers" in embedder
    tts = project("tts")
    assert tts["project"]["requires-python"] == ">=3.11,<3.12"
    assert "numpy==1.26.4" in " ".join(tts["project"]["dependencies"]).lower()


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
    assert "setup_core.py" in text and "Do not run" in text
    assert "POST {AMIKA_VLM_ENDPOINT}/chat/completions" in text
    assert "image_url" in text and "bring-your-own" in text.lower()
    assert "--managed-python" in text
