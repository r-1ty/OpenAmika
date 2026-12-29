"""The fork's default port block (8028-8034) is in the shipped example and in code fallbacks."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("openamika_launch_port_defaults", ROOT / "launch.py")
launch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launch)


def test_shipped_settings_use_the_8028_block():
    cfg = json.loads((ROOT / "settings.example.json").read_text(encoding="utf-8"))
    assert cfg["chat_port"] == 8028
    assert cfg["brain_port"] == 8029
    assert cfg["messengers_port"] == 8030
    assert cfg["tts_url"] == "http://127.0.0.1:8031"
    assert cfg["services"]["tts"]["command"][cfg["services"]["tts"]["command"].index("--port") + 1] == "8031"
    assert cfg["services"]["tts"]["health"] == "http://127.0.0.1:8031/ping"
    assert cfg["embedder"]["port"] == 8032
    assert cfg["vision"]["port"] == 8033


def test_code_fallbacks_match_the_block():
    assert launch.messengers_port({}) == 8030
    api = (ROOT / "speech" / "api.py").read_text(encoding="utf-8")
    assert 'HANE_URL = os.getenv("HANE_URL", "http://127.0.0.1:8029")' in api
    assert 'TTS_URL = os.getenv("AMIKA_TTS_URL", "http://127.0.0.1:8031")' in api
    assert 'int(os.getenv("YUMEHA_PORT", "8028"))' in api
    assert 'MESSENGERS_URL = os.getenv("AMIKA_MESSENGERS_URL", "http://127.0.0.1:8030")' in api
    webui = (ROOT / "brain" / "webui.py").read_text(encoding="utf-8")
    assert 'int(os.getenv("HANE_PORT", "8029"))' in webui
    assert "os.getenv('AMIKA_EMBEDDING_URL') or cfg.get('embedding_url') or 'http://127.0.0.1:8032'" in (
        ROOT / "brain" / "f_bridge.py").read_text(encoding="utf-8")
    vlm = (ROOT / "vision" / "vlm_service.py").read_text(encoding="utf-8")
    assert 'parser.add_argument("--port", type=int, default=8033)' in vlm
    assert 'default="ws://127.0.0.1:8028/ws/vlm_feed"' in vlm
    stt = (ROOT / "speech" / "stt_api.py").read_text(encoding="utf-8")
    assert "DEFAULT_PORT = 8034" in stt
