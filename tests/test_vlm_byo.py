"""Gateway-owned vision against a bring-your-own OpenAI-compatible multimodal endpoint."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

pytest.importorskip("PIL")
from speech.vlm_direct import DirectVision, OpenAICompatibleBackend  # noqa: E402


class FakeVLM:
    def __init__(self):
        self.requests = []
        self.status = 200
        self.content = "a desk and a lamp"
        self.error_body = "upstream failed"
        self.slow = 0.0
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                owner.requests.append({
                    "path": self.path,
                    "authorization": self.headers.get("Authorization"),
                    "content_type": self.headers.get("Content-Type"),
                    "body": body,
                })
                if owner.slow:
                    time.sleep(owner.slow)
                if owner.status != 200:
                    data = owner.error_body.encode("utf-8")
                    self.send_response(owner.status)
                else:
                    data = json.dumps({"choices": [{"message": {"content": owner.content}}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture()
def fake_vlm():
    server = FakeVLM()
    try:
        yield server
    finally:
        server.close()


def wait_for(predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.03)
    return False


def make_vision(fake_vlm, **kwargs):
    params = dict(max_dps=50.0, retry_cooldown_s=0.05)
    params.update(kwargs)
    vision = DirectVision(f"http://127.0.0.1:{fake_vlm.port}/v1/", "test-vlm", "secret-key", **params)
    vision.feed.decode = lambda raw, source: np.full((24, 32, 3), raw[0], dtype=np.uint8)
    return vision


def test_direct_vision_sends_the_standard_chat_completions_contract(fake_vlm):
    fake_vlm.content = "a person at a desk"
    vision = make_vision(fake_vlm)
    vision.start(json.dumps({"type": "prompt_update", "prompt": "describe the camera",
                             "prompts": {"screen": "describe the screen"}}))
    try:
        vision.submit_frame(bytes([20]), "camera", True)
        assert wait_for(lambda: vision.latest()["description"] == "a person at a desk")
        assert len(fake_vlm.requests) == 1
        request = fake_vlm.requests[0]
        assert request["path"] == "/v1/chat/completions"
        assert request["authorization"] == "Bearer secret-key"
        assert request["content_type"] == "application/json"
        body = request["body"]
        assert body["model"] == "test-vlm" and body["stream"] is False
        content = body["messages"][0]["content"]
        assert content[0] == {"type": "text", "text": "describe the camera"}
        assert content[1]["type"] == "image_url"
        assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        status = vision.status()
        assert status["ok"] and status["backend"] == "openai-compatible"
        assert status["model"] == "test-vlm" and status["requests"] == 1
        assert "secret-key" not in json.dumps(status)

        # An unchanged frame does not call the endpoint again.
        vision.submit_frame(bytes([20]), "camera", False)
        time.sleep(0.25)
        assert len(fake_vlm.requests) == 1

        # The shared screen keeps its own prompt and description.
        fake_vlm.content = "a code editor"
        vision.on_text(json.dumps({"type": "prompt_update", "prompt": "describe the camera",
                                   "prompts": {"screen": "describe the screen"}}))
        vision.submit_frame(bytes([200]), "screen", True)
        assert wait_for(lambda: vision.latest()["screen"] == "a code editor")
        screen = fake_vlm.requests[-1]["body"]["messages"][0]["content"]
        assert screen[0] == {"type": "text", "text": "describe the screen"}
        assert vision.latest()["description"] == "a person at a desk"
    finally:
        vision.stop()


def test_endpoint_errors_mark_status_down_without_leaking_the_key_and_recover(fake_vlm):
    fake_vlm.status = 500
    fake_vlm.error_body = "provider echoed secret-key"
    vision = make_vision(fake_vlm)
    vision.start()
    try:
        vision.submit_frame(bytes([30]), "camera", True)
        assert wait_for(lambda: vision.status()["failures"] == 1)
        status = vision.status()
        assert status["ok"] is False and status["model_loaded"] is False
        assert "secret-key" not in json.dumps(status)
        assert "HTTP 500" in status["last_error"]

        fake_vlm.status = 200
        fake_vlm.content = "a recovered scene"
        time.sleep(0.08)                         # past the short retry cooldown
        vision.submit_frame(bytes([90]), "camera", False)
        assert wait_for(lambda: vision.latest()["description"] == "a recovered scene")
        status = vision.status()
        assert status["ok"] is True and status["model_loaded"] is True
        assert status["failures"] == 1 and status["requests"] == 2
    finally:
        vision.stop()


def test_backend_accepts_content_parts_and_needs_http_endpoint():
    backend = OpenAICompatibleBackend("http://[::1]:8033/v1", "m")
    assert backend.url == "http://[::1]:8033/v1/chat/completions"
    assert backend._content_text({"choices": [{"message": {"content": [{"type": "text", "text": "hi"}]}}]}) == "hi"
    with pytest.raises(RuntimeError):
        backend._content_text({"choices": [{"message": {"content": ""}}]})
    with pytest.raises(ValueError):
        OpenAICompatibleBackend("gpu-host:8033", "m")
    with pytest.raises(ValueError):
        OpenAICompatibleBackend("http://gpu:8033/v1", "")
    backend = OpenAICompatibleBackend("http://user:password@gpu:8033/v1?token=abc", "m")
    assert backend.status()["endpoint"] == "http://gpu:8033/v1"
