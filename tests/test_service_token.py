"""The shared service-token layer (service_token.py): env/header helpers, server policy, and the FastAPI/ASGI adapter."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import service_token  # noqa: E402
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route, WebSocketRoute
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

TOKEN = "svc-token"


def test_env_token_and_request_headers(monkeypatch):
    assert service_token.env_token({}) == ""
    assert service_token.env_token({service_token.TOKEN_ENV: "  tok  "}) == "tok"
    assert service_token.request_headers("tok") == {service_token.TOKEN_HEADER: "tok"}
    assert service_token.request_headers("") == {}
    monkeypatch.setenv(service_token.TOKEN_ENV, " from-env ")
    assert service_token.env_token() == "from-env"
    assert service_token.request_headers() == {service_token.TOKEN_HEADER: "from-env"}


def test_header_lookup_is_case_insensitive_and_reads_asgi_headers():
    assert service_token.header_token({"x-amika-service-token": "tok"}) == "tok"
    assert service_token.header_token({"X-AMIKA-SERVICE-TOKEN": "tok"}) == "tok"
    assert service_token.header_token([(b"x-amika-service-token", b"tok")]) == "tok"
    assert service_token.header_token({"Host": "x"}) == ""


@pytest.mark.parametrize("peer,expected", [
    ("127.0.0.1", True), ("127.0.0.2", True), ("::1", True), ("0:0:0:0:0:0:0:1", True),
    ("::ffff:127.0.0.1", True), ("::1%lo", True), ("localhost", True),
    ("192.168.1.50", False), ("2001:db8::1", False), (None, False), ("", False),
])
def test_loopback_peers(peer, expected):
    assert service_token.is_loopback_peer(peer) is expected


def test_refusal_policy():
    headers = {service_token.TOKEN_HEADER: TOKEN}
    assert service_token.request_refusal(TOKEN, {}, "127.0.0.1") == service_token.REFUSED_TOKEN
    assert service_token.request_refusal(TOKEN, {service_token.TOKEN_HEADER: "wrong"}, "127.0.0.1") == service_token.REFUSED_TOKEN
    assert service_token.request_refusal(TOKEN, headers, "192.168.1.50") is None
    assert service_token.request_refusal("", {}, "127.0.0.1") is None
    assert service_token.request_refusal("", {}, "192.168.1.50") == service_token.REFUSED_LAN
    assert service_token.request_refusal(TOKEN, {}, "192.168.1.50", public=True) is None
    assert service_token.request_refusal("", {}, "192.168.1.50", public=True) is None


def _app(public=("/health",), token=TOKEN):
    async def home(request):
        return PlainTextResponse("ok")

    async def health(request):
        return PlainTextResponse("ok")

    async def ws(websocket):
        await websocket.accept()
        await websocket.send_text("ok")
        await websocket.close()

    app = Starlette(routes=[Route("/", home), Route("/health", health), WebSocketRoute("/ws", ws)])
    app.add_middleware(service_token.ServiceTokenMiddleware, token=token, public=set(public))
    return app


def test_asgi_middleware_requires_the_token_except_public_health():
    with TestClient(_app()) as client:
        assert client.get("/").status_code == 403
        assert client.get("/", headers={service_token.TOKEN_HEADER: "wrong"}).status_code == 403
        assert client.get("/", headers={service_token.TOKEN_HEADER: TOKEN}).status_code == 200
        assert client.get("/health").status_code == 200
        with pytest.raises(WebSocketDisconnect) as refused:
            with client.websocket_connect("/ws"):
                pass
        assert refused.value.code == 1008
        with client.websocket_connect("/ws", headers={service_token.TOKEN_HEADER: TOKEN}) as sock:
            assert sock.receive_text() == "ok"


def test_asgi_middleware_without_a_token_serves_loopback_only():
    app = _app(token="")
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        assert client.get("/").status_code == 200
    with TestClient(app, client=("192.168.1.50", 50000)) as client:
        assert client.get("/").status_code == 403
        assert client.get("/health").status_code == 200
