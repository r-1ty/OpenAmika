"""Remote access to the always-on gateway: single-user login, session cookie, fail-closed, rate limiting (remote_auth.py)."""
import sys
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route, WebSocketRoute
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "speech"))
import local_guard  # noqa: E402
import remote_auth  # noqa: E402
from remote_auth import RemoteAuth, RateLimiter, check_session, client_ip, hash_password, make_session, verify_password  # noqa: E402

HASH = hash_password("correct horse", salt=b"0123456789abcdef", n=2 ** 10)
SECRET = "a-test-session-secret-that-is-long-enough"
TUNNEL = {"Host": "amika.example.com", "X-Forwarded-For": "203.0.113.7", "X-Forwarded-Proto": "https",
          "CF-Connecting-IP": "203.0.113.7"}


class Clock:
    def __init__(self):
        self.t = 1000.0

    def now(self):
        return self.t

    def mono(self):
        return self.t


def build(configured=True, limiter=None, clock=None, with_guard=False):
    async def home(request):
        return PlainTextResponse("home")

    async def data(request):
        return JSONResponse({"ok": True})

    async def change(request):
        return JSONResponse({"changed": True})

    async def dialog(ws):
        await ws.accept()
        await ws.send_text("ready")
        await ws.close()

    routes = [Route("/", home), Route("/use", home), Route("/api/data", data),
              Route("/api/change", change, methods=["POST"]), WebSocketRoute("/ws/dialog", dialog)]
    middleware = []
    if with_guard:
        middleware.append(Middleware(local_guard.LocalGuard, extra_hosts="amika.example.com"))
    middleware.append(Middleware(RemoteAuth, password_hash=HASH if configured else "",
                                 session_secret=SECRET if configured else "", limiter=limiter,
                                 now=(clock.now if clock else None), mono=(clock.mono if clock else None)))
    return Starlette(routes=routes, middleware=middleware)


def test_password_hashing_roundtrip_and_malformed_hashes():
    assert verify_password("correct horse", HASH)
    assert not verify_password("wrong", HASH)
    assert not verify_password("correct horse", "scrypt$bad")
    assert not verify_password("correct horse", "")
    assert hash_password("x").startswith("scrypt$")


def test_session_tokens_are_signed_and_expire():
    token = make_session(SECRET, 60, now=100, nonce="n1")
    assert check_session(token, SECRET, now=120)
    assert not check_session(token, SECRET, now=161)
    assert not check_session(token, "another-secret", now=120)
    assert not check_session(token + "x", SECRET, now=120)
    assert not check_session("", SECRET, now=120)


def test_direct_local_requests_skip_login():
    app = build()
    with TestClient(app, client=("127.0.0.1", 50000), base_url="http://localhost:8028") as client:
        assert client.get("/use").status_code == 200
        assert client.post("/api/change", json={}).status_code == 200
        with client.websocket_connect("/ws/dialog", headers={"Host": "localhost:8028"}) as ws:
            assert ws.receive_text() == "ready"


def test_tunnel_requests_need_login_and_api_sockets_are_refused():
    app = build()
    with TestClient(app, client=("127.0.0.1", 50000), base_url="https://amika.example.com") as client:
        r = client.get("/use", headers=TUNNEL, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"].startswith("/login?next=")
        assert client.get("/api/data", headers=TUNNEL).status_code == 401
        assert client.post("/api/change", headers=TUNNEL, json={}).status_code == 401
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/dialog", headers=TUNNEL):
                pass


def test_missing_auth_configuration_fails_closed_for_remote_requests():
    app = build(configured=False)
    with TestClient(app, client=("127.0.0.1", 50000), base_url="https://amika.example.com") as client:
        assert client.get("/api/data", headers=TUNNEL).status_code == 403
        r = client.get("/use", headers=TUNNEL, follow_redirects=False)
        assert r.status_code == 403
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/dialog", headers=TUNNEL):
                pass
    with TestClient(app, client=("127.0.0.1", 50000), base_url="http://localhost:8028") as client:
        assert client.get("/use").status_code == 200


def test_login_sets_a_secure_httponly_cookie_and_grants_http_and_ws():
    app = build()
    with TestClient(app, client=("127.0.0.1", 50000), base_url="https://amika.example.com") as client:
        page = client.get("/login", headers=TUNNEL)
        assert page.status_code == 200 and "sign in" in page.text.lower()
        bad = client.post("/login", headers=TUNNEL, data={"password": "nope", "next": "/use"}, follow_redirects=False)
        assert bad.status_code == 401 and "not right" in bad.text
        ok = client.post("/login", headers=TUNNEL,
                         data={"password": "correct horse", "remember": "1", "next": "/use"}, follow_redirects=False)
        assert ok.status_code == 303 and ok.headers["location"] == "/use"
        cookie = ok.headers["set-cookie"]
        assert "amika_session=" in cookie and "HttpOnly" in cookie and "SameSite=Lax" in cookie and "Secure" in cookie
        assert "Max-Age=" in cookie
        assert client.get("/api/data", headers=TUNNEL).status_code == 200
        session = client.cookies.get("amika_session")
        with client.websocket_connect("/ws/dialog", headers={**TUNNEL, "Cookie": f"amika_session={session}"}) as ws:
            assert ws.receive_text() == "ready"
        out = client.get("/logout", headers=TUNNEL, follow_redirects=False)
        assert out.status_code == 303 and "Max-Age=0" in out.headers["set-cookie"]
        assert client.get("/api/data", headers=TUNNEL).status_code == 401


def test_next_redirect_cannot_leave_the_site_and_non_remembered_cookies_are_session_cookies():
    app = build()
    with TestClient(app, client=("127.0.0.1", 50000), base_url="https://amika.example.com") as client:
        for evil in ("//evil.example", "https://evil.example", "/\\evil", "evil"):
            ok = client.post("/login", headers=TUNNEL, data={"password": "correct horse", "next": evil},
                             follow_redirects=False)
            assert ok.status_code == 303 and ok.headers["location"] == "/"
        ok = client.post("/login", headers=TUNNEL, data={"password": "correct horse"}, follow_redirects=False)
        assert ok.status_code == 303 and "Max-Age=" not in ok.headers["set-cookie"]


def test_login_is_rate_limited_per_client_ip_with_retry_after():
    clock = Clock()
    limiter = RateLimiter(login_limit=2, login_window_s=60, http_capacity=100)
    app = build(limiter=limiter, clock=clock)
    with TestClient(app, client=("127.0.0.1", 50000), base_url="https://amika.example.com") as client:
        for _ in range(2):
            r = client.post("/login", headers=TUNNEL, data={"password": "wrong"}, follow_redirects=False)
            assert r.status_code == 401
        blocked = client.post("/login", headers=TUNNEL, data={"password": "wrong"}, follow_redirects=False)
        assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) >= 1
        other = {**TUNNEL, "CF-Connecting-IP": "203.0.113.8"}
        assert client.post("/login", headers=other, data={"password": "wrong"},
                           follow_redirects=False).status_code == 401
        clock.t = 1000.0 + 61
        ok = client.post("/login", headers=TUNNEL, data={"password": "correct horse"}, follow_redirects=False)
        assert ok.status_code == 303


def test_general_http_rate_limit_and_its_refill():
    clock = Clock()
    limiter = RateLimiter(http_capacity=2, http_refill_per_s=1.0)
    app = build(limiter=limiter, clock=clock)
    cookie = {"Cookie": f"amika_session={make_session(SECRET, 3600)}"}
    with TestClient(app, client=("127.0.0.1", 50000), base_url="https://amika.example.com") as client:
        headers = {**TUNNEL, **cookie}
        assert client.get("/api/data", headers=headers).status_code == 200
        assert client.get("/api/data", headers=headers).status_code == 200
        blocked = client.get("/api/data", headers=headers)
        assert blocked.status_code == 429 and "retry-after" in blocked.headers
        clock.t += 1.0
        assert client.get("/api/data", headers=headers).status_code == 200


def test_websocket_connections_are_capped_per_ip():
    limiter = RateLimiter(ws_max_per_ip=1)
    assert limiter.enter_ws("203.0.113.7") is True
    assert limiter.enter_ws("203.0.113.7") is False
    limiter.leave_ws("203.0.113.7")
    assert limiter.enter_ws("203.0.113.7") is True


def test_client_ip_trusts_forwarded_headers_only_from_loopback():
    tunnel_scope = {"client": ("127.0.0.1", 50000)}
    assert client_ip(tunnel_scope, {"cf-connecting-ip": "203.0.113.7"}) == "203.0.113.7"
    assert client_ip(tunnel_scope, {"x-forwarded-for": "203.0.113.9, 10.0.0.1"}) == "203.0.113.9"
    assert client_ip(tunnel_scope, {"cf-connecting-ip": "not-an-ip"}) == "127.0.0.1"
    lan_scope = {"client": ("192.168.1.40", 50000)}
    assert client_ip(lan_scope, {"cf-connecting-ip": "203.0.113.7"}) == "192.168.1.40"


def test_local_guard_outer_still_accepts_the_tunnel_host_and_auth_runs_inside():
    app = build(with_guard=True)
    with TestClient(app, client=("127.0.0.1", 50000), base_url="https://amika.example.com:8028") as client:
        assert client.get("/api/data", headers=TUNNEL).status_code == 401
        ok = client.post("/login", headers=TUNNEL, data={"password": "correct horse"}, follow_redirects=False)
        assert ok.status_code == 303
        assert client.get("/api/data", headers=TUNNEL).status_code == 200
        assert client.post("/api/change", headers={**TUNNEL, "Origin": "https://evil.example"},
                           json={}).status_code == 403
