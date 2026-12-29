"""Single-user login and rate limiting for the always-on speech gateway, for access through Cloudflare Tunnel
(no Cloudflare Access) or any other reverse proxy.

RemoteAuth is an ASGI middleware placed inside LocalGuard (LocalGuard runs first and keeps the Host/Origin/CSRF/body
rules). It leaves direct local requests alone: loopback client, a localhost-style Host header and no forwarding
headers (the desktop pet and local use keep working without logging in). Everything else -- tunnel traffic arriving
from loopback with forwarding headers and the public Host, direct LAN requests, anything forwarded -- needs a valid
session cookie and is rate limited per client IP.

Configuration (environment or constructor arguments):
  AMIKA_AUTH_PASSWORD_HASH   scrypt hash from `python speech/remote_auth.py hash-password`
  AMIKA_SESSION_SECRET       random string (32+ bytes recommended) used to sign session cookies
  AMIKA_SESSION_DAYS         remembered session lifetime, default 30
  AMIKA_SESSION_HOURS        non-remembered (browser-session) lifetime, default 12

When the hash or the secret is missing, non-local requests fail closed (403); local requests still work.

Routes handled here: GET/POST /login, GET/POST /logout. Everything else requires a session.
Client IP for rate limiting: CF-Connecting-IP only when the socket peer is loopback (cloudflared on the same host),
otherwise the socket peer address. Direct LAN clients cannot spoof it.

The tunnel is a plain pipe: there is no Cloudflare WAF or edge rate limiting; this module is the only gate.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import html
import ipaddress
import logging
import os
import secrets
import sys
import time
from http.cookies import SimpleCookie
from pathlib import Path
from urllib.parse import parse_qs, quote

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from net_bind import canonical_ip, rate_limit_key  # noqa: E402

from pet_window import is_local as request_is_local  # noqa: E402

log = logging.getLogger("openamika.auth")

PASSWORD_ENV = "AMIKA_AUTH_PASSWORD_HASH"
SECRET_ENV = "AMIKA_SESSION_SECRET"
DAYS_ENV = "AMIKA_SESSION_DAYS"
HOURS_ENV = "AMIKA_SESSION_HOURS"
COOKIE_NAME = "amika_session"
SCRYPT_N, SCRYPT_R, SCRYPT_P, SCRYPT_DKLEN = 2 ** 14, 8, 1, 32
MAX_LOGIN_BODY = 4096
LOGIN_PATHS = ("/login", "/logout")
LOCAL_NAMES = frozenset({"localhost", "127.0.0.1", "::1"})
LOOPBACK_TRUSTED_HEADERS = ("cf-connecting-ip", "x-forwarded-for", "x-real-ip")


# ── password hashing ──────────────────────────────────────────────────────────────────────────────────────────────
def hash_password(password: str, *, salt: bytes | None = None, n: int = SCRYPT_N, r: int = SCRYPT_R,
                  p: int = SCRYPT_P, dklen: int = SCRYPT_DKLEN) -> str:
    """`scrypt$<n>$<r>$<p>$<salt b64>$<hash b64>` using the standard library."""
    if not password:
        raise ValueError("The password must not be empty.")
    salt = salt if salt is not None else secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=dklen)
    return "scrypt${}${}${}${}${}".format(
        n, r, p, base64.b64encode(salt).decode("ascii"), base64.b64encode(digest).decode("ascii"))


def verify_password(password: str, encoded: str) -> bool:
    """True when `password` matches a hash made by hash_password; malformed hashes are False."""
    if not password or not encoded:
        return False
    try:
        scheme, n_s, r_s, p_s, salt_b64, hash_b64 = encoded.split("$")
        if scheme != "scrypt":
            return False
        n, r, p = int(n_s), int(r_s), int(p_s)
        salt = base64.b64decode(salt_b64.encode("ascii"), validate=True)
        expected = base64.b64decode(hash_b64.encode("ascii"), validate=True)
        if n < 2 or r < 1 or p < 1 or not expected:
            return False
        got = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got, expected)


# ── cookies ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes | None:
    try:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (ValueError, TypeError):
        return None


def make_session(secret: str, lifetime_s: int, *, now: float | None = None, nonce: str | None = None) -> str:
    now = time.time() if now is None else now
    exp = int(now + lifetime_s)
    nonce = nonce or secrets.token_urlsafe(12)
    payload = f"{exp}.{nonce}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).digest()
    return f"{exp}.{nonce}.{_b64(sig)}"


def check_session(value: str, secret: str, *, now: float | None = None) -> bool:
    if not value or not secret:
        return False
    try:
        exp_s, nonce, sig_s = value.split(".", 2)
        exp = int(exp_s)
    except (ValueError, AttributeError):
        return False
    if not nonce or len(nonce) > 128:
        return False
    now = time.time() if now is None else now
    if exp <= now:
        return False
    payload = f"{exp}.{nonce}".encode("ascii")
    expected = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).digest()
    got = _unb64(sig_s)
    return got is not None and hmac.compare_digest(got, expected)


def _headers(scope):
    found = {}
    for name, value in scope.get("headers") or ():
        found.setdefault(name.decode("latin-1").lower(), value.decode("latin-1"))
    return found


def _cookie_value(headers, name=COOKIE_NAME):
    raw = headers.get("cookie")
    if not raw:
        return None
    jar = SimpleCookie()
    try:
        jar.load(raw)
    except Exception:
        return None
    morsel = jar.get(name)
    return morsel.value if morsel is not None else None


def _is_loopback(host) -> bool:
    canonical = canonical_ip(host)
    return canonical is not None and ipaddress.ip_address(canonical).is_loopback


def _valid_ip(text):
    return canonical_ip(text)


def client_ip(scope, headers) -> str:
    """Canonical client address: CF-Connecting-IP (or the first X-Forwarded-For address) only from a loopback peer,
    else the socket peer address. IPv4-mapped IPv6 is collapsed to IPv4; IPv6 literals are canonicalized."""
    peer = (scope.get("client") or (None, None))[0]
    if _is_loopback(peer):
        for name in LOOPBACK_TRUSTED_HEADERS:
            value = headers.get(name)
            if not value:
                continue
            candidate = value.split(",", 1)[0].strip() if name == "x-forwarded-for" else value.strip()
            ip = _valid_ip(candidate)
            if ip:
                return ip
    return canonical_ip(peer) or str(peer or "unknown")


def _is_public_request(scope, headers) -> bool:
    """False only for a direct local request: loopback peer, local Host, no forwarding headers."""
    return not request_is_local((scope.get("client") or (None, None))[0], headers)


def _safe_next(value: str | None) -> str:
    value = (value or "").strip()
    if not value.startswith("/") or value.startswith("//") or "\\" in value or any(ord(c) < 32 for c in value):
        return "/"
    return value


def _set_cookie_header(value: str, *, max_age: int | None, secure: bool) -> tuple[bytes, bytes]:
    parts = [f"{COOKIE_NAME}={value}", "Path=/", "HttpOnly", "SameSite=Lax"]
    if max_age is not None:
        parts.append(f"Max-Age={max_age}")
    if secure:
        parts.append("Secure")
    return (b"set-cookie", "; ".join(parts).encode("latin-1"))


# ── rate limiting ─────────────────────────────────────────────────────────────────────────────────────────────────
class _TokenBucket:
    __slots__ = ("tokens", "updated")

    def __init__(self, capacity: int, now: float):
        self.tokens = float(capacity)
        self.updated = now


class RateLimiter:
    """Bounded in-memory buckets. Token bucket for HTTP; fixed window for login POSTs; concurrent socket cap.
    Keys are canonical IPs; non-loopback IPv6 clients share their /64 prefix bucket (rate_limit_key in net_bind.py)."""

    def __init__(self, *, http_capacity=120, http_refill_per_s=4.0, login_limit=5, login_window_s=60.0,
                 ws_max_per_ip=4, max_buckets=4096):
        self.http_capacity = int(http_capacity)
        self.http_refill_per_s = float(http_refill_per_s)
        self.login_limit = int(login_limit)
        self.login_window_s = float(login_window_s)
        self.ws_max_per_ip = int(ws_max_per_ip)
        self.max_buckets = int(max_buckets)
        self._http: dict[str, _TokenBucket] = {}
        self._login: dict[str, tuple[float, int]] = {}
        self._ws: dict[str, int] = {}

    def _trim(self, mapping):
        while len(mapping) > self.max_buckets:
            # dict preserves insertion order: drop the oldest key
            mapping.pop(next(iter(mapping)))

    def allow_http(self, ip: str, now: float | None = None) -> tuple[bool, float]:
        """(allowed, retry_after_s) for one request under the general bucket."""
        now = time.monotonic() if now is None else now
        key = rate_limit_key(ip)
        bucket = self._http.get(key)
        if bucket is None:
            bucket = self._http[key] = _TokenBucket(self.http_capacity, now)
            self._trim(self._http)
        else:
            elapsed = max(0.0, now - bucket.updated)
            bucket.tokens = min(float(self.http_capacity), bucket.tokens + elapsed * self.http_refill_per_s)
            bucket.updated = now
        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return True, 0.0
        wait = (1.0 - bucket.tokens) / self.http_refill_per_s if self.http_refill_per_s > 0 else 60.0
        return False, max(0.1, wait)

    def allow_login(self, ip: str, now: float | None = None) -> tuple[bool, float]:
        now = time.monotonic() if now is None else now
        key = rate_limit_key(ip)
        window_start, count = self._login.get(key, (now, 0))
        if now - window_start >= self.login_window_s:
            window_start, count = now, 0
        if count >= self.login_limit:
            return False, max(0.1, self.login_window_s - (now - window_start))
        self._login[key] = (window_start, count + 1)
        self._trim(self._login)
        return True, 0.0

    def login_succeeded(self, ip: str) -> None:
        self._login.pop(rate_limit_key(ip), None)

    def enter_ws(self, ip: str) -> bool:
        key = rate_limit_key(ip)
        current = self._ws.get(key, 0)
        if current >= self.ws_max_per_ip:
            return False
        self._ws[key] = current + 1
        return True

    def leave_ws(self, ip: str) -> None:
        key = rate_limit_key(ip)
        current = self._ws.get(key, 0) - 1
        if current > 0:
            self._ws[key] = current
        else:
            self._ws.pop(key, None)

    def active_ws(self, ip: str) -> int:
        return self._ws.get(rate_limit_key(ip), 0)


# ── responses ────────────────────────────────────────────────────────────────────────────────────────────────────
async def _send_http(send, status, body: bytes, content_type: str, headers=()):
    out = [(b"content-type", content_type.encode("latin-1")),
           (b"content-length", str(len(body)).encode("latin-1")),
           (b"cache-control", b"no-store")]
    out.extend(headers)
    await send({"type": "http.response.start", "status": status, "headers": out})
    await send({"type": "http.response.body", "body": body})


async def _json(send, status, detail, headers=()):
    body = (f'{{"detail": {_json_string(detail)}}}').encode("utf-8")
    await _send_http(send, status, body, "application/json; charset=utf-8", headers)


def _json_string(text: str) -> str:
    import json
    return json.dumps(str(text))


LOGIN_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>OpenAmika — sign in</title>
<style>
:root {{ color-scheme: dark; }}
body {{ margin: 0; min-height: 100vh; display: grid; place-items: center; background: #15131a; color: #f3eef7;
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }}
form {{ width: min(360px, calc(100vw - 32px)); background: #211d29; border: 1px solid #352f42; border-radius: 14px;
  padding: 24px; box-shadow: 0 18px 50px rgba(0,0,0,.35); }}
h1 {{ margin: 0 0 6px; font-size: 20px; letter-spacing: .01em; }}
p {{ margin: 0 0 16px; color: #b8afc6; font-size: 13px; }}
label {{ display: block; font-size: 13px; color: #cfc5dc; margin: 0 0 6px; }}
input[type=password] {{ width: 100%; box-sizing: border-box; padding: 10px 12px; border-radius: 9px;
  border: 1px solid #453d56; background: #17141e; color: inherit; font: inherit; margin-bottom: 12px; }}
input[type=password]:focus {{ outline: 2px solid #a77cff; outline-offset: 1px; }}
.row {{ display: flex; align-items: center; gap: 8px; margin-bottom: 16px; font-size: 13px; color: #b8afc6; }}
button {{ width: 100%; padding: 10px 14px; border: 0; border-radius: 9px; background: #8e6bff; color: #fff;
  font: inherit; font-weight: 600; cursor: pointer; }}
button:hover {{ background: #9d7eff; }}
.error {{ background: #3b1f27; border: 1px solid #6d3342; color: #ffd5dd; padding: 8px 10px; border-radius: 8px;
  font-size: 13px; margin-bottom: 14px; }}
</style></head><body>
<form method="post" action="/login">
<h1>OpenAmika</h1>
<p>This gateway is private. Sign in to continue.</p>
{error}
<input type="hidden" name="next" value="{next}">
<label for="password">Password</label>
<input id="password" name="password" type="password" autocomplete="current-password" autofocus required>
<label class="row"><input type="checkbox" name="remember" value="1" checked> Remember this device</label>
<button type="submit">Sign in</button>
</form></body></html>
"""


def _login_page(next_path: str, error: str = "") -> bytes:
    block = f'<div class="error">{html.escape(error)}</div>' if error else ""
    return LOGIN_PAGE.format(error=block, next=html.escape(next_path, quote=True)).encode("utf-8")


# ── middleware ───────────────────────────────────────────────────────────────────────────────────────────────────
class RemoteAuth:
    """ASGI middleware: single-user login + rate limiting outside local requests."""

    def __init__(self, app, *, password_hash: str | None = None, session_secret: str | None = None,
                 session_days: int | None = None, session_hours: int | None = None,
                 limiter: RateLimiter | None = None, now=None, mono=None):
        self.app = app
        self.password_hash = (os.getenv(PASSWORD_ENV, "") if password_hash is None else password_hash) or ""
        self.session_secret = (os.getenv(SECRET_ENV, "") if session_secret is None else session_secret) or ""
        try:
            days = int(os.getenv(DAYS_ENV, "30") if session_days is None else session_days)
        except ValueError:
            days = 30
        try:
            hours = int(os.getenv(HOURS_ENV, "12") if session_hours is None else session_hours)
        except ValueError:
            hours = 12
        self.remember_s = max(60, days * 86400)
        self.browser_session_s = max(60, hours * 3600)
        self.limiter = limiter or RateLimiter()
        self._now = now or time.time
        self._mono = mono or time.monotonic
        if self.password_hash and not self.session_secret:
            log.warning("%s is set but %s is empty: non-local requests are refused.", PASSWORD_ENV, SECRET_ENV)
        if self.session_secret and len(self.session_secret) < 16:
            log.warning("%s is short; use at least 32 random bytes.", SECRET_ENV)

    @property
    def configured(self) -> bool:
        return bool(self.password_hash and self.session_secret)

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = _headers(scope)
        if not _is_public_request(scope, headers):
            await self.app(scope, receive, send)
            return
        ip = client_ip(scope, headers)
        path = scope.get("path") or "/"
        method = (scope.get("method") or "GET").upper()
        if scope["type"] == "websocket":
            if not self.configured:
                await send({"type": "websocket.close", "code": 1008})
                return
            allowed, _ = self.limiter.allow_http(ip, self._mono())
            if not allowed:
                await send({"type": "websocket.close", "code": 1008})
                return
            value = _cookie_value(headers)
            if not check_session(value or "", self.session_secret, now=self._now()):
                await send({"type": "websocket.close", "code": 1008})
                return
            if not self.limiter.enter_ws(ip):
                await send({"type": "websocket.close", "code": 1008})
                return
            try:
                await self.app(scope, receive, send)
            finally:
                self.limiter.leave_ws(ip)
            return

        # HTTP
        secure = scope.get("scheme") == "https" or (
            _is_loopback((scope.get("client") or (None, None))[0])
            and headers.get("x-forwarded-proto", "").split(",", 1)[0].strip().lower() == "https")
        if path in LOGIN_PATHS:
            await self._handle_login_routes(scope, receive, send, headers, ip, path, method, secure)
            return
        if not self.configured:
            await _json(send, 403, "Remote access is not configured on this gateway.")
            return
        allowed, wait = self.limiter.allow_http(ip, self._mono())
        if not allowed:
            await _json(send, 429, "Too many requests.", [(b"retry-after", str(max(1, int(wait + 0.999))).encode())])
            return
        value = _cookie_value(headers)
        if check_session(value or "", self.session_secret, now=self._now()):
            await self.app(scope, receive, send)
            return
        next_path = _safe_next(path + (("?" + scope["query_string"].decode("latin-1")) if scope.get("query_string") else ""))
        if method in ("GET", "HEAD") and not path.startswith("/api/"):
            target = "/login" + ("?next=" + quote(next_path, safe="/") if next_path != "/" else "")
            await _send_http(send, 303, b"", "text/plain; charset=utf-8", [(b"location", target.encode("latin-1"))])
            return
        await _json(send, 401, "Login required.")

    async def _handle_login_routes(self, scope, receive, send, headers, ip, path, method, secure):
        if path == "/logout":
            cookie = _set_cookie_header("", max_age=0, secure=secure)
            target = "/login"
            if method in ("GET", "HEAD"):
                await _send_http(send, 303, b"", "text/plain; charset=utf-8",
                                 [cookie, (b"location", target.encode("latin-1"))])
            else:
                await _json(send, 200, "Signed out.", [cookie])
            return
        # /login
        next_path = _safe_next((parse_qs(scope.get("query_string", b"").decode("latin-1")).get("next") or ["/"])[0])
        if not self.configured:
            if method in ("GET", "HEAD"):
                page = _login_page(next_path, "Remote access is not configured on this gateway.")
                await _send_http(send, 503, page, "text/html; charset=utf-8")
            else:
                await _json(send, 503, "Remote access is not configured on this gateway.")
            return
        if method in ("GET", "HEAD"):
            value = _cookie_value(headers)
            if check_session(value or "", self.session_secret, now=self._now()):
                await _send_http(send, 303, b"", "text/plain; charset=utf-8", [(b"location", next_path.encode("latin-1"))])
                return
            await _send_http(send, 200, _login_page(next_path), "text/html; charset=utf-8")
            return
        if method != "POST":
            await _json(send, 405, "Method not allowed.", [(b"allow", b"GET, POST")])
            return
        content_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/x-www-form-urlencoded":
            await _json(send, 415, "A form post is required.")
            return
        body = bytearray()

        async def limited():
            nonlocal body
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return message
                chunk = message.get("body") or b""
                body.extend(chunk)
                if len(body) > MAX_LOGIN_BODY:
                    return None
                if not message.get("more_body", False):
                    return message

        message = await limited()
        if message is None:
            await _json(send, 413, "Login request is too large.")
            return
        allowed, wait = self.limiter.allow_login(ip, self._mono())
        if not allowed:
            await _json(send, 429, "Too many sign-in attempts. Try again later.",
                        [(b"retry-after", str(max(1, int(wait + 0.999))).encode())])
            return
        try:
            form = parse_qs(body.decode("utf-8"), keep_blank_values=True, max_num_fields=16)
        except (UnicodeDecodeError, ValueError):
            form = {}
        next_path = _safe_next((form.get("next") or [next_path])[0])
        password = (form.get("password") or [""])[0][:512]
        remember = (form.get("remember") or [""])[0] not in ("", "0", "false", "off")
        if not verify_password(password, self.password_hash):
            page = _login_page(next_path, "That password is not right.")
            await _send_http(send, 401, page, "text/html; charset=utf-8")
            return
        self.limiter.login_succeeded(ip)
        lifetime = self.remember_s if remember else self.browser_session_s
        value = make_session(self.session_secret, lifetime, now=self._now())
        cookie = _set_cookie_header(value, max_age=lifetime if remember else None, secure=secure)
        log.info("remote sign-in from %s", ip)
        await _send_http(send, 303, b"", "text/plain; charset=utf-8",
                         [cookie, (b"location", next_path.encode("latin-1"))])



def main(argv=None):
    """`python speech/remote_auth.py hash-password` prints a scrypt hash for AMIKA_AUTH_PASSWORD_HASH."""
    import argparse
    import getpass
    import secrets as _secrets

    parser = argparse.ArgumentParser(description="OpenAmika remote auth helpers")
    parser.add_argument("command", choices=("hash-password", "session-secret"))
    args = parser.parse_args(argv)
    if args.command == "session-secret":
        print(_secrets.token_urlsafe(32))
        return 0
    first = getpass.getpass("New gateway password: ")
    if not first:
        print("The password must not be empty.")
        return 1
    second = getpass.getpass("Repeat the password: ")
    if first != second:
        print("The passwords did not match.")
        return 1
    print(f"{PASSWORD_ENV}={hash_password(first)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
