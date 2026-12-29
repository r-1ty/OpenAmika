"""Shared service-token layer for OpenAmika's internal LAN services (standard library only).

Internal GPU services (STT, embedder, TTS) share one secret, ``AMIKA_SERVICE_TOKEN``, sent as the
``X-Amika-Service-Token`` header. With a token configured, a protected request must match it (constant-time). Without a
token, only loopback clients are served, so a LAN bind fails closed. Health routes stay public for probes.

Servers register one of the small adapters and never inspect the token themselves:

    import service_token

    app.add_middleware(service_token.ServiceTokenMiddleware, public={"/health"})          # FastAPI / Starlette (ASGI)
    web.Application(middlewares=[service_token.aiohttp_middleware(public={"/ping"})])      # aiohttp
    if service_token.refuse_http(self):                                                    # http.server handler
        return

Clients put ``service_token.request_headers()`` on their requests. All adapters call the same ``request_refusal()``.

VLM is not part of this layer: it is a generic OpenAI-compatible endpoint with its own Bearer key.
"""
from __future__ import annotations

import hmac
import ipaddress
import json
import os
from typing import Any, Iterable, Mapping, Optional

TOKEN_ENV = "AMIKA_SERVICE_TOKEN"
TOKEN_HEADER = "X-Amika-Service-Token"
REFUSED_TOKEN = "A valid service token is required."
REFUSED_LAN = "Set AMIKA_SERVICE_TOKEN to accept LAN requests."


def env_token(environ: Optional[Mapping[str, str]] = None) -> str:
    """The shared token from AMIKA_SERVICE_TOKEN (whitespace trimmed; '' when unset)."""
    source = os.environ if environ is None else environ
    return str(source.get(TOKEN_ENV, "") or "").strip()


def request_headers(token: Optional[str] = None) -> dict[str, str]:
    """Headers for calls to an OpenAmika LAN service: {} when no token is configured, else the token header.
    token=None reads AMIKA_SERVICE_TOKEN."""
    value = env_token() if token is None else str(token or "").strip()
    return {TOKEN_HEADER: value} if value else {}


def _header_items(headers: Any) -> Iterable[tuple[Any, Any]]:
    """(name, value) pairs from a request-headers mapping, framework Headers object or ASGI header list."""
    if not headers:
        return ()
    items = getattr(headers, "items", None)
    if callable(items):
        try:
            return items()
        except TypeError:
            pass
    out = []
    for pair in headers:
        if isinstance(pair, (tuple, list)) and len(pair) == 2:
            out.append((pair[0], pair[1]))
    return out


def _text(value: Any) -> str:
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("latin-1")
    return str(value if value is not None else "")


def header_token(headers: Any) -> str:
    """The service token a request carried, looked up case-insensitively ('' when absent)."""
    wanted = TOKEN_HEADER.lower()
    for name, value in _header_items(headers):
        if _text(name).lower() == wanted:
            return _text(value).strip()
    return ""


def token_matches(configured: str, presented: str) -> bool:
    """Constant-time comparison of a presented token with the configured one; True when no token is configured."""
    configured = str(configured or "").strip()
    if not configured:
        return True
    return hmac.compare_digest(str(presented or "").encode("utf-8"), configured.encode("utf-8"))


def is_loopback_peer(address: Any) -> bool:
    """True for loopback socket peers: 127.0.0.1, ::1, IPv4-mapped loopback, zone ids and 'localhost'."""
    text = str(address if address is not None else "").strip()
    if not text:
        return False
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    if text.lower() == "localhost":
        return True
    raw = text.split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    return bool((mapped or ip).is_loopback)


def request_refusal(configured_token: str, headers: Any, peer_address: Any, *, public: bool = False) -> Optional[str]:
    """None if the request is allowed; otherwise the 403 message.

    public=True marks a health/smoke route that stays open without a token. When a token is configured it must match
    the header; when none is configured only loopback peers are allowed.
    """
    if public:
        return None
    configured = str(configured_token or "").strip()
    if configured:
        return None if token_matches(configured, header_token(headers)) else REFUSED_TOKEN
    return None if is_loopback_peer(peer_address) else REFUSED_LAN


class ServiceTokenMiddleware:
    """Pure-ASGI middleware for FastAPI/Starlette: protects HTTP routes and WebSocket handshakes.

    Register it once on the app:

        app.add_middleware(service_token.ServiceTokenMiddleware, public={"/health"})

    ``token=None`` reads AMIKA_SERVICE_TOKEN at startup; an explicit token (including '') overrides it. ``public`` lists
    GET/HEAD paths that answer without a token (health probes). Refused WebSocket handshakes close with code 1008
    before being accepted.
    """

    def __init__(self, app, token: Optional[str] = None, public: Iterable[str] = ()):
        self.app = app
        self.token = env_token() if token is None else str(token or "").strip()
        self.public = frozenset(public or ())

    @staticmethod
    async def _send_http_refusal(send, reason: str) -> None:
        body = (reason + "\n").encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": 403,
            "headers": [(b"content-type", b"text/plain; charset=utf-8"),
                        (b"content-length", str(len(body)).encode("ascii"))],
        })
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") in ("http", "websocket"):
            method = (scope.get("method") or "").upper()
            path = scope.get("path") or ""
            is_public = scope["type"] == "http" and method in ("GET", "HEAD") and path in self.public
            peer = (scope.get("client") or (None,))[0]
            reason = request_refusal(self.token, scope.get("headers") or (), peer, public=is_public)
            if reason:
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await self._send_http_refusal(send, reason)
                return
        await self.app(scope, receive, send)


def aiohttp_middleware(token: Optional[str] = None, public: Iterable[str] = ()):
    """Return an aiohttp middleware enforcing the service token (public: GET/HEAD health paths)."""
    from aiohttp import web

    configured = env_token() if token is None else str(token or "").strip()
    public_paths = frozenset(public or ())

    @web.middleware
    async def middleware(request: web.Request, handler):
        is_public = request.method in ("GET", "HEAD") and request.path in public_paths
        reason = request_refusal(configured, request.headers, request.remote, public=is_public)
        if reason:
            return web.Response(status=403, text=reason + "\n")
        return await handler(request)

    return middleware


def refuse_http(handler: Any, token: Optional[str] = None, *, public: bool = False) -> bool:
    """For http.server BaseHTTPRequestHandler methods: send the 403 JSON response and return True if refused.

    Use as the first line of a protected handler:

        if service_token.refuse_http(self, token):
            return
    """
    configured = env_token() if token is None else str(token or "").strip()
    peer = (getattr(handler, "client_address", None) or (None,))[0]
    reason = request_refusal(configured, getattr(handler, "headers", None), peer, public=public)
    if not reason:
        return False
    try:        # read a small body first: closing on unread data resets the connection before the answer
        length = int(handler.headers.get("Content-Length") or 0)
        if 0 < length <= 1 << 20:
            handler.rfile.read(length)
    except (ValueError, OSError):
        pass
    body = json.dumps({"ok": False, "error": reason}, ensure_ascii=False).encode("utf-8")
    handler.send_response(403)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)
    return True
