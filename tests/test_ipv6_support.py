"""IPv6 dual-stack support: address normalization, bind sockets, rate-limit buckets, IPv6 Host/Origin checks and the
gateway's IPv6 service URLs."""
import ast
import ipaddress
import socket
import sys
import urllib.parse
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "speech"))
import local_guard  # noqa: E402
import net_bind  # noqa: E402
import pet_window  # noqa: E402
import remote_auth  # noqa: E402


def _ipv6_loopback_available():
    try:
        sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        try:
            sock.bind(("::1", 0))
            return True
        finally:
            sock.close()
    except OSError:
        return False


IPV6 = pytest.mark.skipif(not _ipv6_loopback_available(), reason="IPv6 loopback is unavailable")


def test_bind_host_parsing_and_address_helpers():
    assert net_bind.parse_bind_hosts("[::1], 127.0.0.1, ::1, localhost") == ("::1", "127.0.0.1", "localhost")
    assert net_bind.strip_host("[fd00::2]") == "fd00::2"
    assert net_bind.canonical_ip("[2001:DB8:0::1]:443") == "2001:db8::1"
    assert net_bind.canonical_ip("2001:db8::1%eth0") == "2001:db8::1"
    assert net_bind.canonical_ip("::ffff:203.0.113.9") == "203.0.113.9"
    assert net_bind.canonical_ip("203.0.113.9:443") == "203.0.113.9"
    assert net_bind.canonical_ip("not-an-ip") is None
    assert net_bind.is_loopback_host("0:0:0:0:0:0:0:1")
    assert net_bind.is_loopback_host("::ffff:127.0.0.1")
    assert not net_bind.is_loopback_host("2001:db8::1")
    assert net_bind.is_wildcard_host("::") and net_bind.is_wildcard_host("0.0.0.0")
    assert not net_bind.is_wildcard_host("::1")
    assert net_bind.format_host_port("fd00::2", 8033) == "[fd00::2]:8033"
    assert net_bind.format_url("http", "::1", 8028, "/health") == "http://[::1]:8028/health"
    assert net_bind.rate_limit_key("2001:db8:1:2::1") == net_bind.rate_limit_key("2001:db8:1:2::ffff")
    assert net_bind.rate_limit_key("203.0.113.7") == "203.0.113.7"
    assert net_bind.rate_limit_key("::1") == "::1"


@IPV6
def test_dual_stack_wildcard_accepts_ipv4_and_ipv6():
    sockets = net_bind.bind_tcp_sockets("::", 0)
    try:
        assert len(sockets) == 1 and sockets[0].family == socket.AF_INET6
        port = sockets[0].getsockname()[1]
        for address in ("127.0.0.1", "::1"):
            with socket.create_connection((address, port), timeout=3):
                pass
    finally:
        for sock in sockets:
            sock.close()


@IPV6
def test_explicit_ipv4_and_ipv6_addresses_share_one_port():
    sockets = net_bind.bind_tcp_sockets("127.0.0.1, ::1", 0)
    try:
        assert {sock.family for sock in sockets} == {socket.AF_INET, socket.AF_INET6}
        assert len({sock.getsockname()[1] for sock in sockets}) == 1
        port = sockets[0].getsockname()[1]
        for address in ("127.0.0.1", "::1"):
            with socket.create_connection((address, port), timeout=3):
                pass
    finally:
        for sock in sockets:
            sock.close()


@IPV6
def test_separate_wildcards_for_both_families_share_one_port():
    sockets = net_bind.bind_tcp_sockets("0.0.0.0, ::", 0)
    try:
        assert {sock.family for sock in sockets} == {socket.AF_INET, socket.AF_INET6}
        assert len({sock.getsockname()[1] for sock in sockets}) == 1
    finally:
        for sock in sockets:
            sock.close()


def test_gateway_service_urls_handle_bracketed_ipv6():
    source = (ROOT / "speech" / "api.py").read_text(encoding="utf-8")
    nodes = [node for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name in ("_local_service_url", "_vlm_feed_ws_url")]
    assert len(nodes) == 2
    space = {"ipaddress": ipaddress, "urlsplit": urllib.parse.urlsplit}
    exec(compile(ast.Module(nodes, type_ignores=[]), "<gateway-ipv6>", "exec"), space)
    local = space["_local_service_url"]
    feed = space["_vlm_feed_ws_url"]
    assert local("http://localhost:8033")
    assert local("http://127.0.0.1:8033")
    assert local("http://[::1]:8033")
    assert local("http://[0:0:0:0:0:0:0:1]:8033")
    assert local("http://[::ffff:127.0.0.1]:8033")
    assert not local("http://[fd00::20]:8033")
    assert feed("http://[fd00::20]:8033") == "ws://[fd00::20]:8033/ws/feed"
    assert feed("https://[2001:db8::20]:8033") == "wss://[2001:db8::20]:8033/ws/feed"
    assert feed("http://[::1]:8033") == ""


def test_forwarded_headers_and_peer_addresses_are_canonicalized():
    tunnel_scope = {"client": ("::1", 50000)}
    assert remote_auth.client_ip(tunnel_scope, {"cf-connecting-ip": "2001:DB8:0::1"}) == "2001:db8::1"
    assert remote_auth.client_ip(tunnel_scope, {"x-forwarded-for": "[2001:DB8:0::1]:443, 10.0.0.1"}) == "2001:db8::1"
    assert remote_auth.client_ip(tunnel_scope, {"x-forwarded-for": "::ffff:203.0.113.9"}) == "203.0.113.9"
    assert remote_auth.client_ip(tunnel_scope, {"cf-connecting-ip": "not-an-ip"}) == "::1"
    lan_v6 = {"client": ("2001:db8::2", 1)}
    assert remote_auth.client_ip(lan_v6, {"cf-connecting-ip": "203.0.113.7"}) == "2001:db8::2"
    lan_mapped = {"client": ("::ffff:192.168.1.40", 1)}
    assert remote_auth.client_ip(lan_mapped, {"cf-connecting-ip": "203.0.113.7"}) == "192.168.1.40"


def test_rate_limits_group_ipv6_addresses_by_64_prefix():
    limiter = remote_auth.RateLimiter(http_capacity=1, http_refill_per_s=0.0, login_limit=1, login_window_s=60.0,
                                       ws_max_per_ip=1)
    assert limiter.allow_http("2001:db8:1:2::1", now=0)[0]
    assert not limiter.allow_http("2001:db8:1:2::ffff", now=1)[0]
    assert limiter.allow_http("2001:db8:1:3::1", now=2)[0]
    assert limiter.allow_http("203.0.113.7", now=3)[0]
    assert not limiter.allow_http("203.0.113.7", now=4)[0]
    assert limiter.allow_http("203.0.113.8", now=5)[0]
    assert limiter.allow_login("2001:db8:1:2::1", now=10)[0]
    assert not limiter.allow_login("2001:db8:1:2::2", now=11)[0]
    assert limiter.allow_login("::1", now=12)[0]
    assert limiter.enter_ws("2001:db8:1:2::1")
    assert not limiter.enter_ws("2001:db8:1:2::99")
    assert limiter.active_ws("2001:db8:1:2::42") == 1
    limiter.leave_ws("2001:db8:1:2::99")
    assert limiter.active_ws("2001:db8:1:2::42") == 0
    assert limiter.enter_ws("2001:db8:1:2::1")
    assert not limiter.enter_ws("2001:db8:1:2::2")


def test_ipv6_loopback_and_forwarded_headers_in_local_checks():
    assert pet_window.is_local("::1", {"host": "[::1]:8028"})
    assert pet_window.is_local("::ffff:127.0.0.1", {"host": "localhost:8028"})
    assert pet_window.is_local("0:0:0:0:0:0:0:1", {"host": "[0:0:0:0:0:0:0:1]:8028"})
    assert not pet_window.is_local("::1", {"host": "[::1]:8028", "x-forwarded-for": "203.0.113.7"})
    assert not pet_window.is_local("2001:db8::1", {"host": "[::1]:8028"})


def test_local_guard_accepts_ipv6_spellings_and_allowed_addresses():
    assert local_guard.host_allowed("0:0:0:0:0:0:0:1")
    assert local_guard.host_allowed("fd00::2", ("fd00::2",), secure=False, proxied=False)
    assert local_guard.host_allowed(local_guard.host_name("[FD00:0::2]:8028"), ("fd00::2",), secure=False, proxied=False)
    assert local_guard.origin_key("http://[0:0:0:0:0:0:0:1]:8028") == local_guard.origin_key("http://[::1]:8028")
    assert local_guard.host_allowed("fd00::20", ("fd00::2",), proxied=True) is False
