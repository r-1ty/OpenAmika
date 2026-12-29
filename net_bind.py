"""IPv4/IPv6 bind helpers shared by OpenAmika's LAN services (standard library only).

A service's --host is one address or a comma-separated list. `::` alone is a dual-stack wildcard listener
(IPV6_V6ONLY=0, so IPv4 clients arrive as IPv4-mapped IPv6 addresses); `0.0.0.0,::` binds separate IPv4 and IPv6
listeners on the same port (IPV6_V6ONLY=1 on the IPv6 socket). A specific address binds only what it names.
"""
from __future__ import annotations

import ipaddress
import socket


def strip_host(host) -> str:
    """A bind/URL host without surrounding brackets or whitespace."""
    text = str(host if host is not None else "").strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    return text


def parse_bind_hosts(value) -> tuple[str, ...]:
    """The addresses in a --host/--bind value: URL-safe brackets stripped, whitespace trimmed, duplicates removed."""
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        parts = value
    else:
        parts = str(value).split(",")
    out, seen = [], set()
    for part in parts:
        host = strip_host(part)
        if not host:
            continue
        key = host.lower()
        if key not in seen:
            out.append(host)
            seen.add(key)
    return tuple(out)


def canonical_ip(text):
    """A canonical IP address string (IPv4-mapped IPv6 collapsed to IPv4), or None.

    Accepts bracketed IPv6 with an optional trailing port ("[2001:db8::1]:443") and IPv4:port, and drops a zone id.
    """
    raw = str(text if text is not None else "").strip()
    if not raw:
        return None
    if raw.startswith("["):
        end = raw.find("]")
        if end < 0:
            return None
        inside, rest = raw[1:end], raw[end + 1:]
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return None
        raw = inside
    elif raw.count(":") == 1 and "." in raw:
        host, _, port = raw.rpartition(":")
        if port.isdigit():
            raw = host
    raw = raw.split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        return None
    mapped = getattr(ip, "ipv4_mapped", None)
    return str(mapped or ip)


def rate_limit_key(address) -> str:
    """Rate-limit bucket key: IPv4 and loopback exact; other IPv6 addresses share their /64 prefix.

    Rotating addresses inside one IPv6 LAN (or a customer's delegated prefix) should not reset login/HTTP limits."""
    canonical = canonical_ip(address)
    if canonical is None:
        return str(address or "unknown")
    ip = ipaddress.ip_address(canonical)
    if ip.version == 4 or ip.is_loopback:
        return canonical
    return str(ipaddress.ip_network(f"{canonical}/64", strict=False))


def is_loopback_host(host) -> bool:
    """True for localhost, any loopback IPv4/IPv6 literal (including IPv4-mapped), brackets and zone ids allowed."""
    text = strip_host(host).lower()
    if not text:
        return False
    if text == "localhost":
        return True
    ip = canonical_ip(text)
    if ip is None:
        return False
    return ipaddress.ip_address(ip).is_loopback


def is_wildcard_host(host) -> bool:
    """True for the unspecified addresses (0.0.0.0, :: and expanded ::), i.e. listen on every interface."""
    ip = canonical_ip(strip_host(host))
    if ip is None:
        return False
    return ipaddress.ip_address(ip).is_unspecified


def _is_ipv6_literal(host) -> bool:
    text = strip_host(host)
    if ":" not in text:
        return False
    try:
        return ipaddress.ip_address(text.split("%", 1)[0]).version == 6
    except ValueError:
        return False


def format_host_port(host, port) -> str:
    """`host:port` for logs and URLs, with IPv6 literals in brackets."""
    text = strip_host(host)
    if ":" in text and not (text.startswith("[") and text.endswith("]")):
        text = f"[{text}]"
    return f"{text}:{port}"


def format_url(scheme: str, host, port, path: str = "") -> str:
    return f"{scheme}://{format_host_port(host, port)}{path}"


def _resolve(host: str, port: int):
    """Unique (family, sockaddr) pairs for bind() (AI_PASSIVE). IP literals never touch DNS."""
    infos = socket.getaddrinfo(host or None, port, family=socket.AF_UNSPEC, type=socket.SOCK_STREAM,
                               flags=socket.AI_PASSIVE)
    out, seen = [], set()
    for family, socktype, proto, _canon, sockaddr in infos:
        if family not in (socket.AF_INET, socket.AF_INET6):
            continue
        key = (family, sockaddr)
        if key not in seen:
            seen.add(key)
            out.append((family, sockaddr))
    return out


def bind_tcp_sockets(hosts, port: int, *, backlog: int = 128, reuse_addr: bool = True) -> list[socket.socket]:
    """Create listening TCP sockets for every address in `hosts` (str or iterable), all on the same port.

    A wildcard IPv6 literal `::` is dual-stack (IPV6_V6ONLY=0) when no IPv4 address is also requested; when both
    families are requested explicitly (or a hostname resolves to both), the IPv6 sockets are IPv6-only so both can
    share the port. Specific IPv6 addresses always use IPV6_V6ONLY=1. Port 0 chooses one port and uses it for all.
    """
    wanted = parse_bind_hosts(hosts)
    if not wanted:
        raise ValueError("no bind address given")
    port = int(port)
    # Resolve all hosts first so we know whether explicit IPv4/IPv6 listeners will coexist.
    resolved = []
    for host in wanted:
        for family, sockaddr in _resolve(host, port):
            resolved.append((host, family, sockaddr))
    if not resolved:
        raise OSError(f"no usable address for bind hosts {wanted!r}")

    has_v4 = any(family == socket.AF_INET for _host, family, _addr in resolved)
    chosen_port = port
    sockets: list[socket.socket] = []
    try:
        for host, family, sockaddr in resolved:
            if port == 0 and chosen_port:
                if family == socket.AF_INET:
                    sockaddr = (sockaddr[0], chosen_port)
                else:
                    sockaddr = (sockaddr[0], chosen_port) + tuple(sockaddr[2:])
            sock = socket.socket(family, socket.SOCK_STREAM, socket.IPPROTO_TCP)
            try:
                if reuse_addr:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if family == socket.AF_INET6:
                    v6only = 1
                    if is_wildcard_host(host) and not has_v4 and not is_ipv4_mapped_host(host):
                        v6only = 0
                    try:
                        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, v6only)
                    except (AttributeError, OSError):
                        if v6only == 0:
                            # Platform without dual-stack sockets: let the bind fail or stay IPv6-only explicitly.
                            try:
                                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                            except OSError:
                                pass
                sock.bind(sockaddr)
                sock.listen(backlog)
            except OSError as error:
                sock.close()
                raise OSError(error.errno, f"cannot listen on {format_host_port(host, port)}: {error.strerror or error}") from error
            sockets.append(sock)
            if port == 0 and not chosen_port:
                chosen_port = sock.getsockname()[1]
        return sockets
    except Exception:
        for sock in sockets:
            try:
                sock.close()
            except OSError:
                pass
        raise


def is_ipv4_mapped_host(host) -> bool:
    """True for a literal like ::ffff:127.0.0.1 (not a wildcard; binds only that mapped address)."""
    text = strip_host(host)
    if ":" not in text:
        return False
    try:
        return ipaddress.ip_address(text.split("%", 1)[0]).ipv4_mapped is not None
    except ValueError:
        return False
