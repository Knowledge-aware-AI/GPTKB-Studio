"""Keeps model requests away from the server's own network.

Users can enter any endpoint URL, and the server then sends requests to it
(model list, reasoning probe, the run itself). Without a check, a URL such as
http://127.0.0.1:8000 or http://169.254.169.254 would make the server call
services that are only reachable from inside its network. So an endpoint is
refused when its host resolves to a private, loopback, link-local or otherwise
non-public address. The check runs when a URL is entered and again before
every request (redirects included), so a public URL cannot redirect to, or
later resolve to, an internal address.

Setting MINIGPTKB_ALLOW_PRIVATE_ENDPOINTS=1 turns the check off, for a local
installation that uses a model served on the same machine or network.

An institution's own services often have public addresses but are only meant
to be reached from inside its network. MINIGPTKB_BLOCKED_ENDPOINT_NETWORKS
(comma-separated, e.g. "141.76.0.0/16,141.30.0.0/16") refuses endpoints in
such ranges as well. MINIGPTKB_ALLOWED_ENDPOINT_URLS (comma-separated base
URLs, e.g. "https://llm.scads.ai/v1") exempts the API the instance is meant to
use there: exactly that base URL and paths under it, nothing else on that host
(no other paths, no "..", no encoded slashes or dots, no "@" or other port).
"""

from __future__ import annotations

import ipaddress
import os
import socket
import threading
import time
from urllib.parse import urlsplit

import httpx
from openai import DefaultHttpxClient

ALLOW_PRIVATE = os.environ.get("MINIGPTKB_ALLOW_PRIVATE_ENDPOINTS", "").strip().lower() in ("1", "true", "yes")


def _networks(value: str) -> tuple:
    return tuple(ipaddress.ip_network(part.strip(), strict=False) for part in value.split(",") if part.strip())


BLOCKED_NETWORKS = _networks(os.environ.get("MINIGPTKB_BLOCKED_ENDPOINT_NETWORKS", ""))


def _allowed_urls(value: str) -> tuple[tuple[str, str, int, str], ...]:
    """(scheme, host, port, base path) of each allowed base URL."""
    allowed = []
    for part in value.split(","):
        parts = urlsplit(part.strip())
        if parts.scheme in ("http", "https") and parts.hostname:
            port = parts.port or (443 if parts.scheme == "https" else 80)
            allowed.append((parts.scheme, parts.hostname.lower(), port, parts.path.rstrip("/")))
    return tuple(allowed)


ALLOWED_URLS = _allowed_urls(os.environ.get("MINIGPTKB_ALLOWED_ENDPOINT_URLS", ""))
_SUSPICIOUS_PATH = ("..", "%2e", "%2f", "%5c", "\\", "@", "%40")


def _allowed_base(url: str) -> bool:
    """Whether the URL is one of the allowed base URLs, or a path under it."""
    parts = urlsplit(url.strip())
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        return False
    path = parts.path
    if parts.username or parts.password or any(token in path.lower() for token in _SUSPICIOUS_PATH):
        return False
    for scheme, host, allowed_port, base in ALLOWED_URLS:
        if (parts.scheme, (parts.hostname or "").lower(), port) == (scheme, host, allowed_port) and (
            path.rstrip("/") == base or path.startswith(base + "/")
        ):
            return True
    return False

# Resolutions are kept briefly so a run does not look up its endpoint for
# every request.
RESOLVE_TTL_SECONDS = 60.0
_resolved: dict[tuple[str, int], tuple[float, str | None]] = {}
_lock = threading.Lock()


class EndpointNotAllowed(ValueError):
    pass


def _problem(host: str, port: int) -> str | None:
    """Why the host may not be called, or None when all its addresses are public."""
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError):
        return f"The endpoint host {host!r} could not be resolved."
    for info in infos:
        address = ipaddress.ip_address(info[4][0].split("%")[0])
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
            address = address.ipv4_mapped
        if not address.is_global:
            return (f"The endpoint host {host!r} resolves to a non-public address ({address}); "
                    "only publicly reachable endpoints are allowed.")
        if any(address in network for network in BLOCKED_NETWORKS):
            return BLOCKED
    return None


BLOCKED = "blocked"  # the host is in a blocked network: allowed only as an allowed base URL


def check_url(url: str) -> None:
    """Raises EndpointNotAllowed unless the URL is http(s) on a public host."""
    if ALLOW_PRIVATE:
        return
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise EndpointNotAllowed("The endpoint must be an http:// or https:// URL.")
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        raise EndpointNotAllowed("The endpoint URL has an invalid port.") from None
    key = (parts.hostname.lower(), port)
    with _lock:
        cached = _resolved.get(key)
    if cached and time.monotonic() - cached[0] < RESOLVE_TTL_SECONDS:
        problem = cached[1]
    else:
        problem = _problem(*key)
        with _lock:
            _resolved[key] = (time.monotonic(), problem)
    if problem == BLOCKED:
        if _allowed_base(url):
            return
        raise EndpointNotAllowed(f"The endpoint {parts.hostname!r} is in a network this site may not send requests to "
                                 "(or this address on it is not allowed); please use a different endpoint.")
    if problem:
        raise EndpointNotAllowed(problem)


def _check_request(request: httpx.Request) -> None:
    check_url(str(request.url))


def http_client() -> httpx.Client:
    """An HTTP client for the OpenAI SDK that checks every request it sends."""
    return DefaultHttpxClient(event_hooks={"request": [_check_request]})
