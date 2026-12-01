"""Keeps model requests away from the server's own network, and to the model API.

Users can enter any endpoint URL, and the server then sends requests to it
(model list, reasoning probe, the run itself). Every one of those requests goes
through the HTTP client made by http_client(), which enforces four things:

1. The endpoint URL is a plain http(s) base URL: no user info, query, fragment,
   percent-encoding, ";", "\\", ".." or "@". Otherwise a URL such as
   https://host/key/generate? would turn the path the client appends
   (/models, /chat/completions) into a query string, and the request would
   reach any path on the host.
2. Every request, redirects included, goes to a model API path: one ending in
   /models, /chat/completions or /embeddings, without a query string.
3. The host has only public addresses. A URL such as http://127.0.0.1:8000 or
   http://169.254.169.254 would otherwise make the server call services that
   are only reachable from inside its network. The addresses are checked again
   when the connection is opened, and the connection goes to the checked
   address, so a host name cannot pass the check with a public address and then
   resolve to an internal one (DNS rebinding).
   MINIGPTKB_ALLOW_PRIVATE_ENDPOINTS=1 turns this check off, for a local
   installation that uses a model served on the same machine or network.
   An institution's own services often have public addresses but are only meant
   to be reached from inside its network: MINIGPTKB_BLOCKED_ENDPOINT_NETWORKS
   (comma-separated, e.g. "141.76.0.0/16,141.30.0.0/16") refuses endpoints in
   such ranges as well, and MINIGPTKB_ALLOWED_ENDPOINT_URLS (comma-separated
   base URLs, e.g. "https://llm.scads.ai/v1") exempts the API the instance is
   meant to use there: exactly that base URL and paths under it, nothing else on
   that host.
4. An error answer of an endpoint other than the known APIs (ScaDS.AI, OpenAI,
   OpenRouter) is replaced by a message with only its HTTP status, so the site
   does not show a third party's response to whoever entered the URL. Whether
   the endpoint said the prompt is too long for the model is kept, because runs
   handle that case differently (app/llm_errors.py).
"""

from __future__ import annotations

import ipaddress
import os
import socket
import threading
import time
from typing import Any, Iterable
from urllib.parse import urlsplit

import httpcore
import httpx
from openai import DefaultHttpxClient

from app.llm_errors import CONTEXT_PHRASES

ALLOW_PRIVATE = os.environ.get("MINIGPTKB_ALLOW_PRIVATE_ENDPOINTS", "").strip().lower() in ("1", "true", "yes")

# The paths of the model API that the server requests (model list, chat, embeddings).
API_PATH_SUFFIXES = ("/models", "/chat/completions", "/embeddings")
# Characters that have no place in an endpoint's base URL after the scheme, and
# that could change which path the request reaches.
_FORBIDDEN_IN_URL = ("?", "#", "%", ";", "\\", "@", "..")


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
# The known APIs whose error answers are shown as they are (they explain e.g. a
# wrong key or an unknown model).
DETAILED_ERROR_URLS = _allowed_urls("https://llm.scads.ai/v1,https://api.openai.com/v1,https://openrouter.ai/api/v1")


def _under(url: str, bases: Iterable[tuple[str, str, int, str]]) -> bool:
    """Whether the URL is one of the base URLs, or a path under it."""
    parts = urlsplit(url.strip())
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        return False
    path = parts.path
    if parts.username or parts.password or parts.query or parts.fragment \
            or any(token in url.split("://", 1)[-1] for token in _FORBIDDEN_IN_URL):
        return False
    for scheme, host, allowed_port, base in bases:
        if (parts.scheme, (parts.hostname or "").lower(), port) == (scheme, host, allowed_port) and (
            path.rstrip("/") == base or path.startswith(base + "/")
        ):
            return True
    return False


def _allowed_base(url: str) -> bool:
    """Whether the URL is one of the allowed base URLs, or a path under it."""
    return _under(url, ALLOWED_URLS)


def _allowed_host(host: str, port: int) -> bool:
    """Whether an allowed base URL is on this host and port (for blocked networks)."""
    return any((host.lower(), port) == (allowed_host, allowed_port)
               for _, allowed_host, allowed_port, _ in ALLOWED_URLS)


# Resolutions are kept briefly so a run does not look up its endpoint for
# every request (the connection itself is always checked again, see below).
RESOLVE_TTL_SECONDS = 60.0
_resolved: dict[tuple[str, int], tuple[float, str | None]] = {}
_lock = threading.Lock()


class EndpointNotAllowed(ValueError):
    pass


BLOCKED = "blocked"  # the host is in a blocked network: allowed only as an allowed base URL


def _address_problem(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str | None:
    """Why this address may not be called, BLOCKED for a blocked network, or None."""
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    if not address.is_global:
        return f"non-public address ({address})"
    if any(address in network for network in BLOCKED_NETWORKS):
        return BLOCKED
    return None


def _addresses(host: str, port: int) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    return list(dict.fromkeys(ipaddress.ip_address(info[4][0].split("%")[0]) for info in infos))


def _problem(host: str, port: int) -> str | None:
    """Why the host may not be called, or None when all its addresses are public."""
    try:
        addresses = _addresses(host, port)
    except (socket.gaierror, UnicodeError):
        return f"The endpoint host {host!r} could not be resolved."
    for address in addresses:
        problem = _address_problem(address)
        if problem == BLOCKED:
            return BLOCKED
        if problem:
            return (f"The endpoint host {host!r} resolves to a {problem}; "
                    "only publicly reachable endpoints are allowed.")
    return None


def check_url(url: str) -> None:
    """Raises EndpointNotAllowed unless the URL is a plain http(s) URL on a public host."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise EndpointNotAllowed("The endpoint must be an http:// or https:// URL.")
    rest = url.strip().split("://", 1)[1]
    if parts.username or parts.password or parts.query or parts.fragment \
            or any(token in rest for token in _FORBIDDEN_IN_URL) or any(ord(ch) <= 32 for ch in rest):
        raise EndpointNotAllowed(
            "The endpoint must be a plain base URL such as https://api.example.org/v1 "
            "(no ?, #, %, ;, @, .. or login details).")
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        raise EndpointNotAllowed("The endpoint URL has an invalid port.") from None
    if ALLOW_PRIVATE:
        return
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


def check_request_url(url: str) -> None:
    """check_url, and the request must go to a model API path (see API_PATH_SUFFIXES)."""
    check_url(url)
    if not urlsplit(url).path.endswith(API_PATH_SUFFIXES):
        raise EndpointNotAllowed("Only the model API of an endpoint (…/models, …/chat/completions, "
                                 "…/embeddings) may be requested.")


def refusal(exc: BaseException | None) -> EndpointNotAllowed | None:
    """The EndpointNotAllowed behind an exception (the OpenAI client wraps it), if any."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, EndpointNotAllowed):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


class _CheckedNetworkBackend(httpcore.NetworkBackend):
    """Resolves the host when a connection is opened, checks every address, and
    connects to a checked address (TLS still verifies the host name)."""

    def __init__(self, inner: httpcore.NetworkBackend) -> None:
        self._inner = inner

    def _checked_addresses(self, host: str, port: int) -> list[str]:
        if ALLOW_PRIVATE:
            return [host]
        try:
            addresses = _addresses(host, port)
        except (socket.gaierror, UnicodeError) as exc:
            raise httpcore.ConnectError(f"The endpoint host {host!r} could not be resolved.") from exc
        for address in addresses:
            problem = _address_problem(address)
            if problem == BLOCKED and _allowed_host(host, port):
                continue
            if problem:
                raise EndpointNotAllowed(
                    f"The endpoint host {host!r} resolves to a "
                    f"{'blocked network' if problem == BLOCKED else problem}; this site may not send requests there.")
        return [str(address) for address in addresses]

    def connect_tcp(self, host: str, port: int, timeout: float | None = None,
                    local_address: str | None = None, socket_options: Any = None) -> httpcore.NetworkStream:
        error: Exception | None = None
        for address in self._checked_addresses(host, port):
            try:
                return self._inner.connect_tcp(address, port, timeout=timeout, local_address=local_address,
                                               socket_options=socket_options)
            except httpcore.ConnectError as exc:
                error = exc
        raise error or httpcore.ConnectError(f"No address of {host!r} could be reached.")

    def connect_unix_socket(self, path: str, timeout: float | None = None,
                            socket_options: Any = None) -> httpcore.NetworkStream:
        raise EndpointNotAllowed("Unix sockets are not allowed as model endpoints.")

    def sleep(self, seconds: float) -> None:
        self._inner.sleep(seconds)


# How much of an error answer is read to find out whether it is about the
# context window; the rest is not needed.
_ERROR_BYTES_READ = 65536


def _withheld(response: httpx.Response) -> httpx.Response:
    """The error answer with the endpoint's own text replaced (see point 4 above)."""
    seen = b""
    try:
        for chunk in response.iter_bytes():
            seen += chunk
            if len(seen) >= _ERROR_BYTES_READ:
                break
    except httpx.HTTPError:
        pass
    finally:
        response.close()
    status = response.status_code
    if any(phrase in seen.decode("utf-8", "replace").lower() for phrase in CONTEXT_PHRASES):
        message = f"The endpoint reported that the prompt exceeds the model's maximum context length (HTTP {status})."
    else:
        message = f"The endpoint answered HTTP {status}; its response is not shown on this site."
    # Kept: what the pacing and the client's retries use.
    headers = {name: value for name, value in response.headers.items()
               if name.lower() == "retry-after" or name.lower().startswith("x-ratelimit")}
    return httpx.Response(status, headers=headers,
                          json={"error": {"message": message, "type": "endpoint_error", "code": status}})


class _GuardedTransport(httpx.BaseTransport):
    """Checks every request (redirects included) before it is sent, and replaces
    the error answers of unknown endpoints."""

    def __init__(self, inner: httpx.BaseTransport) -> None:
        self._inner = inner

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        check_request_url(url)
        response = self._inner.handle_request(request)
        if response.status_code >= 400 and not _under(url, DETAILED_ERROR_URLS):
            return _withheld(response)
        return response

    def close(self) -> None:
        self._inner.close()


def _checked_transport() -> httpx.HTTPTransport:
    """An HTTP transport whose connections go only to checked addresses."""
    transport = httpx.HTTPTransport(limits=httpx.Limits(max_connections=1000, max_keepalive_connections=100))
    pool = getattr(transport, "_pool", None)
    backend = getattr(pool, "_network_backend", None)
    if backend is None:  # an httpx/httpcore version that keeps these elsewhere: refuse to run unchecked
        raise RuntimeError("Cannot install the endpoint address check on this version of httpx/httpcore.")
    pool._network_backend = _CheckedNetworkBackend(backend)
    return transport


def http_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """An HTTP client for the OpenAI SDK that checks every request it sends.
    `transport` replaces the network (for tests); the checks still apply."""
    inner = transport if transport is not None else _checked_transport()
    # trust_env=False: a proxy from the environment would get its own transport,
    # past these checks.
    return DefaultHttpxClient(transport=_GuardedTransport(inner), trust_env=False)
