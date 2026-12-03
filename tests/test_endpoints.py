"""Tests of the endpoint checks: requests stay away from the server's own network
and go only to the model API, and unknown endpoints' error answers are not shown."""

from __future__ import annotations

import ipaddress
import socket
import unittest
from unittest import mock

import httpx
from fastapi.testclient import TestClient
from openai import APIStatusError, OpenAI

from app import endpoints
from app.llm_errors import context_window_error


def resolving_to(*addresses):
    """A getaddrinfo that resolves every host to these addresses."""
    def getaddrinfo(host, port, *args, **kwargs):
        return [(socket.AF_INET6 if ":" in a else socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port))
                for a in addresses]
    return getaddrinfo


def blocked_network(network="141.76.0.0/16", allowed="https://llm.example.org/v1"):
    """Patches for an instance that blocks a network except one allowed base URL."""
    return (mock.patch.object(endpoints, "BLOCKED_NETWORKS", (ipaddress.ip_network(network),)),
            mock.patch.object(endpoints, "ALLOWED_URLS", endpoints._allowed_urls(allowed)))


class CheckUrlTest(unittest.TestCase):
    def setUp(self):
        endpoints._resolved.clear()

    def assertRefused(self, url, check=endpoints.check_url):
        with self.assertRaises(endpoints.EndpointNotAllowed):
            check(url)

    def test_internal_addresses_are_refused(self):
        for url in ("http://127.0.0.1:8000/v1", "http://localhost/v1", "http://10.1.2.3/v1",
                    "http://192.168.0.5:11434/v1", "http://169.254.169.254/latest", "http://[::1]/v1",
                    "http://[::ffff:127.0.0.1]/v1", "http://0.0.0.0/v1", "http://100.64.0.1/v1"):
            with self.subTest(url=url):
                self.assertRefused(url)

    def test_other_schemes_are_refused(self):
        for url in ("file:///etc/passwd", "ftp://1.1.1.1/", "llm.scads.ai/v1", ""):
            with self.subTest(url=url):
                self.assertRefused(url)

    def test_plain_base_urls_are_allowed(self):
        for url in ("https://1.1.1.1/v1", "https://1.1.1.1/v1/", "https://1.1.1.1/api/v1",
                    "https://1.1.1.1:8443/openai/deployments/gpt-4o", "http://1.1.1.1"):
            with self.subTest(url=url):
                endpoints.check_url(url)

    def test_urls_that_change_the_requested_path_are_refused(self):
        """Every public host, not only blocked networks (cases from a real attack: a trailing
        "?" made the client's /models or /chat/completions a query string)."""
        for url in ("https://1.1.1.1/key/generate?", "https://1.1.1.1/key/generate#",
                    "https://1.1.1.1/api/public/projects?x=", "https://1.1.1.1/?", "https://1.1.1.1/v1?",
                    "https://1.1.1.1/key/generate%3F", "https://1.1.1.1/key/list%23", "https://1.1.1.1/key/list%253F",
                    "https://1.1.1.1/key/list;", "https://1.1.1.1/v1@webhook.site/x/uinfo",
                    "https://1.1.1.1/v1/../key/list", "https://1.1.1.1/v1/%2e%2e/key", "https://1.1.1.1/v1%2fkey",
                    "https://user:pw@1.1.1.1/v1", "https://1.1.1.1/v1\\key", "https://1.1.1.1/v 1"):
            with self.subTest(url=url), self.assertRaises(endpoints.EndpointNotAllowed) as refused:
                endpoints.check_url(url)
            self.assertIn("plain base URL", str(refused.exception))

    def test_requests_go_only_to_the_model_api(self):
        for url in ("https://1.1.1.1/v1/models", "https://1.1.1.1/v1/chat/completions",
                    "https://1.1.1.1/v1/embeddings", "https://1.1.1.1/models"):
            with self.subTest(url=url):
                endpoints.check_request_url(url)
        for url in ("https://1.1.1.1/key/generate", "https://1.1.1.1/", "https://1.1.1.1/api/public/projects",
                    "https://1.1.1.1/v1/models?x=1", "https://1.1.1.1/v1/models/extra"):
            with self.subTest(url=url):
                self.assertRefused(url, endpoints.check_request_url)

    def test_blocked_networks(self):
        blocked, allowed = blocked_network("1.1.1.0/24")
        with blocked, allowed, mock.patch.object(endpoints.socket, "getaddrinfo", resolving_to("1.1.1.1")):
            # the allowed API: its base URL and paths under it
            for url in ("https://llm.example.org/v1", "https://llm.example.org/v1/", "https://LLM.example.org/v1",
                        "https://llm.example.org/v1/models", "https://llm.example.org/v1/chat/completions"):
                with self.subTest(url=url):
                    endpoints.check_url(url)
            # anything else on that host or in that network (cases from a real attack)
            for url in ("https://llm.example.org/key/generate", "https://llm.example.org/user/new",
                        "https://llm.example.org:8443/v1", "http://llm.example.org/v1", "https://llm.example.org/",
                        "https://langfuse.llm.example.org/api/public/projects", "https://1.1.1.1/v1"):
                with self.subTest(url=url), self.assertRaises(endpoints.EndpointNotAllowed) as refused:
                    endpoints.check_url(url)
                self.assertIn("may not send requests to", str(refused.exception))
            for url in ("https://llm.example.org/v1@webhook.site/x/uinfo", "https://llm.example.org/v1/../key/list",
                        "https://llm.example.org/v1/%2e%2e/key/list", "https://llm.example.org/v1%2fkey",
                        "https://user:pw@llm.example.org/v1", "https://llm.example.org/v1?"):
                with self.subTest(url=url):
                    self.assertRefused(url)
        with mock.patch.object(endpoints, "BLOCKED_NETWORKS", (ipaddress.ip_network("1.1.1.0/24"),)):
            endpoints._resolved.clear()
            endpoints.check_url("https://8.8.8.8/v1")  # outside the blocked ranges any base URL is fine

    def test_can_be_turned_off(self):
        with mock.patch.object(endpoints, "ALLOW_PRIVATE", True):
            endpoints.check_url("http://127.0.0.1:8000/v1")
            self.assertRefused("http://127.0.0.1:8000/v1?")  # the URL rules still apply


class FakeBackend:
    """Records where connections are opened instead of opening them."""

    def __init__(self):
        self.connected = []

    def connect_tcp(self, host, port, **kwargs):
        self.connected.append((host, port))
        return "stream"

    def sleep(self, seconds):
        pass


class ConnectionAddressTest(unittest.TestCase):
    """The address is checked again when the connection is opened (DNS rebinding)."""

    def setUp(self):
        endpoints._resolved.clear()
        self.fake = FakeBackend()
        self.backend = endpoints._CheckedNetworkBackend(self.fake)

    def connect(self, host, *addresses, port=443):
        with mock.patch.object(endpoints.socket, "getaddrinfo", resolving_to(*addresses)):
            return self.backend.connect_tcp(host, port)

    def test_connects_to_the_checked_address(self):
        self.connect("api.example.org", "1.1.1.1")
        self.assertEqual(self.fake.connected, [("1.1.1.1", 443)])

    def test_internal_address_at_connection_time_is_refused(self):
        for addresses in (("127.0.0.1",), ("10.0.0.1",), ("1.1.1.1", "192.168.0.1"), ("::1",), ("169.254.169.254",)):
            with self.subTest(addresses=addresses), self.assertRaises(endpoints.EndpointNotAllowed):
                self.connect("rebind.example.org", *addresses)
        self.assertEqual(self.fake.connected, [])

    def test_blocked_network_only_for_the_allowed_host(self):
        blocked, allowed = blocked_network()
        with blocked, allowed:
            with self.assertRaises(endpoints.EndpointNotAllowed):
                self.connect("rebind.example.org", "141.76.14.75")
            self.connect("llm.example.org", "141.76.14.75")
        self.assertEqual(self.fake.connected, [("141.76.14.75", 443)])

    def test_rebinding_after_the_url_check(self):
        """The URL check sees a public address, the connection a private one."""
        answers = iter([resolving_to("1.1.1.1"), resolving_to("127.0.0.1")])
        with mock.patch.object(endpoints.socket, "getaddrinfo", lambda *a, **k: next(answers)(*a, **k)):
            client = endpoints.http_client()  # the real network transport, refused before any connection
            with self.assertRaises(endpoints.EndpointNotAllowed):
                client.get("http://rebind.example.org/v1/models")

    def test_can_be_turned_off(self):
        with mock.patch.object(endpoints, "ALLOW_PRIVATE", True):
            self.backend.connect_tcp("localhost", 11434)
        self.assertEqual(self.fake.connected, [("localhost", 11434)])

    def test_real_client_installs_the_check(self):
        transport = endpoints.http_client()._transport
        self.assertIsInstance(transport, endpoints._GuardedTransport)
        self.assertIsInstance(transport._inner._pool._network_backend, endpoints._CheckedNetworkBackend)


class ModelClientTest(unittest.TestCase):
    """Through the OpenAI client, as the server uses it."""

    def setUp(self):
        endpoints._resolved.clear()
        self.requests = []
        self.answer = lambda request: httpx.Response(200, json={"object": "list", "data": [{"id": "m", "object": "model"}]})

    def client(self, base_url):
        def handler(request):
            self.requests.append(f"{request.method} {request.url.raw_path.decode()}")
            return self.answer(request)
        return OpenAI(base_url=base_url, api_key="user-key", max_retries=0,
                      http_client=endpoints.http_client(transport=httpx.MockTransport(handler)))

    def test_model_api_requests_are_sent(self):
        client = self.client("https://1.1.1.1/v1")
        client.models.list()
        self.answer = lambda request: httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}]})
        client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
        self.assertEqual(self.requests, ["GET /v1/models", "POST /v1/chat/completions"])

    def test_query_trick_is_never_sent(self):
        """https://host/key/generate? would have become GET /key/generate?/models."""
        for base in ("https://1.1.1.1/key/generate?", "https://1.1.1.1/?", "https://1.1.1.1/key/generate#"):
            with self.subTest(base=base), self.assertRaises(Exception) as failed:
                self.client(base).models.list()
            self.assertIsNotNone(endpoints.refusal(failed.exception))
        self.assertEqual(self.requests, [])

    def test_redirects_are_checked(self):
        for location in ("http://127.0.0.1:8000/v1/models", "https://1.1.1.1/key/generate"):
            self.requests.clear()
            self.answer = lambda request: httpx.Response(302, headers={"Location": location}) \
                if request.url.path == "/v1/models" else httpx.Response(200, text="internal")
            with self.subTest(location=location), self.assertRaises(Exception) as failed:
                self.client("https://1.1.1.1/v1").models.list()
            self.assertIsNotNone(endpoints.refusal(failed.exception))
            self.assertEqual(self.requests, ["GET /v1/models"])

    def test_unknown_endpoint_error_text_is_not_shown(self):
        self.answer = lambda request: httpx.Response(
            404, headers={"retry-after": "7", "server": "secret-server"}, json={"error": "secret admin data"})
        with self.assertRaises(APIStatusError) as failed:
            self.client("https://1.1.1.1/v1").models.list()
        self.assertEqual(failed.exception.status_code, 404)
        self.assertIn("HTTP 404", str(failed.exception))
        self.assertNotIn("secret", str(failed.exception))
        self.assertEqual(failed.exception.response.headers.get("retry-after"), "7")
        self.assertNotIn("server", failed.exception.response.headers)

    def test_context_window_errors_are_still_recognized(self):
        self.answer = lambda request: httpx.Response(400, json={"error": {"message": (
            "This model's maximum context length is 8192 tokens. However, you requested 9000 tokens.")}})
        with self.assertRaises(APIStatusError) as failed:
            self.client("https://1.1.1.1/v1").chat.completions.create(model="m", messages=[])
        self.assertNotIn("8192", str(failed.exception))
        self.assertIsNotNone(context_window_error(failed.exception, "m"))

    def test_known_apis_show_their_error_text(self):
        self.answer = lambda request: httpx.Response(401, json={"error": {"message": "Invalid API key."}})
        with mock.patch.object(endpoints.socket, "getaddrinfo", resolving_to("1.1.1.1")):
            for base in ("https://llm.scads.ai/v1", "https://api.openai.com/v1", "https://openrouter.ai/api/v1"):
                with self.subTest(base=base), self.assertRaises(APIStatusError) as failed:
                    self.client(base).models.list()
                self.assertIn("Invalid API key.", str(failed.exception))


class ModelListApiTest(unittest.TestCase):
    def test_refused_endpoint_gets_a_reason(self):
        from app import server
        client = TestClient(server.app)
        with mock.patch.object(server, "ALLOW_CUSTOM_ENDPOINTS", True):
            response = client.post("/api/models", json={"llm_url": "https://1.1.1.1/key/generate?", "api_key": ""})
        self.assertEqual(response.status_code, 400)
        self.assertIn("plain base URL", response.json()["detail"])

    def test_only_preset_endpoints_by_default(self):
        from app import server
        client = TestClient(server.app)
        self.assertFalse(server.ALLOW_CUSTOM_ENDPOINTS)
        for url in ("https://example.org/v1", "https://llm.scads.ai/v1/key/list", "https://llm.scads.ai",
                    "https://LLM.scads.ai/V1", " https://llm.scads.ai/v1", "https://llm.scads.ai/v1?"):
            with self.subTest(url=url):
                response = client.post("/api/models", json={"llm_url": url, "api_key": "x"})
                self.assertEqual(response.status_code, 400)
                self.assertIn("only uses the endpoints offered", response.json()["detail"])
        server._check_endpoint("https://api.openai.com/v1/")
        server._check_endpoint("https://llm.scads.ai/v1")
        self.assertFalse(client.get("/api/site").json()["custom_endpoints"])


class EnvFlagTest(unittest.TestCase):
    def test_values(self):
        from app.envflags import env_flag
        cases = {"": False, "1": True, "YES": True, " true ": True, "on": True,
                 "0": False, "no": False, "False": False, "off": False}
        for value, expected in cases.items():
            with self.subTest(value=value), mock.patch.dict("os.environ", {"X_FLAG": value}):
                self.assertIs(env_flag("X_FLAG"), expected)
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertTrue(env_flag("X_FLAG", default=True))
        for value in ("y", "2", "enabled", "ja"):
            with self.subTest(value=value), mock.patch.dict("os.environ", {"X_FLAG": value}), \
                    self.assertRaises(RuntimeError):
                env_flag("X_FLAG")


if __name__ == "__main__":
    unittest.main()
