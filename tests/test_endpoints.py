"""Tests of the endpoint check that keeps requests away from the server's own network."""

from __future__ import annotations

import unittest
from unittest import mock

import httpx

from app import endpoints


class CheckUrlTest(unittest.TestCase):
    def assertRefused(self, url):
        with self.assertRaises(endpoints.EndpointNotAllowed):
            endpoints.check_url(url)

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

    def test_public_address_is_allowed(self):
        endpoints.check_url("https://1.1.1.1/v1")

    def test_blocked_networks(self):
        import ipaddress
        resolve_all_to_one = lambda host, port, proto: [(None, None, None, None, ("1.1.1.1", port))]
        with mock.patch.object(endpoints, "BLOCKED_NETWORKS", (ipaddress.ip_network("1.1.1.0/24"),)), \
                mock.patch.object(endpoints, "ALLOWED_URLS", endpoints._allowed_urls("https://llm.example.org/v1")), \
                mock.patch.dict(endpoints._resolved, clear=True), \
                mock.patch.object(endpoints.socket, "getaddrinfo", resolve_all_to_one):
            # the allowed API: its base URL and paths under it
            for url in ("https://llm.example.org/v1", "https://llm.example.org/v1/", "https://LLM.example.org/v1",
                        "https://llm.example.org/v1/models", "https://llm.example.org/v1/chat/completions"):
                with self.subTest(url=url):
                    endpoints.check_url(url)
            # anything else on that host or in that network (cases from a real attack)
            for url in ("https://llm.example.org/key/generate", "https://llm.example.org/user/new",
                        "https://llm.example.org/v1@webhook.site/x/uinfo", "https://llm.example.org/v1/../key/list",
                        "https://llm.example.org/v1/%2e%2e/key/list", "https://llm.example.org/v1%2fkey",
                        "https://llm.example.org:8443/v1", "http://llm.example.org/v1", "https://llm.example.org/",
                        "https://user:pw@llm.example.org/v1", "https://langfuse.llm.example.org/api/public/projects",
                        "https://1.1.1.1/v1"):
                with self.subTest(url=url), self.assertRaises(endpoints.EndpointNotAllowed) as refused:
                    endpoints.check_url(url)
                self.assertIn("may not send requests to", str(refused.exception))
        with mock.patch.object(endpoints, "BLOCKED_NETWORKS", (ipaddress.ip_network("1.1.1.0/24"),)), \
                mock.patch.dict(endpoints._resolved, clear=True):
            endpoints.check_url("https://8.8.8.8/key/generate")  # outside the blocked ranges any path is fine

    def test_can_be_turned_off(self):
        with mock.patch.object(endpoints, "ALLOW_PRIVATE", True):
            endpoints.check_url("http://127.0.0.1:8000/v1")

    def test_every_request_is_checked(self):
        """Also the target of a redirect from a public endpoint."""
        def handler(request):
            if request.url.host == "1.1.1.1":
                return httpx.Response(302, headers={"Location": "http://127.0.0.1:8000/secret"})
            return httpx.Response(200, text="internal")

        client = endpoints.http_client()
        client._transport = httpx.MockTransport(handler)
        with self.assertRaises(endpoints.EndpointNotAllowed):
            client.get("https://1.1.1.1/v1/models")


if __name__ == "__main__":
    unittest.main()
