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
        with mock.patch.object(endpoints, "BLOCKED_NETWORKS", (ipaddress.ip_network("1.1.1.0/24"),)), \
                mock.patch.object(endpoints, "ALLOWED_HOSTS", frozenset({"one.one.one.one"})), \
                mock.patch.dict(endpoints._resolved, clear=True):
            with self.assertRaises(endpoints.EndpointNotAllowed) as refused:
                endpoints.check_url("https://1.1.1.1/v1")
            self.assertIn("network this site may not send requests to", str(refused.exception))
            endpoints.check_url("https://8.8.8.8/v1")  # outside the blocked range
        with mock.patch.object(endpoints, "BLOCKED_NETWORKS", (ipaddress.ip_network("1.1.1.0/24"),)), \
                mock.patch.object(endpoints, "ALLOWED_HOSTS", frozenset({"one.one.one.one"})), \
                mock.patch.dict(endpoints._resolved, clear=True), \
                mock.patch.object(endpoints.socket, "getaddrinfo", lambda host, port, proto: [(None, None, None, None, ("1.1.1.1", port))]):
            endpoints.check_url("https://one.one.one.one/v1")  # an allowed host in the blocked range
            with self.assertRaises(endpoints.EndpointNotAllowed):
                endpoints.check_url("https://other.example/v1")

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
