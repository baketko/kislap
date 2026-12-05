"""Tests for the Console HTTP server: routes, credential flow, error paths."""
import http.client
import json
import os
import threading
import unittest

from kislap.console.server import create_server
from kislap.console.vault import Vault
from kislap.testkit import clean_tmp, make_tmp


class TestConsoleServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = make_tmp()
        vault = Vault(os.path.join(cls.tmp, "vault.json"))
        cls.server, cls.state = create_server(
            vault=vault, port=0, opencode_db=os.path.join(cls.tmp, "none.db")
        )
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        clean_tmp(cls.tmp)

    def _req(self, method, path, payload=None, token=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        body = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"} if body else {}
        if token is not False:
            headers["X-Kislap-Token"] = token or self.state["token"]
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        data = json.loads(raw) if raw else None
        return resp.status, data

    def test_status_shape(self):
        status, data = self._req("GET", "/api/status")
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])
        self.assertIn("credentials", data)
        self.assertFalse(data["nim_in_opencode"])

    def test_index_page_served(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8")
        conn.close()
        self.assertEqual(resp.status, 200)
        self.assertIn("Kislap Console", body)

    def test_set_credential_flow(self):
        status, data = self._req(
            "POST", "/api/credential", {"name": "hf", "value": "tok"}
        )
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])
        status, data = self._req("GET", "/api/status")
        self.assertIn("hf", data["credentials"])

    def test_bad_credential_request(self):
        status, data = self._req("POST", "/api/credential", {"name": "", "value": ""})
        self.assertEqual(status, 400)
        self.assertFalse(data["ok"])

    def test_delete_credential(self):
        self._req("POST", "/api/credential", {"name": "temp", "value": "x"})
        status, data = self._req("POST", "/api/delete", {"name": "temp"})
        self.assertEqual(status, 200)
        status, data = self._req("GET", "/api/status")
        self.assertNotIn("temp", data["credentials"])

    def test_test_endpoint_without_keys(self):
        status, data = self._req("POST", "/api/test", {"name": "nim"})
        self.assertEqual(status, 200)
        self.assertFalse(data["ok"])
        self.assertIn("no key", data["error"])
        for name in ("kaggle", "huggingface"):
            status, data = self._req("POST", "/api/test", {"name": name})
            self.assertFalse(data["ok"])
        status, data = self._req("POST", "/api/test", {"name": "nope"})
        self.assertFalse(data["ok"])

    def test_import_nim_without_db(self):
        status, data = self._req("POST", "/api/import_nim", {})
        self.assertEqual(status, 200)
        self.assertFalse(data["ok"])

    # ---- authentication -------------------------------------------------

    def test_the_api_requires_the_token(self):
        status, data = self._req("GET", "/api/status", token=False)
        self.assertEqual(status, 401)
        self.assertFalse(data["ok"])

    def test_a_wrong_token_is_rejected(self):
        status, _ = self._req("GET", "/api/status", token="x" * 43)
        self.assertEqual(status, 401)

    def test_a_write_without_the_token_is_rejected(self):
        status, data = self._req(
            "POST", "/api/credential", {"name": "authless", "value": "x"},
            token=False,
        )
        self.assertEqual(status, 401)
        self.assertIsNone(self.state["vault"].get("authless"))

    def test_the_status_response_does_not_leak_the_token(self):
        _, data = self._req("GET", "/api/status")
        self.assertNotIn(self.state["token"], json.dumps(data))

    def test_the_page_does_not_contain_the_token(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/")
        body = conn.getresponse().read().decode("utf-8")
        conn.close()
        self.assertNotIn(self.state["token"], body)
        self.assertIn("X-Kislap-Token", body)

    def test_security_headers_are_set(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/")
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertIn("default-src 'none'", resp.headers["Content-Security-Policy"])
        self.assertEqual(resp.headers["X-Content-Type-Options"], "nosniff")

    def test_a_short_fixed_token_is_refused(self):
        with self.assertRaises(ValueError):
            create_server(port=0, token="short")

    def test_unknown_route(self):
        status, data = self._req("GET", "/nope")
        self.assertEqual(status, 404)

    def test_invalid_json(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request(
            "POST",
            "/api/credential",
            body=b"{not json",
            headers={"Content-Type": "application/json",
                     "X-Kislap-Token": self.state["token"]},
        )
        resp = conn.getresponse()
        data = json.loads(resp.read())
        conn.close()
        self.assertEqual(resp.status, 400)
        self.assertFalse(data["ok"])

    # ---- CSRF / DNS-rebinding hardening ---------------------------------

    def _post_raw(self, path, body, headers, token=None):
        headers = {"Host": f"127.0.0.1:{self.port}", **headers}
        if token is not False:
            headers.setdefault("X-Kislap-Token", token or self.state["token"])
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        # skip_host: otherwise http.client appends its own Host and the server
        # sees a duplicate (the valid one first), masking the test.
        conn.putrequest("POST", path, skip_host=True)
        for k, v in headers.items():
            conn.putheader(k, v)
        conn.putheader("Content-Length", str(len(body)))
        conn.endheaders()
        conn.send(body)
        resp = conn.getresponse()
        data = json.loads(resp.read())
        conn.close()
        return resp.status, data

    def test_cross_origin_post_rejected(self):
        body = json.dumps({"name": "csrf", "value": "stolen"}).encode()
        status, data = self._post_raw(
            "/api/credential",
            body,
            {"Content-Type": "application/json", "Origin": "https://evil.example"},
        )
        self.assertEqual(status, 403)
        self.assertFalse(data["ok"])
        self.assertIsNone(self.state["vault"].get("csrf"), "credential was written!")

    def test_form_content_type_rejected(self):
        body = json.dumps({"name": "csrf2", "value": "x"}).encode()
        status, data = self._post_raw(
            "/api/credential", body, {"Content-Type": "text/plain"}
        )
        self.assertEqual(status, 415)
        self.assertIsNone(self.state["vault"].get("csrf2"))

    def test_foreign_host_rejected(self):
        """DNS rebinding: attacker origin resolves to 127.0.0.1."""
        body = json.dumps({"name": "rebind", "value": "x"}).encode()
        status, data = self._post_raw(
            "/api/credential",
            body,
            {"Content-Type": "application/json", "Host": "evil.example:8787"},
        )
        self.assertEqual(status, 403)
        self.assertIsNone(self.state["vault"].get("rebind"))

    # ---- rate limiting (OWASP A04) ----------------------------------------

    def test_a_flood_of_posts_is_rate_limited(self):
        # A token-authenticated flood of /api/test would otherwise make free
        # outbound calls; 429 is the answer once the bucket drains. A fresh
        # server (and therefore a fresh bucket) is used, so the flood is
        # measured rather than contaminated by every other test's requests.
        from kislap.console.server import _RateLimiter
        tmp = make_tmp()
        try:
            vault = Vault(os.path.join(tmp, "vault.json"))
            server, state = create_server(
                vault=vault, port=0, opencode_db=os.path.join(tmp, "none.db")
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            port = server.server_address[1]
            state["limiter"] = _RateLimiter(2, 60.0, 2)
            statuses = []
            for _ in range(5):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                body = json.dumps({"name": "flood", "value": "x"}).encode()
                conn.request(
                    "POST", "/api/credential", body=body,
                    headers={"Content-Type": "application/json",
                             "X-Kislap-Token": state["token"],
                             "Host": f"127.0.0.1:{port}"},
                )
                resp = conn.getresponse()
                statuses.append(resp.status)
                resp.read()
                conn.close()
            self.assertEqual(statuses[:2], [200, 200])
            self.assertEqual(statuses[2:], [429, 429, 429])
            self.assertEqual(vault.get("flood"), "x")
        finally:
            server.shutdown()
            server.server_close()
            clean_tmp(tmp)


if __name__ == "__main__":
    unittest.main()
