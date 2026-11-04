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

    def _req(self, method, path, payload=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        body = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"} if body else {}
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

    def test_unknown_route(self):
        status, data = self._req("GET", "/nope")
        self.assertEqual(status, 404)

    def test_invalid_json(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request(
            "POST",
            "/api/credential",
            body=b"{not json",
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        data = json.loads(resp.read())
        conn.close()
        self.assertEqual(resp.status, 400)
        self.assertFalse(data["ok"])


if __name__ == "__main__":
    unittest.main()
