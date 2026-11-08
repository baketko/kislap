"""Tests for the HF Hub helper (stubbed HTTP server)."""
import base64
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from kislap.train.hf_hub import HfHub, HfHubError, multipart_body

TOKEN = "hf_testtoken"


class _Handler(BaseHTTPRequestHandler):
    captured = []

    def log_message(self, *args):
        return

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _auth_ok(self):
        return self.headers.get("Authorization") == f"Bearer {TOKEN}"

    def do_GET(self):
        if not self._auth_ok():
            return self._json({"error": "unauthorized"}, 401)
        if self.path == "/api/whoami-v2":
            return self._json({"name": "Caasiyatnilab"})
        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        if not self._auth_ok():
            return self._json({"error": "unauthorized"}, 401)
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        type(self).captured.append(
            {"path": self.path, "body": body, "ctype": self.headers.get("Content-Type", "")}
        )
        if self.path == "/api/repos/create":
            payload = json.loads(body)
            if payload.get("name") == "taken":
                return self._json({"error": "already exists"}, 409)
            return self._json({"url": "https://huggingface.co/" + payload["name"]})
        if "/commit/" in self.path:
            return self._json({"success": True})
        return self._json({"error": "not found"}, 404)


class TestMultipart(unittest.TestCase):
    def test_body_contains_fields_and_file(self):
        body, ctype = multipart_body(
            {"path": "tok/tokenizer.json"}, [("file", "tok.json", b"{}")]
        )
        self.assertIn("multipart/form-data; boundary=", ctype)
        self.assertIn(b'name="path"', body)
        self.assertIn(b"tok/tokenizer.json", body)
        self.assertIn(b'filename="tok.json"', body)
        self.assertIn(b"{}", body)


class TestHfHub(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _Handler.captured = []
        self.hub = HfHub(token=TOKEN, endpoint=self.base, timeout=10)

    def test_whoami(self):
        self.assertEqual(self.hub.whoami()["name"], "Caasiyatnilab")

    def test_create_repo_payload_strips_own_prefix(self):
        self.hub.create_repo("caasiyatnilab/thing", repo_type="model", private=True)
        body = json.loads(_Handler.captured[-1]["body"])
        self.assertEqual(body, {"type": "model", "name": "thing", "private": True})

    def test_create_repo_foreign_prefix_becomes_organization(self):
        self.hub.create_repo("someorg/thing", repo_type="dataset", private=False)
        body = json.loads(_Handler.captured[-1]["body"])
        self.assertEqual(
            body,
            {"type": "dataset", "name": "thing", "private": False, "organization": "someorg"},
        )

    def test_create_repo_existing_is_ok(self):
        out = self.hub.create_repo("caasiyatnilab/taken")
        self.assertEqual(out.get("status"), 409)

    def test_upload_file_commits_ndjson_base64_to_canonical_path(self):
        out = self.hub.upload_file(
            "caasiyatnilab/thing",
            "tokenizer.json",
            b'{"v":1}',
            path_in_repo="tok/tokenizer.json",
        )
        self.assertTrue(out.get("success"))
        entry = _Handler.captured[-1]
        self.assertIn("/api/models/Caasiyatnilab/thing/commit/main", entry["path"])
        self.assertEqual(entry["ctype"], "application/x-ndjson")
        lines = [json.loads(l) for l in entry["body"].decode("utf-8").splitlines() if l.strip()]
        self.assertEqual(lines[0]["key"], "header")
        self.assertIn("summary", lines[0]["value"])
        self.assertEqual(lines[1]["key"], "file")
        value = lines[1]["value"]
        self.assertEqual(value["path"], "tok/tokenizer.json")
        self.assertEqual(value["encoding"], "base64")
        self.assertEqual(base64.b64decode(value["content"]), b'{"v":1}')

    def test_upload_dataset_repo_type(self):
        self.hub.upload_file("kislap/data", "x.bin", b"abc", repo_type="dataset")
        self.assertIn("/api/datasets/kislap/data/commit/main", _Handler.captured[-1]["path"])

    def test_upload_too_large_rejected(self):
        small = HfHub(token=TOKEN, endpoint=self.base, max_inline_bytes=2)
        with self.assertRaises(HfHubError):
            small.upload_file("caasiyatnilab/thing", "big.bin", b"abc")

    def test_401_raises(self):
        bad = HfHub(token="wrong", endpoint=self.base, timeout=10, max_retries=1)
        with self.assertRaises(HfHubError):
            bad.whoami()


if __name__ == "__main__":
    unittest.main()
