"""Tests for the NIM client (stubbed HTTP) and opencode key discovery."""
import json
import os
import sqlite3
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from kislap.nim import NimClient, key_from_opencode_db, mask_key
from kislap.testkit import clean_tmp, make_tmp


class _StubHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # quiet
        return

    def _reply(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.endswith("/models"):
            return self._reply({"data": [{"id": "b/y"}, {"id": "a/x"}]})
        return self._reply({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"{}")
        if not payload.get("model"):
            return self._reply({"error": "no model"}, 400)
        message = {"content": "kumusta!"}
        # The reasoning field is what NIM really returns for a reasoning
        # model: the teacher's thinking arrives NEXT TO the answer, not
        # inside it.
        if payload.get("model") == "m/think":
            message = {
                "content": "kumusta!",
                "reasoning_content": "the user greeted me; answer in Taglish",
            }
        if payload.get("model") == "m/inline":
            message = {"content": "<|think|>already inline</|think|>\nkumusta!"}
        return self._reply({"choices": [{"message": message}]})


class TestNim(unittest.TestCase):
    def test_client_against_stub(self):
        server = HTTPServer(("127.0.0.1", 0), _StubHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = NimClient(
                api_key="test-key",
                base_url=f"http://127.0.0.1:{server.server_port}/v1",
                timeout=10,
            )
            self.assertEqual(client.list_models(), ["a/x", "b/y"])
            answer = client.chat("m", [{"role": "user", "content": "hi"}])
            self.assertEqual(answer, "kumusta!")
        finally:
            server.shutdown()
            server.server_close()

    def test_key_from_opencode_db_json(self):
        try:
            tmp = make_tmp()
            db = os.path.join(tmp, "oc.db")
            con = sqlite3.connect(db)
            con.execute(
                "CREATE TABLE credential (id TEXT, integration_id TEXT, label TEXT,"
                " value TEXT, active INTEGER)"
            )
            con.execute(
                "INSERT INTO credential VALUES ('c1','nvidia','Nvidia', ?, 1)",
                (json.dumps({"type": "api", "key": "nvapi-test"}),),
            )
            con.commit()
            con.close()
            self.assertEqual(key_from_opencode_db(db), "nvapi-test")
        finally:
            clean_tmp(tmp)

    def test_key_from_opencode_db_missing(self):
        self.assertIsNone(key_from_opencode_db("/nonexistent/does-not-exist.db"))

    def test_mask_key(self):
        self.assertEqual(mask_key("nvapi-abcdefghijklmnop"), "nvapi-…mnop")
        self.assertEqual(mask_key(""), "")
        self.assertEqual(mask_key("short"), "…")
        # Keys too short to mask without overlap show nothing at all.
        self.assertEqual(mask_key("nvapi-xyz12"), "nvapi-…")
        # Unknown key shapes leak nothing but the 4-char tail.
        self.assertEqual(mask_key("KGAT_" + "ab12" * 8), "…ab12")


if __name__ == "__main__":
    unittest.main()
