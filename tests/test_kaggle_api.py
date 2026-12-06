"""Tests for the stdlib Kaggle REST client (stubbed HTTP server)."""
import json
import os
import socketserver
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from kislap.testkit import clean_tmp, make_tmp
from kislap.train import jobs
from kislap.train.kaggle_api import KaggleApi, KaggleApiError

TOKEN = "KGAT_" + "ab12" * 8


class _Handler(BaseHTTPRequestHandler):
    captured = []

    def log_message(self, *args):  # quiet
        return

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, data):
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _auth_ok(self):
        return self.headers.get("Authorization") == f"Bearer {TOKEN}"

    def do_POST(self):
        if self.path == "/api/v1/kernels/push":
            if not self._auth_ok():
                return self._json({"code": 401, "message": "Unauthorized access"}, 401)
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            type(self).captured.append(
                {
                    "path": self.path,
                    "body": body,
                    "auth": self.headers.get("Authorization"),
                    "ctype": self.headers.get("Content-Type"),
                }
            )
            return self._json({"message": "kernel push ok"})
        return self._json({"code": 404}, 404)

    def do_GET(self):
        if self.path.startswith("/api/") and not self._auth_ok():
            return self._json({"code": 401, "message": "Unauthenticated"}, 401)
        if self.path.startswith("/api/v1/kernels/status"):
            type(self).captured.append({"path": self.path})
            return self._json({"status": "complete", "failureMessage": None})
        if self.path.startswith("/api/v1/kernels/output"):
            port = self.server.server_port
            return self._json(
                {
                    "files": [
                        {
                            "fileName": "kislap_smoke_result.txt",
                            "url": f"http://127.0.0.1:{port}/blob/result",
                        },
                        {
                            "fileName": "../evil.txt",
                            "url": f"http://127.0.0.1:{port}/blob/evil",
                        },
                    ],
                    "log": "hello log line",
                }
            )
        if self.path == "/blob/result":
            return self._bytes(b"KISLAP_SMOKE_OK\n")
        if self.path == "/blob/evil":
            return self._bytes(b"evil")
        return self._json({"code": 404}, 404)


class TestKaggleApi(unittest.TestCase):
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

    def _api(self, token=TOKEN):
        return KaggleApi(token=token, base_url=self.base, timeout=10)

    def test_push_sends_camelcase_json_with_bearer(self):
        api = self._api()
        meta = jobs.build_metadata(
            owner="kuya", slug="kislap-smoke", code_file="smoke.py", title="Kislap Smoke"
        )
        resp = api.push_kernel(meta, "print('hi')\n")
        self.assertEqual(resp["message"], "kernel push ok")
        cap = _Handler.captured[-1]
        self.assertEqual(cap["auth"], f"Bearer {TOKEN}")
        self.assertEqual(cap["ctype"], "application/json")
        body = cap["body"]
        self.assertEqual(body["slug"], "kuya/kislap-smoke")
        self.assertEqual(body["newTitle"], "Kislap Smoke")
        self.assertEqual(body["text"], "print('hi')\n")
        self.assertEqual(body["kernelType"], "script")
        self.assertTrue(body["isPrivate"])
        self.assertTrue(body["enableInternet"])
        self.assertFalse(body["enableGpu"])
        self.assertFalse(body["enableTpu"])
        self.assertEqual(body["datasetDataSources"], [])
        for key in ("new_title", "kernel_type", "is_private", "enable_gpu", "enable_internet"):
            self.assertNotIn(key, body)

    def test_push_requests_a_tpu_when_the_metadata_says_so(self):
        # The payload used to hardcode "enableTpu": False, so a TPU kernel was
        # silently pushed as a CPU one. A probe that runs on CPU measures
        # nothing and burns a session.
        api = self._api()
        meta = jobs.build_metadata(
            owner="kuya", slug="kislap-tpu-probe", code_file="run.py",
            title="Kislap TPU Probe", enable_tpu=True,
        )
        api.push_kernel(meta, "print('probe')\n")
        body = _Handler.captured[-1]["body"]
        self.assertTrue(body["enableTpu"])
        self.assertFalse(body["enableGpu"])

    def test_status_params(self):
        api = self._api()
        data = api.kernel_status("kuya", "kislap-smoke")
        self.assertEqual(data["status"], "complete")
        path = _Handler.captured[-1]["path"]
        self.assertIn("userName=kuya", path)
        self.assertIn("kernelSlug=kislap-smoke", path)

    def test_download_output_sanitizes_and_writes_log(self):
        api = self._api()
        tmp = make_tmp()
        try:
            files = api.download_output("kuya", "kislap-smoke", tmp)
            names = sorted(os.path.basename(p) for p in files)
            self.assertEqual(
                names, ["evil.txt", "kislap-smoke.log", "kislap_smoke_result.txt"]
            )
            with open(os.path.join(tmp, "kislap_smoke_result.txt"), "rb") as f:
                self.assertEqual(f.read(), b"KISLAP_SMOKE_OK\n")
            with open(os.path.join(tmp, "kislap-smoke.log"), encoding="utf-8") as f:
                self.assertEqual(f.read(), "hello log line")
            self.assertFalse(os.path.exists(os.path.join(os.path.dirname(tmp), "evil.txt")))
        finally:
            clean_tmp(tmp)

    def test_wrong_token_raises(self):
        api = self._api(token="KGAT_" + "0" * 32)
        with self.assertRaises(KaggleApiError) as ctx:
            api.kernel_status("kuya", "kislap-smoke")
        self.assertIn("401", str(ctx.exception))

    def test_unreachable_raises(self):
        api = KaggleApi(token=TOKEN, base_url="http://127.0.0.1:1", timeout=2, max_retries=2, retry_base_delay=0.01)
        with self.assertRaises(KaggleApiError):
            api.kernel_status("kuya", "kislap-smoke")


class _Flaky(KaggleApi):
    """Fails the first N calls with a transient error, then succeeds."""

    def __init__(self, failures, **kwargs):
        super().__init__(**kwargs)
        self.failures = failures
        self.calls = 0

    def _request_once(self, *args, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise KaggleApiError("unreachable: simulated ssl eof")
        return {"ok": True}


class TestRetries(unittest.TestCase):
    def test_retries_transient_then_succeeds(self):
        api = _Flaky(2, token=TOKEN, retry_base_delay=0.01)
        self.assertEqual(api._request("GET", "/x"), {"ok": True})
        self.assertEqual(api.calls, 3)

    def test_exhausts_retries(self):
        api = _Flaky(99, token=TOKEN, max_retries=3, retry_base_delay=0.01)
        with self.assertRaises(KaggleApiError):
            api._request("GET", "/x")
        self.assertEqual(api.calls, 3)

    def test_4xx_never_retries(self):
        class _Four(KaggleApi):
            calls = 0

            def _request_once(self, *args, **kwargs):
                type(self).calls += 1
                raise KaggleApiError("HTTP 401 Unauthenticated")

        api = _Four(token=TOKEN, retry_base_delay=0.01)
        with self.assertRaises(KaggleApiError):
            api._request("GET", "/x")
        self.assertEqual(_Four.calls, 1)

    def test_abrupt_disconnect_becomes_transient_error(self):
        class _Abrupt(socketserver.BaseRequestHandler):
            def handle(self):
                self.request.close()

        server = socketserver.TCPServer(("127.0.0.1", 0), _Abrupt)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            api = KaggleApi(
                token=TOKEN,
                base_url=f"http://127.0.0.1:{server.server_address[1]}",
                max_retries=2,
                retry_base_delay=0.01,
                timeout=3,
            )
            with self.assertRaises(KaggleApiError) as ctx:
                api.kernel_status("u", "k")
            self.assertIn("unreachable", str(ctx.exception))
        finally:
            server.shutdown()
            server.server_close()


class _LyingHandler(BaseHTTPRequestHandler):
    """Sends a Content-Length it does not honour, once (then behaves)."""

    calls = 0

    def log_message(self, *args):
        return

    def do_GET(self):
        type(self).calls += 1
        if type(self).calls == 1:
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"x" * 10)
            self.wfile.flush()
            self.connection.close()
        else:
            body = b"y" * 50
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


class TestFetchRetries(unittest.TestCase):
    def test_incomplete_read_is_retried(self):
        _LyingHandler.calls = 0
        server = ThreadingHTTPServer(("127.0.0.1", 0), _LyingHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            api = KaggleApi(
                token=TOKEN,
                base_url=f"http://127.0.0.1:{server.server_port}",
                max_retries=3,
                retry_base_delay=0.01,
                timeout=5,
            )
            data = api._fetch_bytes(f"http://127.0.0.1:{server.server_port}/blob")
            self.assertEqual(data, b"y" * 50)
            self.assertEqual(_LyingHandler.calls, 2)
        finally:
            server.shutdown()
            server.server_close()


class _RangeHandler(BaseHTTPRequestHandler):
    """Serves one blob with Range support; records every Range header seen."""

    blob = b""
    ranges = []

    def log_message(self, *args):  # quiet
        return

    def do_GET(self):
        rng = self.headers.get("Range")
        _RangeHandler.ranges.append(rng)
        data = _RangeHandler.blob
        if rng and rng.startswith("bytes="):
            start_s, _, end_s = rng[6:].partition("-")
            start = int(start_s)
            end = int(end_s) if end_s else len(data) - 1
            if start >= len(data):
                # mirrors real servers: a range past the end is unsatisfiable
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            part = data[start:end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(len(part)))
        else:
            part = data
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Type", "application/octet-stream")
        self.end_headers()
        self.wfile.write(part)


class TestResumeSafety(unittest.TestCase):
    """Range-resume must never splice two different files (found live when a
    v2 parity fixture downloaded onto a same-named v1 file and the tail of
    the new file was appended to the old one — silent corruption)."""

    def setUp(self):
        _RangeHandler.ranges = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.api = KaggleApi(
            token=TOKEN,
            base_url=f"http://127.0.0.1:{self.server.server_port}",
            max_retries=2,
            retry_base_delay=0.01,
            timeout=5,
        )
        self.tmp = make_tmp()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        clean_tmp(self.tmp)

    def _url(self):
        return f"http://127.0.0.1:{self.server.server_port}/blob"

    def test_same_name_different_content_is_not_spliced(self):
        remote = bytes(range(256)) * 768  # 192 KiB, distinct from the stale file
        _RangeHandler.blob = remote
        path = os.path.join(self.tmp, "parity.json")
        with open(path, "wb") as fh:
            fh.write(b"OLD-VERSION-CONTENT" * 900)  # 16.2 KiB complete old file
        self.api._download_file(self._url(), path)
        with open(path, "rb") as fh:
            self.assertEqual(fh.read(), remote)

    def test_true_partial_still_resumes(self):
        remote = bytes(range(256)) * 768
        _RangeHandler.blob = remote
        path = os.path.join(self.tmp, "latest.pt")
        with open(path, "wb") as fh:
            fh.write(remote[: len(remote) // 2])  # genuine partial download
        self.api._download_file(self._url(), path)
        with open(path, "rb") as fh:
            self.assertEqual(fh.read(), remote)
        # the main request must have resumed, not restarted: a Range header
        # for the second half is in the log (head probes use bytes=0-…).
        resume_calls = [r for r in _RangeHandler.ranges
                        if r and r.startswith("bytes=")
                        and not r.startswith("bytes=0-")]
        self.assertTrue(resume_calls, f"no resume request seen: {_RangeHandler.ranges}")

    def test_oversized_local_falls_back_to_fresh_on_416(self):
        # Head matches (same first 64 KiB) but the local file is larger than
        # the remote: the resume request gets 416, and the downloader must
        # retry fresh instead of giving up (found live when an errored kernel
        # produced less output than the previous version had).
        head = bytes(range(256)) * 256  # 64 KiB
        remote = head + b"tail-only-in-new-version" * 100
        _RangeHandler.blob = remote
        path = os.path.join(self.tmp, "selftest.md")
        with open(path, "wb") as fh:
            fh.write(head + b"STALE-LONGER-OLD-CONTENT" * 5000)
        self.api._download_file(self._url(), path)
        with open(path, "rb") as fh:
            self.assertEqual(fh.read(), remote)


if __name__ == "__main__":
    unittest.main()
