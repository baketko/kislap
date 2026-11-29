"""Tests for the resumable download in the Kaggle client.

The pilot checkpoint is 546 MB. The phone's connection dropped the first
download attempt after 7.7 MB, so the client now streams to disk and
resumes with an HTTP ``Range`` request.

These tests use a local server that deliberately drops the connection
mid-file, twice, and then serves the rest — which is exactly the failure
the phone hit.
"""
import os
import shutil
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from kislap.train.kaggle_api import KaggleApi, KaggleApiError

PAYLOAD = bytes(range(256)) * 64  # 16 KB, deterministic


class _FlakyHandler(BaseHTTPRequestHandler):
    """Serves the payload, but truncates the first two responses."""

    drops_left = 2
    seen_ranges = None

    def log_message(self, *_args):
        pass

    def do_GET(self):
        rng = self.headers.get("Range")
        if _FlakyHandler.seen_ranges is None:
            _FlakyHandler.seen_ranges = []
        _FlakyHandler.seen_ranges.append(rng)
        start = 0
        if rng and rng.startswith("bytes="):
            try:
                start = int(rng.split("=", 1)[1].split("-", 1)[0])
            except ValueError:
                start = 0
        body = PAYLOAD[start:]
        if start:
            self.send_response(206)
            self.send_header("Content-Range",
                             f"bytes {start}-{len(PAYLOAD) - 1}/{len(PAYLOAD)}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if _FlakyHandler.drops_left > 0:
            _FlakyHandler.drops_left -= 1
            # Announce a length, send half, then hang up.
            self.wfile.write(body[: len(body) // 2])
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(body)


class TestResumableDownload(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), _FlakyHandler)
        _FlakyHandler.drops_left = 2
        _FlakyHandler.seen_ranges = None
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/file.bin"
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "file.bin")
        self.api = KaggleApi(token="x", max_retries=6)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_download_completes_after_dropped_connections(self):
        self.api._download_file(self.url, self.path)
        with open(self.path, "rb") as fh:
            data = fh.read()
        self.assertEqual(data, PAYLOAD)
        self.assertEqual(os.path.getsize(self.path), len(PAYLOAD))

    def test_the_retry_asks_for_the_remaining_bytes(self):
        self.api._download_file(self.url, self.path)
        ranges = _FlakyHandler.seen_ranges
        self.assertGreaterEqual(len(ranges), 2)
        self.assertIsNone(ranges[0])
        self.assertTrue(any(r and r.startswith("bytes=") for r in ranges[1:]))

    def test_a_server_that_ignores_range_rewrites_the_file(self):
        # A server that replies 200 to a ranged request must not corrupt
        # the file: the client rewrites it from scratch.
        class _IgnoringRange(_FlakyHandler):
            drops_left = 0

            def do_GET(self):
                _IgnoringRange.seen_ranges = (_IgnoringRange.seen_ranges or []) + [self.headers.get("Range")]
                self.send_response(200)
                self.send_header("Content-Length", str(len(PAYLOAD)))
                self.end_headers()
                self.wfile.write(PAYLOAD)

        server = HTTPServer(("127.0.0.1", 0), _IgnoringRange)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/file.bin"
            with open(self.path, "wb") as fh:
                fh.write(b"stale partial data")
            self.api._download_file(url, self.path)
            with open(self.path, "rb") as fh:
                self.assertEqual(fh.read(), PAYLOAD)
        finally:
            server.shutdown()
            server.server_close()


class TestDownloadFailure(unittest.TestCase):
    def test_a_404_is_raised_immediately(self):
        api = KaggleApi(token="x", max_retries=2)
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            path = tmp.name
        try:
            with self.assertRaises(KaggleApiError):
                api._download_file("http://127.0.0.1:1/missing.bin", path)
        finally:
            if os.path.exists(path):
                os.unlink(path)


if __name__ == "__main__":
    unittest.main()
