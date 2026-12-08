"""Tests for fetching a sliced corpus back from the Hub.

The fake Hub serves the tree API, per-slice manifests, and the shard bytes;
the important assertions are the flattened layout (one directory for
``ShardLoader``), the digest check, and that the CDN redirect drops the token.
"""
import hashlib
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from kislap.train.hf_corpus import CorpusError, fetch_corpus


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


REPO = "caasiyatnilab/corpus"

TRAIN0 = b"train-zero" * 100
TRAIN1 = b"train-one" * 50
VAL0 = b"val-zero" * 20
VAL1 = b"val-one" * 30
META = {"vocab_size": 32000, "tokenizer_sha256": "a" * 64}
REDIRECT_PAYLOAD = b"through-the-cdn"


SHA = "a" * 64


def _manifest(job, train, val, *, corrupt=False, sha=SHA):
    entries = [
        {"path": f"train_{job}_00000.bin", "kind": "train",
         "bytes": len(train), "tokens": len(train) // 2,
         "sha256": _sha(train if not corrupt else b"x")},
        {"path": f"val/val_{job}_00000.bin", "kind": "val",
         "bytes": len(val), "tokens": len(val) // 2, "sha256": _sha(val)},
    ]
    return {"job_index": int(job[1:]), "job_count": 2,
            "tokenizer_sha256": sha, "vocab_size": 32000, "shards": 1,
            "train_tokens": len(train) // 2,
            "val_tokens": len(val) // 2, "files": entries}


class _State:
    payloads = {}
    manifests = {}
    seen_auth = []


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        return

    def _send(self, body, code=200, ctype="application/json", headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        _State.seen_auth.append((self.path,
                                 self.headers.get("Authorization")))
        if self.path.endswith("/api/datasets/%s/tree/main/slices" % REPO):
            body = json.dumps([
                {"type": "directory", "path": "slices/j0"},
                {"type": "directory", "path": "slices/j1"},
            ]).encode()
            return self._send(body)
        prefix = "/datasets/%s/resolve/main/slices/" % REPO
        if self.path.startswith(prefix):
            rel = self.path[len(prefix):]
            slice_name, _, name = rel.partition("/")
            name = name.rsplit("/", 1)[-1]
            if name == "manifest.json":
                manifest = _State.manifests.get(slice_name)
                if manifest is None:
                    return self._send(b'{"error":"no manifest"}', 404)
                return self._send(json.dumps(manifest).encode())
            if name == "meta.json":
                return self._send(json.dumps(META).encode())
            if name == "redirect.bin":
                port = self.server.server_port
                return self._send(b"", 302, headers={
                    "Location": "http://localhost:%d/cdn/redirect.bin" % port})
            data = _State.payloads.get(name)
            if data is None:
                return self._send(b'{"error":"not found"}', 404)
            return self._send(data, ctype="application/octet-stream")
        if self.path == "/cdn/redirect.bin":
            return self._send(REDIRECT_PAYLOAD, ctype="application/octet-stream")
        return self._send(b'{"error":"not found"}', 404)


class TestFetchCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = "http://127.0.0.1:%d" % cls.server.server_port

    def setUp(self):
        _State.seen_auth = []
        _State.payloads = {"train_j0_00000.bin": TRAIN0,
                           "val_j0_00000.bin": VAL0,
                           "train_j1_00000.bin": TRAIN1,
                           "val_j1_00000.bin": VAL1}
        _State.manifests = {"j0": _manifest("j0", TRAIN0, VAL0),
                            "j1": _manifest("j1", TRAIN1, VAL1)}
        self.tmp = tempfile.mkdtemp()

    def test_flattens_slices_into_one_directory(self):
        out = fetch_corpus(REPO, self.tmp, endpoint=self.base,
                           token="hf_test", log=lambda *_: None)
        self.assertEqual(out["slices"], ["j0", "j1"])
        self.assertEqual(sorted(os.listdir(self.tmp)),
                         ["manifest.json", "meta.json", "train_j0_00000.bin",
                          "train_j1_00000.bin", "val"])
        self.assertEqual(os.listdir(os.path.join(self.tmp, "val")),
                         ["val_j0_00000.bin", "val_j1_00000.bin"])
        # Totals are the sum of the per-slice manifests, not a re-count.
        self.assertEqual(out["train_tokens"], (len(TRAIN0) + len(TRAIN1)) // 2)
        self.assertEqual(out["val_tokens"],
                         (len(VAL0) + len(VAL1)) // 2)
        with open(os.path.join(self.tmp, "train_j0_00000.bin"), "rb") as fh:
            self.assertEqual(fh.read(), TRAIN0)
        with open(os.path.join(self.tmp, "meta.json"), encoding="utf-8") as fh:
            self.assertEqual(json.load(fh)["vocab_size"], 32000)

    def test_a_verified_file_is_not_downloaded_twice(self):
        fetch_corpus(REPO, self.tmp, endpoint=self.base, log=lambda *_: None)
        path = os.path.join(self.tmp, "train_j0_00000.bin")
        before = os.stat(path).st_mtime_ns
        fetch_corpus(REPO, self.tmp, endpoint=self.base, log=lambda *_: None)
        self.assertEqual(os.stat(path).st_mtime_ns, before)

    def test_a_digest_mismatch_is_fatal_and_leaves_nothing(self):
        _State.manifests["j0"] = _manifest("j0", TRAIN0, VAL0, corrupt=True)
        with self.assertRaises(CorpusError):
            fetch_corpus(REPO, self.tmp, endpoint=self.base, log=lambda *_: None)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "train_j0_00000.bin")))
        self.assertFalse(os.path.exists(
            os.path.join(self.tmp, "train_j0_00000.bin.part")))

    def test_the_cdn_redirect_does_not_carry_the_token(self):
        from kislap.train.hf_corpus import _download
        _download("%s/datasets/%s/resolve/main/slices/j0/redirect.bin"
                  % (self.base, REPO),
                  Path(self.tmp) / "redirect.bin", token="hf_secret")
        cdn = [a for p, a in _State.seen_auth if p == "/cdn/redirect.bin"]
        self.assertEqual(cdn, [None])
        hub = [a for p, a in _State.seen_auth if p.endswith("redirect.bin")
               and p != "/cdn/redirect.bin"]
        self.assertEqual(hub, ["Bearer hf_secret"])

    def test_a_missing_slice_list_is_an_error(self):
        with self.assertRaises(CorpusError):
            fetch_corpus("nobody/nothing", self.tmp, endpoint=self.base,
                         log=lambda *_: None)

    def test_a_full_disk_is_refused_before_the_download(self):
        """8 GB that dies at 99% costs the whole session (audit C12)."""
        from unittest import mock
        from kislap.train import hf_corpus as hc
        with mock.patch.object(hc, "free_bytes", return_value=1024):
            with self.assertRaises(CorpusError) as ctx:
                fetch_corpus(REPO, os.path.join(self.tmp, "small"),
                             endpoint=self.base, log=lambda *_: None)
        message = str(ctx.exception)
        self.assertIn("free", message)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "small",
                                                     "train_j0_00000.bin")))

    def test_an_inconsistent_corpus_is_refused_before_the_download(self):
        """A slice built with another tokenizer is a silent mixture (audit F1)."""
        _State.manifests["j1"] = _manifest("j1", TRAIN1, VAL1, sha="b" * 64)
        with self.assertRaises(CorpusError) as ctx:
            fetch_corpus(REPO, self.tmp, endpoint=self.base, log=lambda *_: None)
        message = str(ctx.exception)
        self.assertIn("different tokenizers", message)
        self.assertEqual(os.listdir(self.tmp), [])

    def test_already_present_bytes_are_not_counted_twice(self):
        """A resumed fetch only needs room for what is missing."""
        from unittest import mock
        from kislap.train import hf_corpus as hc
        fetch_corpus(REPO, self.tmp, endpoint=self.base, log=lambda *_: None)
        need = 0
        for name in ("j0", "j1"):
            m = _State.manifests[name]
            need += sum(e["bytes"] for e in m["files"])
        with mock.patch.object(hc, "free_bytes", return_value=int(need * 1.01)):
            got = fetch_corpus(REPO, self.tmp, endpoint=self.base,
                               log=lambda *_: None)
        self.assertGreater(got["train_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
