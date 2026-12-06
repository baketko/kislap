"""Tests for the HF Hub helper (stubbed HTTP server).

The stub implements the four endpoints the client actually uses —
``whoami``, ``revision``, ``preupload``, the LFS batch and the commit — so
the tests pin the wire format rather than the client's intentions.
"""
import base64
import json
import os
import re
import shutil
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from kislap.train.hf_hub import (
    BytesSource,
    HfHub,
    HfHubError,
    PathSource,
    multipart_body,
    sha256_file,
)

TOKEN = "hf_testtoken"
PARENT = "1" * 40


class _Handler(BaseHTTPRequestHandler):
    captured = []
    lfs_store = {}
    blobs = {}
    lfs_threshold = 1024
    head = PARENT
    conflicts_left = 0
    stale_left = 0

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

    def _base(self):
        return f"http://127.0.0.1:{self.server.server_port}"

    def do_GET(self):
        # The storage host has no Hub token; the redirect target must work
        # without one, which is exactly what the client is being tested on.
        if self.path.startswith("/blob/"):
            type(self).captured.append(
                {"path": self.path,
                 "auth": self.headers.get("Authorization")})
            name = self.path[len("/blob/"):]
            data = type(self).blobs.get(name)
            if data is None:
                return self._json({"error": "not found"}, 404)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if not self._auth_ok():
            return self._json({"error": "unauthorized"}, 401)
        if self.path == "/api/whoami-v2":
            return self._json({"name": "Caasiyatnilab"})
        if re.match(r"^/api/(models|datasets)/.+?/revision/.+$", self.path):
            if type(self).head is None:
                return self._json({"error": "not found"}, 404)
            return self._json({"sha": type(self).head})
        m = re.match(r"^/(models|datasets)/[^/]+/[^/]+/resolve/[^/]+/(.+)$",
                     self.path)
        if m:
            name = m.group(2)
            type(self).captured.append({"path": self.path,
                                        "auth": self.headers.get("Authorization")})
            self.send_response(302)
            # A different host name for the same server: the CDN is never
            # the Hub, and the client must notice that.
            self.send_header("Location", "http://localhost:%d/blob/%s"
                             % (self.server.server_port, name))
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        return self._json({"error": "not found"}, 404)

    def do_PUT(self):
        # The storage host is not the Hub: it must never see the HF token.
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        type(self).captured.append(
            {
                "path": self.path,
                "body": body,
                "ctype": self.headers.get("Content-Type", ""),
                "auth": self.headers.get("Authorization"),
                "presigned": self.headers.get("X-Test-Auth"),
            }
        )
        if self.path.startswith("/storage/"):
            type(self).lfs_store[self.path.rsplit("/", 1)[-1]] = body
            return self._json({"ok": True})
        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        if not self._auth_ok():
            return self._json({"error": "unauthorized"}, 401)
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        type(self).captured.append(
            {
                "path": self.path,
                "body": body,
                "ctype": self.headers.get("Content-Type", ""),
                "auth": self.headers.get("Authorization"),
            }
        )
        if self.path == "/api/repos/create":
            payload = json.loads(body)
            if payload.get("name") == "taken":
                return self._json({"error": "already exists"}, 409)
            return self._json({"url": "https://huggingface.co/" + payload["name"]})
        m = re.match(r"^/api/(models|datasets)/.+?/preupload/.+$", self.path)
        if m:
            payload = json.loads(body)
            files = []
            for f in payload.get("files", []):
                mode = "lfs" if f["size"] > type(self).lfs_threshold else "regular"
                files.append({"path": f["path"], "uploadMode": mode})
            return self._json({"files": files})
        # Both namespaces are modelled, and a bare /<repo>.git URL (the model
        # shape) must 404 exactly as the real Hub does for a dataset.
        if re.match(r"^/(models|datasets)/[^/]+/[^/]+\.git/info/lfs/objects/batch$",
                    self.path):
            payload = json.loads(body)
            objects = [
                {
                    "oid": o["oid"],
                    "size": o["size"],
                    "actions": {
                        "upload": {
                            "href": f"{self._base()}/storage/{o['oid']}",
                            "header": {"X-Test-Auth": "presigned"},
                        }
                    },
                }
                for o in payload.get("objects", [])
            ]
            return self._json({"objects": objects})
        if "/commit/" in self.path:
            if type(self).stale_left > 0:
                type(self).stale_left -= 1
                type(self).head = os.urandom(20).hex()
                return self._json(
                    {"error": "The branch was updated since you opened this "
                              "page. Please refresh and try again."}, 412)
            if type(self).conflicts_left > 0:
                type(self).conflicts_left -= 1
                return self._json(
                    {"error": "Another commit operation is in progress for "
                              "this repository. Please try again later."}, 409)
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


class TestSources(unittest.TestCase):
    def test_sha256_file_streams_and_samples(self):
        with tempfile.NamedTemporaryFile(delete=False) as fh:
            fh.write(b"x" * 4096)
            path = fh.name
        try:
            digest, size, sample = sha256_file(path)
            self.assertEqual(size, 4096)
            self.assertEqual(len(sample), 512)
            import hashlib

            self.assertEqual(digest, hashlib.sha256(b"x" * 4096).hexdigest())
        finally:
            os.unlink(path)

    def test_path_source_hashes_without_loading(self):
        with tempfile.NamedTemporaryFile(delete=False) as fh:
            fh.write(b"abc" * 1000)
            path = fh.name
        try:
            src = PathSource(path)
            self.assertEqual(src.size, 3000)
            self.assertEqual(b"".join(src.chunks()), b"abc" * 1000)
        finally:
            os.unlink(path)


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
        _Handler.lfs_store = {}
        _Handler.blobs = {}
        _Handler.lfs_threshold = 1024
        _Handler.head = PARENT
        _Handler.conflicts_left = 0
        _Handler.stale_left = 0
        self.hub = HfHub(token=TOKEN, endpoint=self.base, timeout=10)

    # ---- basics ---------------------------------------------------------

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

    def test_401_raises(self):
        bad = HfHub(token="wrong", endpoint=self.base, timeout=10, max_retries=1)
        with self.assertRaises(HfHubError):
            bad.whoami()

    # ---- small files stay inline ---------------------------------------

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

    def test_inline_commit_refuses_when_the_server_misroutes_a_big_file(self):
        # The server says "regular" for everything, but the client still
        # refuses to buffer more than max_inline_bytes.
        small = HfHub(token=TOKEN, endpoint=self.base, max_inline_bytes=2)
        with self.assertRaises(HfHubError):
            small.upload_file("caasiyatnilab/thing", "big.bin", b"abc")

    # ---- the LFS path ---------------------------------------------------

    def test_preupload_decides_the_mode(self):
        _Handler.lfs_threshold = 10
        big = BytesSource(b"z" * 50)
        big.repo_path = "shard.bin"
        small = BytesSource(b"z")
        small.repo_path = "tok.json"
        modes = self.hub.preupload("caasiyatnilab/thing", [big, small])
        self.assertEqual(modes, {"shard.bin": "lfs", "tok.json": "regular"})

    def test_large_upload_streams_through_lfs(self):
        _Handler.lfs_threshold = 10
        payload = b"z" * 5000
        out = self.hub.upload_file("caasiyatnilab/thing", "train_000.bin", payload)
        self.assertTrue(out.get("success"))

        puts = [c for c in _Handler.captured if c["path"].startswith("/storage/")]
        self.assertEqual(len(puts), 1)
        put = puts[0]
        # The whole object arrived, in one PUT, with its exact length.
        self.assertEqual(put["body"], payload)
        self.assertEqual(_Handler.lfs_store[src_sha(payload)], payload)
        # Pre-signed storage credentials are forwarded; the Hub token is not.
        self.assertEqual(put["presigned"], "presigned")
        self.assertIsNone(put["auth"])

        commit = [c for c in _Handler.captured if "/commit/" in c["path"]][-1]
        lines = [json.loads(l) for l in commit["body"].decode().splitlines() if l.strip()]
        self.assertEqual(lines[1]["key"], "lfsFile")
        value = lines[1]["value"]
        self.assertEqual(value["path"], "train_000.bin")
        self.assertEqual(value["algo"], "sha256")
        self.assertEqual(value["size"], 5000)
        self.assertEqual(value["oid"], src_sha(payload))

    def test_upload_path_never_reads_the_file_into_memory(self):
        _Handler.lfs_threshold = 10
        with tempfile.NamedTemporaryFile(delete=False) as fh:
            fh.write(b"q" * 200_000)
            path = fh.name
        try:
            out = self.hub.upload_path(
                "caasiyatnilab/thing", path, path_in_repo="ckpt/latest.pt"
            )
            self.assertTrue(out.get("success"))
            commit = [c for c in _Handler.captured if "/commit/" in c["path"]][-1]
            lines = [json.loads(l) for l in commit["body"].decode().splitlines() if l.strip()]
            self.assertEqual(lines[1]["value"]["path"], "ckpt/latest.pt")
            self.assertEqual(lines[1]["value"]["size"], 200_000)
        finally:
            os.unlink(path)

    def test_upload_path_rejects_a_missing_file(self):
        with self.assertRaises(HfHubError):
            self.hub.upload_path("caasiyatnilab/thing", "/nonexistent/x.bin")

    def test_upload_paths_makes_one_commit_for_many_files(self):
        # The Hub limits commit *creation* (HTTP 429, 128 per repo per hour),
        # not files. Nine files committed one at a time spent nine of those;
        # the 4 B build died when the seven-job matrix ran the repo out.
        tmp = tempfile.mkdtemp()
        try:
            files = []
            for i in range(3):
                path = os.path.join(tmp, f"train_0000{i}.bin")
                with open(path, "wb") as fh:
                    fh.write(b"k" * 8)
                files.append((path, f"j0/train_0000{i}.bin"))
            self.hub.upload_paths("caasiyatnilab/thing", files,
                                  repo_type="dataset", commit_summary="slice j0")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        commits = [c for c in _Handler.captured if "/commit/" in c["path"]]
        self.assertEqual(len(commits), 1)
        lines = [json.loads(l) for l in
                 commits[0]["body"].decode("utf-8").splitlines() if l.strip()]
        self.assertEqual([l["value"]["path"] for l in lines[1:]],
                         [p for _, p in files])
        self.assertIn("/api/datasets/Caasiyatnilab/thing/commit/main",
                      commits[0]["path"])

    def test_upload_paths_streams_the_large_ones_and_inlines_the_small(self):
        _Handler.lfs_threshold = 10
        tmp = tempfile.mkdtemp()
        try:
            big = os.path.join(tmp, "train_00000.bin")
            small = os.path.join(tmp, "manifest.json")
            with open(big, "wb") as fh:
                fh.write(b"z" * 5000)
            with open(small, "wb") as fh:
                fh.write(b'{"a":1}')
            self.hub.upload_paths(
                "caasiyatnilab/thing",
                [(big, "j0/train_00000.bin"), (small, "j0/manifest.json")],
                repo_type="dataset",
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        commits = [c for c in _Handler.captured if "/commit/" in c["path"]]
        self.assertEqual(len(commits), 1)
        lines = [json.loads(l) for l in
                 commits[0]["body"].decode("utf-8").splitlines() if l.strip()]
        # Mixed modes in one body: the 5 KB shard goes through LFS, the
        # manifest — which must never travel separately — stays inline.
        self.assertEqual([l["key"] for l in lines], ["header", "lfsFile", "file"])
        puts = [c for c in _Handler.captured if c["path"].startswith("/storage/")]
        self.assertEqual(len(puts), 1)
        self.assertEqual(puts[0]["body"], b"z" * 5000)

    def test_upload_paths_rejects_an_empty_list(self):
        with self.assertRaises(HfHubError):
            self.hub.upload_paths("caasiyatnilab/thing", [])

    def test_download_path_streams_and_drops_the_token(self):
        payload = b"q" * 5000
        _Handler.blobs["run/latest.pt"] = payload
        tmp = tempfile.mkdtemp()
        try:
            dest = os.path.join(tmp, "latest.pt")
            out = self.hub.download_path(
                "caasiyatnilab/thing", "run/latest.pt", dest,
                repo_type="dataset", sha256=src_sha(payload))
            with open(dest, "rb") as fh:
                self.assertEqual(fh.read(), payload)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(out["bytes"], 5000)
        self.assertEqual(out["sha256"], src_sha(payload))
        # The CDN host must not receive the Hub token.
        blob = [c for c in _Handler.captured if c["path"].startswith("/blob/")][0]
        self.assertIsNone(blob["auth"])
        # Dataset namespace, not the model one.
        self.assertTrue(any(c["path"].startswith("/datasets/")
                            for c in _Handler.captured))

    def test_download_path_refuses_a_digest_mismatch_and_leaves_nothing(self):
        _Handler.blobs["run/latest.pt"] = b"z" * 100
        tmp = tempfile.mkdtemp()
        try:
            dest = os.path.join(tmp, "latest.pt")
            with self.assertRaises(HfHubError):
                self.hub.download_path("caasiyatnilab/thing", "run/latest.pt",
                                       dest, sha256="0" * 64)
            self.assertEqual(os.listdir(tmp), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_download_path_missing_raises(self):
        tmp = tempfile.mkdtemp()
        try:
            with self.assertRaises(HfHubError):
                self.hub.download_path("caasiyatnilab/thing", "nope.pt",
                                       os.path.join(tmp, "nope.pt"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_lfs_batch_uses_the_media_type(self):
        _Handler.lfs_threshold = 0
        self.hub.upload_file("caasiyatnilab/thing", "a.bin", b"abcd")
        batch = [c for c in _Handler.captured if c["path"].endswith("objects/batch")][-1]
        self.assertEqual(batch["ctype"], "application/vnd.git-lfs+json")

    def test_dataset_lfs_batch_uses_the_datasets_namespace(self):
        # A dataset that exists still answers 404 when the LFS batch is sent
        # to /<repo>.git instead of /datasets/<repo>.git; the corpus upload
        # died on exactly that, after the slice had already been built.
        _Handler.lfs_threshold = 0
        self.hub.upload_file("caasiyatnilab/thing", "a.bin", b"abcd",
                             repo_type="dataset")
        batch = [c for c in _Handler.captured if c["path"].endswith("objects/batch")][-1]
        self.assertEqual(batch["path"].lower(),
                         "/datasets/caasiyatnilab/thing.git/info/lfs/objects/batch")

    def test_commit_retries_repo_level_contention(self):
        # The corpus matrix commits seven slices into one dataset repo; the
        # Hub serialises commits per repo, so job 1/4/6 saw 409 "another
        # commit operation is in progress" after their slices were built.
        _Handler.conflicts_left = 2
        hub = HfHub(token=TOKEN, endpoint=self.base, timeout=10,
                    max_retries=4, retry_base_delay=0.01)
        out = hub.upload_file("caasiyatnilab/thing", "a.txt", b"hi")
        self.assertTrue(out.get("success"))
        self.assertEqual(_Handler.conflicts_left, 0)

    def test_contention_eventually_gives_up(self):
        _Handler.conflicts_left = 99
        hub = HfHub(token=TOKEN, endpoint=self.base, timeout=10,
                    max_retries=2, retry_base_delay=0.01)
        with self.assertRaises(HfHubError):
            hub.upload_file("caasiyatnilab/thing", "a.txt", b"hi")

    def test_stale_parent_is_reread_not_replayed(self):
        # A 412 means the branch moved; replaying the same body 412s again,
        # so the retry has to re-read the head and rebuild the header.
        _Handler.stale_left = 2
        hub = HfHub(token=TOKEN, endpoint=self.base, timeout=10,
                    max_retries=4, retry_base_delay=0.01)
        self.assertTrue(hub.upload_file("caasiyatnilab/thing", "a.txt", b"hi")
                        .get("success"))
        commit = [c for c in _Handler.captured if "/commit/" in c["path"]][-1]
        header = json.loads(commit["body"].decode().splitlines()[0])["value"]
        self.assertEqual(header["parentCommit"], _Handler.head)
        self.assertEqual(_Handler.stale_left, 0)

    # ---- parentCommit (P2) ---------------------------------------------

    def test_commit_names_its_parent(self):
        self.hub.upload_file("caasiyatnilab/thing", "a.txt", b"hello")
        commit = [c for c in _Handler.captured if "/commit/" in c["path"]][-1]
        header = json.loads(commit["body"].decode().splitlines()[0])["value"]
        self.assertEqual(header["parentCommit"], PARENT)

    def test_empty_repo_commits_without_a_parent(self):
        _Handler.head = None
        self.hub.upload_file("caasiyatnilab/thing", "a.txt", b"hello")
        commit = [c for c in _Handler.captured if "/commit/" in c["path"]][-1]
        header = json.loads(commit["body"].decode().splitlines()[0])["value"]
        self.assertNotIn("parentCommit", header)


def src_sha(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    unittest.main()
