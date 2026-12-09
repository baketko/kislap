"""Tests for kislap/train/ckpt_hub.py — checkpoint ⇄ Hub.

No HTTP here (the wire format is pinned in tests/test_hf_hub.py): the fake hub
records what the module asked for. What matters is the failure policy, because
getting it wrong is silent and expensive:

* a repo with no checkpoint is a **first session**, not an error;
* a failed download of an *existing* checkpoint must not be mistaken for a
  first session (that would retrain 11 hours from step 0);
* a checkpoint that does not match its sidecar digest must never be resumed
  from;
* the upload is one commit whose sidecar describes the bytes that were sent.
"""
import json
import os
import unittest

from kislap.testkit import clean_tmp, make_tmp
from kislap.train.ckpt_hub import NoCheckpoint, ensure_repo, restore, upload
from kislap.train.hf_hub import HfHubError, sha256_file


class _FakeHub:
    """A Hub that holds files in a dict, keyed by repo path."""

    def __init__(self):
        self.files = {}
        self.commits = []
        self.downloads = []

    def download_path(self, repo, path_in_repo, local_path, **kwargs):
        if path_in_repo not in self.files:
            raise HfHubError(f"HTTP 404 for {repo}/{path_in_repo}: not found")
        data = self.files[path_in_repo]
        want = kwargs.get("sha256")
        got = sha256_file_bytes(data)
        if want and want != got:
            raise HfHubError(f"{repo}/{path_in_repo}: sha256 mismatch")
        self.downloads.append(path_in_repo)
        with open(local_path, "wb") as fh:
            fh.write(data)
        return {"path": local_path, "bytes": len(data), "sha256": got}

    def upload_paths(self, repo, items, **kwargs):
        paths = []
        for local, path_in_repo in items:
            with open(local, "rb") as fh:
                self.files[path_in_repo] = fh.read()
            paths.append(path_in_repo)
        self.commits.append({"paths": paths, "kwargs": kwargs})
        return {"success": True}


def sha256_file_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _state(name, data, step):
    return json.dumps({
        "step": step, "tokens": step * 1024, "bytes": len(data),
        "sha256": sha256_file_bytes(data), "filename": name,
    }).encode()


class TestRestore(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tmp()
        self.hub = _FakeHub()

    def tearDown(self):
        clean_tmp(self.tmp)

    def test_a_repo_with_no_checkpoint_is_a_first_session(self):
        with self.assertRaises(NoCheckpoint):
            restore(self.hub, "o/n", self.tmp, log=lambda *_: None)
        self.assertEqual(os.listdir(self.tmp), [])

    def test_it_downloads_the_checkpoint_and_verifies_the_digest(self):
        data = b"weights" * 100
        self.hub.files["latest.pt"] = data
        self.hub.files["latest.json"] = _state("latest.pt", data, 700)
        out = restore(self.hub, "o/n", self.tmp, log=lambda *_: None)
        self.assertFalse(out["skipped"])
        self.assertEqual(out["step"], 700)
        with open(os.path.join(self.tmp, "latest.pt"), "rb") as fh:
            self.assertEqual(fh.read(), data)

    def test_a_verified_local_checkpoint_is_not_downloaded_again(self):
        # A resumed *session* re-runs the kernel and finds the file it just
        # downloaded; re-fetching 500 MB there is pure waste.
        data = b"weights" * 100
        self.hub.files["latest.pt"] = data
        self.hub.files["latest.json"] = _state("latest.pt", data, 700)
        with open(os.path.join(self.tmp, "latest.pt"), "wb") as fh:
            fh.write(data)
        out = restore(self.hub, "o/n", self.tmp, log=lambda *_: None)
        self.assertTrue(out["skipped"])
        self.assertEqual(self.hub.downloads, ["latest.json"])

    def test_a_corrupt_local_checkpoint_is_replaced(self):
        data = b"weights" * 100
        self.hub.files["latest.pt"] = data
        self.hub.files["latest.json"] = _state("latest.pt", data, 700)
        with open(os.path.join(self.tmp, "latest.pt"), "wb") as fh:
            fh.write(b"truncated")
        out = restore(self.hub, "o/n", self.tmp, log=lambda *_: None)
        self.assertFalse(out["skipped"])
        self.assertIn("latest.pt", self.hub.downloads)

    def test_a_failed_download_does_not_look_like_a_first_session(self):
        # The sidecar exists but the payload is gone: that is a broken repo,
        # and it must raise, not return "start from scratch".
        data = b"weights" * 100
        self.hub.files["latest.json"] = _state("latest.pt", data, 700)
        with self.assertRaises(HfHubError) as ctx:
            restore(self.hub, "o/n", self.tmp, log=lambda *_: None)
        self.assertNotIsInstance(ctx.exception, NoCheckpoint)

    def test_unreadable_state_is_fatal(self):
        self.hub.files["latest.json"] = b"{not json"
        with self.assertRaises(HfHubError):
            restore(self.hub, "o/n", self.tmp, log=lambda *_: None)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "latest.json")))

    def test_state_without_a_digest_is_fatal(self):
        self.hub.files["latest.json"] = b'{"step": 5}'
        with self.assertRaises(HfHubError):
            restore(self.hub, "o/n", self.tmp, log=lambda *_: None)


class TestUpload(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tmp()
        self.hub = _FakeHub()

    def tearDown(self):
        clean_tmp(self.tmp)

    def test_a_missing_checkpoint_is_an_error(self):
        with self.assertRaises(HfHubError):
            upload(self.hub, "o/n", self.tmp, step=1, tokens=2,
                   log=lambda *_: None)

    def test_one_commit_with_the_sidecar_last(self):
        data = b"weights" * 100
        path = os.path.join(self.tmp, "latest.pt")
        with open(path, "wb") as fh:
            fh.write(data)
        out = upload(self.hub, "o/n", self.tmp, step=900, tokens=9000,
                     log=lambda *_: None)
        self.assertEqual(len(self.hub.commits), 1)
        self.assertEqual(self.hub.commits[0]["paths"], ["latest.pt", "latest.json"])
        self.assertEqual(out["sha256"], sha256_file_bytes(data))
        self.assertEqual(out["bytes"], len(data))
        state = json.loads(self.hub.files["latest.json"])
        self.assertEqual(state["step"], 900)
        self.assertEqual(state["sha256"], sha256_file_bytes(data))
        self.assertIn("saved_at", state)

    def test_a_round_trip_restores_the_same_step(self):
        data = b"weights" * 100
        with open(os.path.join(self.tmp, "latest.pt"), "wb") as fh:
            fh.write(data)
        upload(self.hub, "o/n", self.tmp, step=1200, tokens=78000000,
               log=lambda *_: None)
        other = make_tmp()
        try:
            out = restore(self.hub, "o/n", other, log=lambda *_: None)
            self.assertEqual(out["step"], 1200)
            self.assertEqual(sha256_file(os.path.join(other, "latest.pt"))[0],
                             sha256_file_bytes(data))
        finally:
            clean_tmp(other)


class _NoRepoYet(_FakeHub):
    """A Hub where the checkpoint repo has to be created first.

    This is what the real API does when the repo does not exist: every
    upload answers 404 until ``create_repo`` has been called.
    """

    def __init__(self, auth_error=None):
        super().__init__()
        self.created = []
        self.calls = 0
        self.auth_error = auth_error

    def upload_paths(self, repo, items, **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise HfHubError(self.auth_error or
                             'HTTP 404 {"error":"Repository not found"}')
        return super().upload_paths(repo, items, **kwargs)

    def create_repo(self, repo, repo_type="model", private=True):
        self.created.append((repo, repo_type, private))
        return {"created": True}


class TestMissingRepo(unittest.TestCase):
    """The first real session died here *after* training: 404 on publish."""

    def setUp(self):
        self.tmp = make_tmp()
        with open(os.path.join(self.tmp, "latest.pt"), "wb") as fh:
            fh.write(b"weights" * 100)

    def tearDown(self):
        clean_tmp(self.tmp)

    def test_the_repo_is_created_on_404_and_the_commit_is_retried(self):
        hub = _NoRepoYet()
        out = upload(hub, "o/new", self.tmp, step=6, tokens=393216,
                     log=lambda *_: None)
        self.assertEqual(hub.created, [("o/new", "model", True)])
        self.assertEqual(hub.calls, 2)
        self.assertEqual(len(hub.commits), 1)  # one commit, not two
        self.assertEqual(hub.commits[0]["paths"], ["latest.pt", "latest.json"])
        self.assertEqual(out["step"], 6)

    def test_an_auth_error_does_not_create_a_repo(self):
        hub = _NoRepoYet(auth_error="HTTP 401 invalid token")
        with self.assertRaises(HfHubError):
            upload(hub, "o/new", self.tmp, step=1, tokens=2, log=lambda *_: None)
        self.assertEqual(hub.created, [])
        self.assertEqual(hub.calls, 1)

    def test_ensure_repo_is_the_pre_flight_call(self):
        hub = _NoRepoYet()
        ensure_repo(hub, "o/new", log=lambda *_: None)
        self.assertEqual(hub.created, [("o/new", "model", True)])


if __name__ == "__main__":
    unittest.main()
