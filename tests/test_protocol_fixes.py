"""Tests for the protocol fixes from the track-03 audit.

Five findings are closed here, each with the test the audit named:

* **P10** — an ``http.client.IncompleteRead`` on an *API* response escaped
  the retry path (``IncompleteRead`` is an ``HTTPException``, not an
  ``OSError``), so a truncated status response failed immediately instead
  of being retried.
* **P3** — ``/api/v1/kernels/output`` is paginated; the client read one
  page and ignored ``nextPageToken``, so a multi-file kernel silently lost
  every file after the first page.
* **P8** — ``bundle_sources`` accepted any path (including one outside the
  repository) and embedded it verbatim into pushed kernel source, with no
  credential scan.
* **P9** — the kernel push was retried like a read. A push creates a
  version, so a failure that the server may have acted on is now raised.
* **P11** — a pushed kernel carried no version or manifest hash, so a
  published checkpoint could not be traced to the source that made it.
"""
import http.client
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from kislap.train.jobs import (
    MANIFEST_END,
    bundle_sha,
    bundle_sources,
    verify_bundle,
)
from kislap.train.kaggle_api import KaggleApi, KaggleApiError
from kislap.train.secrets import secret_source_reason


class _Response:
    """A minimal stand-in for an HTTP response."""

    def __init__(self, body, headers=None, status=200):
        self._body = body
        self.headers = headers or {}
        self.status = status

    def read(self, *args):
        if args:
            return self._body[: args[0]]
        return self._body

    def getcode(self):
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestP10IncompleteReadIsTransient(unittest.TestCase):
    """P10: a truncated API response must be retried, not raised."""

    def test_incomplete_read_on_an_api_response_is_retried(self):
        api = KaggleApi(token="x", max_retries=3, retry_base_delay=0.01)
        calls = {"n": 0}

        def fake_urlopen(req, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise http.client.IncompleteRead(b'{"partial"', 12)
            return _Response(json.dumps({"status": "complete"}).encode())

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            result = api.kernel_status("owner", "slug")
        self.assertEqual(result["status"], "complete")
        self.assertEqual(calls["n"], 2)

    def test_an_incomplete_read_that_never_recovers_is_reported(self):
        api = KaggleApi(token="x", max_retries=2, retry_base_delay=0.01)

        def fake_urlopen(req, timeout=None):
            raise http.client.IncompleteRead(b"short", 99)

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(KaggleApiError) as ctx:
                api.kernel_status("owner", "slug")
        self.assertIn("unreachable", str(ctx.exception))


class TestP3OutputPagination(unittest.TestCase):
    """P3: the output listing is paginated and every page must be read."""

    def _api_with_pages(self, pages):
        api = KaggleApi(token="x", max_retries=1)
        seen_tokens = []

        def fake_request(method, path, **kwargs):
            params = kwargs.get("params") or {}
            token = params.get("pageToken")
            seen_tokens.append(token)
            return pages[token or ""]

        api._request = fake_request  # type: ignore[assignment]
        return api, seen_tokens

    def test_next_page_token_is_followed(self):
        api, tokens = self._api_with_pages({
            "": {"files": [{"fileName": "a.txt", "url": "u1"}],
                 "nextPageToken": "page2"},
            "page2": {"files": [{"fileName": "b.txt", "url": "u2"}]},
        })
        response = api.kernel_output("owner", "slug")
        self.assertEqual(tokens, [None, "page2"])
        names = [f["fileName"] for f in response["files"]]
        self.assertEqual(names, ["a.txt", "b.txt"])

    def test_a_single_page_stops_after_one_request(self):
        api, tokens = self._api_with_pages({
            "": {"files": [{"fileName": "a.txt", "url": "u1"}]},
        })
        api.kernel_output("owner", "slug")
        self.assertEqual(tokens, [None])

    def test_a_file_entry_without_a_url_is_an_error(self):
        # The /kernels/files shape (name, no url) must not be silently
        # skipped: it means the response is not what we think it is.
        api, _ = self._api_with_pages({
            "": {"files": [{"name": "a.txt"}]},
        })
        with self.assertRaises(KaggleApiError) as ctx:
            api.kernel_output("owner", "slug")
        self.assertIn("file entry", str(ctx.exception))

    def test_download_output_downloads_every_page(self):
        api, _ = self._api_with_pages({
            "": {"files": [{"fileName": "a.txt", "url": "u1"}],
                 "nextPageToken": "page2"},
            "page2": {"files": [{"fileName": "b.txt", "url": "u2"}]},
        })
        downloaded = []

        def fake_download(url, path):
            downloaded.append(url)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(url)

        api._download_file = fake_download  # type: ignore[assignment]
        tmp = tempfile.mkdtemp()
        try:
            written = api.download_output("owner", "slug", tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(downloaded, ["u1", "u2"])
        self.assertEqual(len(written), 2)


class TestP8BundleContainment(unittest.TestCase):
    """P8: only repository files may be bundled, and never with a secret."""

    def setUp(self):
        self.repo = tempfile.mkdtemp()
        self.outside = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.repo, "kislap", "train"), exist_ok=True)
        self.module = os.path.join(self.repo, "kislap", "train", "mod.py")
        with open(self.module, "w", encoding="utf-8") as fh:
            fh.write("VALUE = 1\n")

    def tearDown(self):
        shutil.rmtree(self.repo, ignore_errors=True)
        shutil.rmtree(self.outside, ignore_errors=True)

    def test_a_relative_path_inside_the_repo_is_accepted(self):
        source = bundle_sources("print('hi')", ["kislap/train/mod.py"], root=self.repo)
        self.assertIn("VALUE = 1", source)

    def test_an_absolute_path_outside_the_repo_is_refused(self):
        outside_file = os.path.join(self.outside, "secret.py")
        with open(outside_file, "w", encoding="utf-8") as fh:
            fh.write("TOKEN = 'nope'\n")
        with self.assertRaises(ValueError) as ctx:
            bundle_sources("print('hi')", [outside_file], root=self.repo)
        self.assertIn("outside the repository", str(ctx.exception))

    def test_a_parent_escape_is_refused(self):
        with self.assertRaises(ValueError):
            bundle_sources("print('hi')", ["../escape.py"], root=self.repo)

    def test_a_bundled_source_containing_a_credential_is_refused(self):
        with open(self.module, "w", encoding="utf-8") as fh:
            fh.write("KAGGLE_TOKEN = 'KGAT_abcdefghijklmnopqrstuvwxyz012345'\n")
        with self.assertRaises(ValueError) as ctx:
            bundle_sources("print('hi')", ["kislap/train/mod.py"], root=self.repo)
        message = str(ctx.exception)
        self.assertIn("credential", message)
        self.assertNotIn("KGAT_abcdefghijklmnopqrstuvwxyz012345", message)

    def test_the_main_code_containing_a_credential_is_refused(self):
        with self.assertRaises(ValueError):
            bundle_sources("TOKEN = 'hf_abcdefghijklmnopqrstuvwxyz012345'\n",
                           ["kislap/train/mod.py"], root=self.repo)

    def test_the_secret_value_is_never_in_the_error_message(self):
        with open(self.module, "w", encoding="utf-8") as fh:
            fh.write("KEY = 'nvapi-abcdefghijklmnopqrstuvwxyz012345'\n")
        try:
            bundle_sources("print('hi')", ["kislap/train/mod.py"], root=self.repo)
        except ValueError as e:
            self.assertNotIn("nvapi-", str(e))
        else:
            self.fail("expected a refusal")


class TestP11BundleProvenance(unittest.TestCase):
    """P11: a checkpoint must be traceable to the source that produced it."""

    def setUp(self):
        self.repo = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.repo, "kislap", "train"), exist_ok=True)
        with open(os.path.join(self.repo, "kislap", "train", "mod.py"),
                  "w", encoding="utf-8") as fh:
            fh.write("VALUE = 1\n")

    def tearDown(self):
        shutil.rmtree(self.repo, ignore_errors=True)

    def _bundle(self, main="print('hi')"):
        return bundle_sources(main, ["kislap/train/mod.py"], root=self.repo)

    def test_a_bundle_starts_with_a_manifest(self):
        code = self._bundle()
        self.assertTrue(code.startswith("# --- kislap bundle manifest ---"))
        self.assertIn(MANIFEST_END, code)

    def test_the_recorded_digest_verifies(self):
        code = self._bundle()
        self.assertEqual(len(bundle_sha(code)), 64)
        self.assertTrue(verify_bundle(code))

    def test_a_changed_module_breaks_the_digest(self):
        code = self._bundle()
        tampered = code.replace("VALUE = 1", "VALUE = 2")
        self.assertNotEqual(tampered, code)
        self.assertFalse(verify_bundle(tampered))

    def test_a_changed_main_breaks_the_digest(self):
        code = self._bundle("print('hi')")
        self.assertFalse(verify_bundle(code.replace("print('hi')", "print('bye')")))

    def test_a_source_without_a_manifest_is_not_verified(self):
        self.assertFalse(verify_bundle("print('hi')\n"))
        with self.assertRaises(ValueError):
            bundle_sha("print('hi')\n")

    def test_the_digest_is_exported_to_the_kernel_process(self):
        # The trainer reads these to stamp the checkpoint; Kaggle's push body
        # has no field for them, so the source is the only carrier.
        code = self._bundle()
        self.assertIn("KISLAP_BUNDLE_SHA", code)
        self.assertIn("KISLAP_BUNDLE_VERSION", code)

    def test_the_digest_is_stable_across_calls(self):
        self.assertEqual(bundle_sha(self._bundle()), bundle_sha(self._bundle()))


class TestP9PushIsNotRetriedBlindly(unittest.TestCase):
    """P9: a push creates a version, so an ambiguous failure must be raised.

    The distinction the client makes is "was the request ever written":
    a refused connection can be retried safely, a timeout after the body was
    sent cannot.
    """

    def test_a_sent_failure_is_not_retried(self):
        api = KaggleApi(token="x", max_retries=3, retry_base_delay=0.01)
        calls = {"n": 0}

        def fake_urlopen(req, timeout=None):
            calls["n"] += 1
            raise ConnectionResetError("reset after send")

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(KaggleApiError) as ctx:
                api.push_kernel({"id": "o/k", "title": "abcde"}, "print(1)")
        self.assertEqual(calls["n"], 1)
        self.assertIn("not idempotent", str(ctx.exception))

    def test_a_never_sent_failure_is_retried(self):
        api = KaggleApi(token="x", max_retries=3, retry_base_delay=0.01)
        calls = {"n": 0}

        def fake_urlopen(req, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ConnectionRefusedError("refused")
            return _Response(b"{}")

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            api.push_kernel({"id": "o/k", "title": "abcde"}, "print(1)")
        self.assertEqual(calls["n"], 2)

    def test_a_get_is_still_retried_after_a_sent_failure(self):
        # Reads have no server-side effect, so the old behaviour stays.
        api = KaggleApi(token="x", max_retries=3, retry_base_delay=0.01)
        calls = {"n": 0}

        def fake_urlopen(req, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ConnectionResetError("reset")
            return _Response(json.dumps({"status": "complete"}).encode())

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            result = api.kernel_status("owner", "slug")
        self.assertEqual(result["status"], "complete")
        self.assertEqual(calls["n"], 2)


class TestSecretSourceScan(unittest.TestCase):
    def test_a_credential_value_is_found(self):
        self.assertIsNotNone(
            secret_source_reason("TOKEN = 'KGAT_abcdefghijklmnopqrstuvwxyz012345'"))

    def test_clean_source_is_clean(self):
        self.assertIsNone(secret_source_reason("x = 1\nprint(x)\n"))

    def test_a_public_digest_is_not_a_credential(self):
        # The tokenizer's sha256 is already in the repo (the parity fixture
        # records it). It must not stop the config module from being bundled
        # into a pushed kernel — but only because the name says "digest"
        # *and* the value is exactly a hex digest.
        self.assertIsNone(secret_source_reason(
            'TOKENIZER_SHA256 = "5e8267ac007fd2d42e502a2e719bea2e9c0019d'
            '50dbcdfa3b919689e2da7bdf2"'))

    def test_an_opaque_token_is_still_refused(self):
        # The digest exemption is narrow: the same value under a plain
        # credential name is still refused.
        self.assertIsNotNone(secret_source_reason(
            'HF_TOKEN = "5e8267ac007fd2d42e502a2e719bea2e9c0019d'
            '50dbcdfa3b919689e2da7bdf2"'))

    def test_a_digest_name_does_not_excuse_a_credential_shape(self):
        # A real credential value is caught by the value-shape patterns
        # before the digest rule is reached.
        self.assertIsNotNone(secret_source_reason(
            'TOKENIZER_SHA256 = "hf_abcdefghijklmnopqrstuvwxyz012345"'))


if __name__ == "__main__":
    unittest.main()
