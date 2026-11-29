"""Tests for the protocol fixes from the track-03 audit.

Three findings are closed here, each with the test the audit named:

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
"""
import http.client
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from kislap.train.jobs import bundle_sources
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


class TestSecretSourceScan(unittest.TestCase):
    def test_a_credential_value_is_found(self):
        self.assertIsNotNone(
            secret_source_reason("TOKEN = 'KGAT_abcdefghijklmnopqrstuvwxyz012345'"))

    def test_clean_source_is_clean(self):
        self.assertIsNone(secret_source_reason("x = 1\nprint(x)\n"))


if __name__ == "__main__":
    unittest.main()
