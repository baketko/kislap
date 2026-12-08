"""How a Kaggle kernel gets the Hub token without a UI visit.

**Why this file exists.** The corpus lives in a private dataset owned by the
same account, and checkpoint resume needs write access to a private model
repo. Both need a Hub token *inside* the kernel. Kaggle's supported route is
a UI secret, but the REST API has no way to attach one (``/api/v1/secrets``
answers 404, verified 2026-12-08), so an account driven from a phone had no
automated route and every GPU run died at the fetch.

The route now is a *private* relay kernel whose only output is
``hf_token.txt``, attached to the trainer as a ``kernel_source``. Its source
is retrievable only by the owning account, so the value is not published.
These tests pin the resolution order and that the value never reaches a log
line or a pushed kernel's source.
"""
import importlib.util
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PILOT = ROOT / "kislap" / "train" / "kernels" / "pilot_train" / "train_pilot.py"
SMOKE = ROOT / "kislap" / "train" / "kernels" / "smoke" / "smoke.py"
MAKEFILE = ROOT / "Makefile"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


pilot = _load(PILOT, "train_pilot_relay")
smoke = _load(SMOKE, "kislap_smoke_relay")


class TokenSourceTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self._env = dict(os.environ)
        for key in ("HF_TOKEN", "KISLAP_HF_TOKEN_FILE"):
            os.environ.pop(key, None)
        self._secrets = sys.modules.pop("kaggle_secrets", None)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)
        if self._secrets is not None:
            sys.modules["kaggle_secrets"] = self._secrets
        else:
            sys.modules.pop("kaggle_secrets", None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write_relay(self, slug="kislap-secret-relay", value="hf_testvalue123"):
        directory = os.path.join(self.tmp, slug)
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "hf_token.txt"), "w",
                  encoding="utf-8") as fh:
            fh.write(value + "\n")
        return directory, value

    def fake_kaggle_secret(self, value):
        module = type(sys)("kaggle_secrets")

        class UserSecretsClient:
            def get_secret(self, name):
                assert name == "HF_TOKEN", name
                return value

        module.UserSecretsClient = UserSecretsClient
        sys.modules["kaggle_secrets"] = module


class TestResolutionOrder(TokenSourceTestCase):
    def test_env_wins(self):
        self.write_relay()
        os.environ["HF_TOKEN"] = "hf_env"
        self.assertEqual(pilot._hf_token_with_source(), ("hf_env", "env"))

    def test_secret_beats_the_relay_mount(self):
        self.write_relay()
        self.fake_kaggle_secret("hf_secret")
        self.assertEqual(pilot._hf_token_with_source(), ("hf_secret", "secret"))

    def test_relay_is_the_fallback(self):
        directory, value = self.write_relay()
        os.environ["KISLAP_HF_TOKEN_FILE"] = os.path.join(directory, "hf_token.txt")
        self.assertEqual(pilot._hf_token_with_source(), (value, "relay"))

    def test_nothing_available_is_not_an_error(self):
        os.environ["KISLAP_HF_TOKEN_FILE"] = os.path.join(self.tmp, "missing")
        sys.modules.pop("kaggle_secrets", None)
        self.assertEqual(pilot._hf_token_with_source(), (None, "none"))


class TestRelayMount(TokenSourceTestCase):
    def test_explicit_path_is_honoured(self):
        directory, value = self.write_relay()
        os.environ["KISLAP_HF_TOKEN_FILE"] = os.path.join(directory, "hf_token.txt")
        self.assertEqual(pilot._token_from_relay(roots=()), value)

    def test_any_attached_kernel_slug_is_searched(self):
        _, value = self.write_relay(slug="some-other-kernel")
        self.assertEqual(pilot._token_from_relay(roots=(self.tmp,)), value)

    def test_whitespace_is_trimmed(self):
        directory, value = self.write_relay(value="hf_padded")
        os.environ["KISLAP_HF_TOKEN_FILE"] = os.path.join(directory, "hf_token.txt")
        self.assertEqual(pilot._token_from_relay(roots=()), value)

    def test_empty_file_is_not_a_token(self):
        directory, _ = self.write_relay(value="")
        os.environ["KISLAP_HF_TOKEN_FILE"] = os.path.join(directory, "hf_token.txt")
        self.assertIsNone(pilot._token_from_relay(roots=()))

    def test_missing_file_is_none_not_an_exception(self):
        os.environ["KISLAP_HF_TOKEN_FILE"] = os.path.join(self.tmp, "nope.txt")
        self.assertIsNone(pilot._token_from_relay(roots=()))

    def test_unrelated_files_are_ignored(self):
        os.makedirs(os.path.join(self.tmp, "dataset"), exist_ok=True)
        with open(os.path.join(self.tmp, "dataset", "data.bin"), "wb") as fh:
            fh.write(b"\x00")
        self.assertIsNone(pilot._token_from_relay(roots=(self.tmp,)))


class TestSmokeReportsTheSource(TokenSourceTestCase):
    def test_env_source_is_named(self):
        os.environ["HF_TOKEN"] = "hf_env_token_value"
        status = smoke.hf_token_status(roots=(self.tmp,))
        self.assertIn("via=env", status)
        self.assertNotIn("hf_env_token_value", status)

    def test_relay_source_is_named_by_slug(self):
        self.write_relay(slug="kislap-secret-relay")
        status = smoke.hf_token_status(roots=(self.tmp,))
        self.assertIn("via=relay:kislap-secret-relay", status)
        self.assertNotIn("hf_testvalue123", status)

    def test_absent_says_absent(self):
        sys.modules.pop("kaggle_secrets", None)
        self.assertTrue(smoke.hf_token_status(roots=(self.tmp,)).startswith("absent"))


class TestNothingIsPublished(unittest.TestCase):
    def test_makefile_attaches_the_relay_by_name_only(self):
        text = MAKEFILE.read_text(encoding="utf-8")
        self.assertIn("--kernel-source $(SECRET_KERNEL)", text)
        self.assertIn("SECRET_KERNEL ?=", text)
        self.assertNotRegex(text, r"hf_[A-Za-z0-9]{20,}")

    def test_kernel_sources_carry_no_token(self):
        for path in (PILOT, SMOKE):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("hf_bwL", text, path.name)

    def test_the_resolved_token_is_never_printed(self):
        for line in PILOT.read_text(encoding="utf-8").splitlines():
            if "print(" in line and "hf_token" in line:
                self.assertNotIn(", hf_token,", line, line)


if __name__ == "__main__":
    unittest.main()
