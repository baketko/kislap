"""Tests for the credential vault: roundtrip, perms, atomic overwrite."""
import os
import stat
import unittest

from kislap.console.vault import Vault
from kislap.testkit import clean_tmp, make_tmp


class TestVault(unittest.TestCase):
    def test_roundtrip_perms_and_status(self):
        tmp = make_tmp()
        try:
            path = os.path.join(tmp, "sub", "vault.json")
            v = Vault(path)
            self.assertEqual(v.names(), [])
            v.set("kaggle", "abc")
            v.set("huggingface", "xyzz")
            self.assertEqual(v.get("kaggle"), "abc")
            self.assertEqual(v.names(), ["huggingface", "kaggle"])
            status = v.status()
            self.assertTrue(status["kaggle"]["present"])
            self.assertEqual(status["kaggle"]["length"], 3)
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
            v.delete("kaggle")
            self.assertIsNone(v.get("kaggle"))
            self.assertEqual(v.names(), ["huggingface"])
            self.assertIsNone(v.get("nope"))
        finally:
            clean_tmp(tmp)

    def test_overwrite(self):
        tmp = make_tmp()
        try:
            v = Vault(os.path.join(tmp, "v.json"))
            v.set("x", "1")
            v.set("x", "22")
            self.assertEqual(v.get("x"), "22")
        finally:
            clean_tmp(tmp)

    def test_status_never_contains_values(self):
        tmp = make_tmp()
        try:
            v = Vault(os.path.join(tmp, "v.json"))
            secret = "super-secret-value"
            v.set("k", secret)
            blob = repr(v.status())
            self.assertNotIn(secret, blob)
        finally:
            clean_tmp(tmp)


class TestVaultPathOverride(unittest.TestCase):
    def test_a_hand_edited_non_string_is_not_a_credential(self):
        import json
        tmp = make_tmp()
        try:
            path = os.path.join(tmp, "v.json")
            v = Vault(path)
            v.set("real", "abc")
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            data["weird"] = {"nested": "object"}
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            self.assertIsNone(v.get("weird"))
            self.assertEqual(v.status()["weird"]["length"], 0)
            self.assertEqual(v.get("real"), "abc")
        finally:
            clean_tmp(tmp)

    def test_env_override(self):
        import importlib
        import os

        from kislap.console import vault as vault_mod

        old = os.environ.get("KISLAP_VAULT")
        os.environ["KISLAP_VAULT"] = "/tmp/kislap-test-vault.json"
        try:
            reloaded = importlib.reload(vault_mod)
            self.assertEqual(reloaded.VAULT_FILE, "/tmp/kislap-test-vault.json")
        finally:
            if old is None:
                os.environ.pop("KISLAP_VAULT", None)
            else:
                os.environ["KISLAP_VAULT"] = old
            importlib.reload(vault_mod)


if __name__ == "__main__":
    unittest.main()
