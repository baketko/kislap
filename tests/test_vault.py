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


if __name__ == "__main__":
    unittest.main()
