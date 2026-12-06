"""The sealed box GitHub accepts, proven by opening it again.

A wrong seal is invisible: GitHub stores whatever 32-bit-looking string it is
given, and the workflow fails much later with "bad credentials" that points at
the token rather than at the sealing. So the test seals with a throwaway
keypair and opens the result with the matching secret key — the same operation
GitHub performs — instead of only checking that a string came back.

libsodium is optional on this machine (`pkg install libsodium`); without it the
tests skip rather than fail, because the script's error path is the honest
fallback.
"""
import base64
import unittest

from kislap.train import gh_secret


@unittest.skipUnless(gh_secret.available(), "libsodium is not installed")
class TestSeal(unittest.TestCase):
    def setUp(self):
        self.pk, self.sk = gh_secret.keypair_for_tests()

    def test_round_trip_recovers_the_value(self):
        for value in ("hf_abc123", "x" * 4096, "may másà ang wika ✓", ""):
            with self.subTest(length=len(value)):
                sealed = gh_secret.seal(self.pk, value)
                self.assertEqual(
                    gh_secret.decrypt_for_tests(sealed, self.pk, self.sk),
                    value.encode("utf-8"),
                )

    def test_the_box_is_exactly_the_seal_overhead_longer(self):
        value = "a" * 100
        sealed = base64.b64decode(gh_secret.seal(self.pk, value))
        self.assertEqual(len(sealed), len(value.encode()) + 48)
        # ... and the 48 is the library's own number, not ours.
        self.assertEqual(gh_secret.libsodium().crypto_box_sealbytes(), 48)

    def test_two_seals_of_one_value_differ(self):
        # Each seal uses a fresh ephemeral key; equal ciphertexts would mean
        # the ephemeral key is being reused.
        self.assertNotEqual(gh_secret.seal(self.pk, "same"),
                            gh_secret.seal(self.pk, "same"))

    def test_a_wrong_public_key_is_refused(self):
        with self.assertRaises(gh_secret.SealError):
            gh_secret.seal(base64.b64encode(b"short").decode(), "v")

    def test_non_base64_is_refused(self):
        with self.assertRaises(gh_secret.SealError):
            gh_secret.seal("not base64 !!", "v")

    def test_a_wrong_secret_key_cannot_open(self):
        other_pk, other_sk = gh_secret.keypair_for_tests()
        sealed = gh_secret.seal(self.pk, "v")
        with self.assertRaises(gh_secret.SealError):
            gh_secret.decrypt_for_tests(sealed, other_pk, other_sk)


if __name__ == "__main__":
    unittest.main()
