"""Tests for the credential guard that protects pushed kernels and logs."""
import unittest

from kislap.train.secrets import (
    ALLOWED_ENV_KEYS,
    env_keys,
    find_secret_env,
    mask_value,
    secret_key_reason,
    secret_value_reason,
)


class TestSecretValueDetection(unittest.TestCase):
    def test_known_credential_shapes(self):
        cases = [
            ("KGAT_" + "a" * 32, "kaggle token"),
            ("hf_" + "b" * 34, "huggingface token"),
            ("nvapi-" + "c" * 40, "nvidia nim key"),
            ("sk-" + "d" * 40, "openai-style key"),
            ("AKIA" + "E" * 16, "aws access key id"),
            ("ghp_" + "e" * 36, "github token"),
            ("-----BEGIN RSA PRIVATE KEY-----", "private key block"),
        ]
        for value, expected in cases:
            self.assertEqual(secret_value_reason(value), expected, value[:12])

    def test_benign_values_are_not_flagged(self):
        for value in (
            "20000000",
            "bpe32k,bpe48k",
            "https://huggingface.co/Caasiyatnilab/kislap-tokenizers/resolve/main/bpe32k.json",
            "/kaggle/input/kislap-pilot-data",
            "pilot",
        ):
            self.assertIsNone(secret_value_reason(value), value)


class TestSecretKeyDetection(unittest.TestCase):
    def test_credential_names_are_flagged(self):
        for key in ("NIM_API_KEY", "HF_TOKEN", "MY_SECRET", "DB_PASSWORD", "APIKEY", "KAGGLE_CREDENTIAL"):
            self.assertIsNotNone(secret_key_reason(key), key)

    def test_our_pipeline_variables_are_allowed(self):
        for key in ALLOWED_ENV_KEYS:
            self.assertIsNone(secret_key_reason(key), key)

    def test_lookalike_names_are_not_flagged(self):
        # "TOKENIZER" must not trip the TOKEN suffix rule.
        for key in ("KISLAP_TOKENIZERS", "KISLAP_TOKENIZER_URL", "KISLAP_TARGET_TOKENS"):
            self.assertIsNone(secret_key_reason(key), key)


class TestFindSecretEnv(unittest.TestCase):
    def test_finds_by_name_and_by_value(self):
        items = [
            "KISLAP_STEPS=300",
            "NIM_API_KEY=whatever",
            "INNOCENT=KGAT_" + "z" * 32,
        ]
        found = find_secret_env(items)
        self.assertEqual([k for k, _ in found], ["NIM_API_KEY", "INNOCENT"])

    def test_clean_env_is_empty(self):
        self.assertEqual(
            find_secret_env(
                [
                    "KISLAP_TOKENIZERS=bpe32k,bpe48k",
                    "KISLAP_CORPUS_MB=700",
                    "KISLAP_CONFIG_JSON={\"dim\": 512}",
                ]
            ),
            [],
        )


class TestSafePrinting(unittest.TestCase):
    def test_mask_never_reveals_content(self):
        secret = "KGAT_" + "q" * 32
        masked = mask_value(secret)
        self.assertNotIn(secret, masked)
        self.assertNotIn("q" * 8, masked)
        self.assertIn(str(len(secret)), masked)

    def test_env_keys_drops_values(self):
        self.assertEqual(env_keys(["A=1", "B=x=y"]), ["A", "B"])


if __name__ == "__main__":
    unittest.main()
