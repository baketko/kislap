"""Tests for the dataset source audit (stdlib, injected fetcher)."""
import json
import unittest

from kislap.data.audit import (
    CANDIDATES,
    human_bytes,
    parse_size,
    render_markdown,
    run_audit,
)


class TestParseSize(unittest.TestCase):
    def test_splits_with_config_filter(self):
        payload = {
            "size": {
                "splits": [
                    {"config": "fil", "num_rows": 100, "num_bytes_parquet_files": 1000},
                    {"config": "eng", "num_rows": 999, "num_bytes_parquet_files": 9999},
                ]
            }
        }
        got = parse_size(payload, "fil")
        self.assertTrue(got["matched"])
        self.assertEqual(got["rows"], 100)
        self.assertEqual(got["bytes"], 1000)

    def test_splits_sum_without_config(self):
        payload = {
            "size": {
                "splits": [
                    {"config": "a", "num_rows": 1, "num_bytes_original_files": 10},
                    {"config": "b", "num_rows": 2, "num_bytes_parquet_files": 20},
                ]
            }
        }
        got = parse_size(payload, None)
        self.assertEqual(got["rows"], 3)
        self.assertEqual(got["bytes"], 30)

    def test_no_splits_top_level(self):
        payload = {"size": {"num_rows": 5, "num_bytes_parquet_files": 50}}
        got = parse_size(payload, None)
        self.assertTrue(got["matched"])
        self.assertEqual(got["rows"], 5)

    def test_config_not_found(self):
        payload = {
            "size": {"splits": [{"config": "x", "num_rows": 1, "num_bytes_parquet_files": 1}]}
        }
        got = parse_size(payload, "fil")
        self.assertFalse(got["matched"])


class TestHumanBytes(unittest.TestCase):
    def test_units(self):
        self.assertEqual(human_bytes(0), "—")
        self.assertEqual(human_bytes(None), "—")
        self.assertEqual(human_bytes(512), "512 B")
        self.assertEqual(human_bytes(2048), "2.0 KB")
        self.assertTrue(human_bytes(5 * 1024 ** 3).endswith("GB"))


class TestRunAudit(unittest.TestCase):
    def test_run_audit_with_injected_fetch(self):
        def fake_fetch(url, timeout=30.0):
            if "CulturaX" in url:
                return json.dumps(
                    {
                        "size": {
                            "config": "fil",
                            "splits": [
                                {
                                    "config": "fil",
                                    "num_rows": 5_000_000,
                                    "num_bytes_parquet_files": 10 * 1024 ** 3,
                                }
                            ],
                        }
                    }
                )
            if "fineweb-2" in url:
                return json.dumps({"error": "config not found", "size": {"splits": []}})
            raise RuntimeError("no network in tests")

        results = run_audit(fetch=fake_fetch)
        by_ds = {r["dataset"]: r for r in results}
        self.assertTrue(by_ds["uonlp/CulturaX"]["ok"])
        self.assertEqual(by_ds["uonlp/CulturaX"]["rows"], 5_000_000)
        self.assertFalse(by_ds["HuggingFaceFW/fineweb-2"]["ok"])
        self.assertFalse(by_ds["codeparrot/codeparrot-clean"]["ok"])
        self.assertEqual(len(results), len(CANDIDATES))

    def test_render_markdown(self):
        rows = [
            {
                "group": "filipino",
                "dataset": "uonlp/CulturaX",
                "config": "fil",
                "rows": 1234,
                "bytes": 2048,
                "ok": True,
                "error": None,
            },
            {
                "group": "code",
                "dataset": "x/y",
                "config": "default",
                "rows": 0,
                "bytes": 0,
                "ok": False,
                "error": "ValueError: nope",
            },
        ]
        md = render_markdown(rows)
        self.assertIn("| group | dataset | config | rows | size | status |", md)
        self.assertIn("`uonlp/CulturaX`", md)
        self.assertIn("1,234", md)
        self.assertIn("2.0 KB", md)
        self.assertIn("error: ValueError: nope", md)


if __name__ == "__main__":
    unittest.main()
