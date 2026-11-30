"""Regression tests for the track-07 capability audit (2026-11-30).

The audit's findings were re-verified against the tree; these tests pin the
ones that were **real**:

* **F3** — the *last* malformed tool call was recorded in the trace but not
  in ``result.tool_results``, so a replay of the trace showed an error the
  result list did not.
* **F4** — the compaction cleanup could let a failing ``unlink`` replace the
  original persistence error.
* **F10** — an extra MCP header whose name differs only in case
  (``content-type``) used to survive as a second key, and ``http.client``
  sends both — a duplicate ``Content-Type``, which the spec forbids.

The findings that did **not** hold up are recorded in
``docs/audit/07-capability-layer.md`` §7 with the code that disproves them;
these tests are the code that proves the confirmed ones stay fixed, and the
F5 test proves the memory store survives a corrupt line in the middle.
"""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from kislap.core.compaction import Compactor
from kislap.core.loop import AgentLoop, LoopConfig
from kislap.core.mcp import PROTOCOL_VERSION, StreamableHttpTransport
from kislap.core.memory import MemoryStore
from kislap.core.tools import TOOL_CALL_CLOSE, TOOL_CALL_OPEN, ToolRegistry

BAD_CALL = f"{TOOL_CALL_OPEN}{{not json}}{TOOL_CALL_CLOSE}"


class TestMcpHeaderCollisions(unittest.TestCase):
    """F10: no duplicate Content-Type, whatever the casing of an extra header."""

    def _headers(self, extra):
        transport = StreamableHttpTransport(
            url="http://127.0.0.1:1/mcp", headers=extra
        )
        return transport._headers("tools/list", None)

    def test_the_default_headers_are_exactly_one_content_type(self):
        names = [k.lower() for k in self._headers({})]
        self.assertEqual(names.count("content-type"), 1)

    def test_a_case_variant_content_type_is_refused(self):
        headers = self._headers({"content-type": "text/plain"})
        names = [k.lower() for k in headers]
        self.assertEqual(names.count("content-type"), 1)
        self.assertEqual(headers["Content-Type"], "application/json")

    def test_an_exact_content_type_may_override(self):
        headers = self._headers({"Content-Type": "application/vnd.custom+json"})
        self.assertEqual(headers["Content-Type"], "application/vnd.custom+json")
        self.assertEqual([k.lower() for k in headers].count("content-type"), 1)

    def test_a_case_variant_protocol_version_is_refused(self):
        headers = self._headers({"mcp-protocol-version": "1999-01-01"})
        names = [k.lower() for k in headers]
        self.assertEqual(names.count("mcp-protocol-version"), 1)
        self.assertEqual(headers["MCP-Protocol-Version"], PROTOCOL_VERSION)

    def test_an_unrelated_extra_header_is_kept(self):
        headers = self._headers({"X-Trace-Id": "abc"})
        self.assertEqual(headers["X-Trace-Id"], "abc")

    def test_two_case_variants_inside_the_extras_do_not_both_survive(self):
        headers = self._headers({"X-A": "1", "x-a": "2"})
        self.assertEqual([k.lower() for k in headers].count("x-a"), 1)


class TestLastMalformedErrorIsRecorded(unittest.TestCase):
    """F3: the final malformed call must be in the replayable result list."""

    def test_the_last_malformed_error_is_in_the_tool_results(self):
        registry = ToolRegistry()
        responses = [BAD_CALL] * 3

        def model(_messages):
            return responses.pop(0) if responses else BAD_CALL

        result = AgentLoop(
            registry, model, LoopConfig(max_malformed_calls=1)
        ).run("task")
        self.assertEqual(result.stop_reason, "malformed_tool_call")
        self.assertEqual(result.malformed_calls, 2)
        self.assertEqual(len(result.tool_results), 2)
        self.assertTrue(all(not r.ok for r in result.tool_results))
        # ...and the trace carries it too.
        self.assertTrue(any(e.kind == "error" for e in result.trace))


class TestCompactionCleanupKeepsTheOriginalError(unittest.TestCase):
    """F4: a failed temp-file unlink must not mask the write error."""

    def test_unlink_failure_does_not_mask_the_write_error(self):
        with tempfile.TemporaryDirectory() as directory:
            compactor = Compactor(os.path.join(directory, "state.json"))
            with mock.patch(
                "kislap.core.compaction.os.replace",
                side_effect=OSError("disk full"),
            ), mock.patch(
                "kislap.core.compaction.os.unlink",
                side_effect=OSError("read-only"),
            ):
                with self.assertRaises(OSError) as caught:
                    compactor.save()
        self.assertIn("disk full", str(caught.exception))


class TestMemorySurvivesACorruptMiddleLine(unittest.TestCase):
    """F5 (disproof): a corrupt line in the middle loses nothing after it."""

    def test_entries_after_a_corrupt_line_are_still_loaded(self):
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, "memory.jsonl")
            good = json.dumps({"id": "a", "text": "first entry", "kind": "fact"})
            later = json.dumps({"id": "b", "text": "second entry", "kind": "fact"})
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(good + "\n")
                fh.write("{ this is not json\n")
                fh.write(later + "\n")
            store = MemoryStore(path)
            self.assertEqual(len(store.entries()), 2)
            self.assertEqual({e.id for e in store.entries()}, {"a", "b"})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
