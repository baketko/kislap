"""apply_patch and micro-context reads: the two tools a small model needs most.

A 500M model asked to rewrite a long file regenerates all of it, and every
unregenerated line is a chance to silently change something it did not mean
to. And a model that reads a whole 2,000-line file to change one function
spends its context budget on 1,950 lines it will not touch. These tests pin
both disciplines.
"""
import os
import tempfile
import unittest

from kislap.core.tools import ToolCall, ToolRegistry
from kislap.core.workspace import Workspace, WorkspaceError

BROKEN = "def add(a, b):\n    return a - b\n\ndef sub(a, b):\n    return a + b\n"


class PatchCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name
        with open(os.path.join(self.root, "m.py"), "w", encoding="utf-8") as fh:
            fh.write(BROKEN)
        self.workspace = Workspace(self.root)
        self.registry = ToolRegistry()
        Workspace(self.root).register(self.registry, write=True, run=True)

    def _patch(self, edits, path="m.py"):
        return self.registry.dispatch(ToolCall(
            "apply_patch", {"path": path, "edits": __import__("json").dumps(edits)}))

    def text_of(self):
        with open(os.path.join(self.root, "m.py"), encoding="utf-8") as fh:
            return fh.read()


class TestApplyPatch(PatchCase):
    def test_a_surgical_edit_leaves_the_rest_alone(self):
        result = self._patch([["    return a - b", "    return a + b"]])
        self.assertTrue(result.ok)
        self.assertIn("1 edit", result.content)
        # sub() was already correct and must be unchanged.
        self.assertEqual(self.text_of(),
                         "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a + b\n")

    def test_a_stale_search_is_a_read_error_not_a_guess(self):
        # The single most important behaviour: the model's idea of the file is
        # out of date, so it is told to read again rather than being allowed
        # to guess with a wider string.
        result = self._patch([["    return a * b", "    return a + b"]])
        self.assertFalse(result.ok)
        self.assertIn("no match", result.error)
        self.assertIn("read it again", result.error)
        self.assertEqual(self.text_of(), BROKEN)

    def test_an_ambiguous_search_is_refused(self):
        # Both functions share the line, so a bare match would be a coin flip.
        text = "    return a - b\n    return a - b\n"
        text = "def f():\n    return a - b\n\ndef g():\n    return a - b\n"
        with open(os.path.join(self.root, "two.py"), "w", encoding="utf-8") as fh:
            fh.write(text)
        result = self._patch([["    return a - b", "    return a + b"]], "two.py")
        self.assertFalse(result.ok)
        self.assertIn("matches 2 times", result.error)

    def test_edits_apply_in_order(self):
        result = self._patch([
            ["def add", "def ADD"],
            ["def sub", "def SUB"],
        ])
        self.assertTrue(result.ok)
        self.assertIn("def ADD", self.text_of())
        self.assertIn("def SUB", self.text_of())

    def test_all_or_nothing_per_file(self):
        with self.assertRaises(WorkspaceError):
            self.workspace.apply_patch("m.py", [
                ["def add", "def ADD"],
                ["this text is not in the file", "x"],
            ])
        self.assertEqual(self.text_of(), BROKEN)

    def test_bad_json_is_an_error_not_a_silent_noop(self):
        result = self.registry.dispatch(ToolCall(
            "apply_patch", {"path": "m.py", "edits": "not json"}))
        self.assertFalse(result.ok)
        self.assertIn("not valid JSON", result.error)

    def test_a_patch_that_changes_nothing_says_so(self):
        result = self._patch([["def add", "def add"]])
        self.assertTrue(result.ok)
        self.assertIn("nothing changed", result.content)


class TestMicroContextRead(PatchCase):
    def _write_lines(self, name, count):
        with open(os.path.join(self.root, name), "w", encoding="utf-8") as fh:
            fh.write("".join(f"line {i}\n" for i in range(1, count + 1)))

    def test_an_unqualified_read_is_a_slice_and_says_so(self):
        self._write_lines("big.txt", 500)
        out = self.workspace.read("big.txt")
        self.assertEqual(out.count("line "), 200)
        self.assertIn("showing lines 1-200 of 500", out)
        self.assertIn("offset=200", out)

    def test_offset_and_limit_select_a_precise_window(self):
        self._write_lines("big.txt", 500)
        out = self.workspace.read("big.txt", offset=240, limit=60)
        self.assertIn("line 241", out)
        self.assertIn("line 300", out)
        self.assertNotIn("line 301", out)
        self.assertEqual(out.count("line "), 60)

    def test_limit_zero_means_the_rest_up_to_the_cap(self):
        self._write_lines("big.txt", 50)
        out = self.workspace.read("big.txt", offset=40, limit=0)
        self.assertIn("line 41", out)
        self.assertIn("line 50", out)

    def test_an_offset_past_the_end_is_an_error_with_the_size(self):
        self._write_lines("big.txt", 500)
        out = self.workspace.read("big.txt", offset=999)
        self.assertIn("the file has 500 lines", out)

    def test_the_registry_exposes_the_slice(self):
        self._write_lines("big.txt", 500)
        result = self.registry.dispatch(ToolCall(
            "read_file", {"path": "big.txt", "offset": 100, "limit": 10}))
        self.assertTrue(result.ok)
        self.assertIn("line 101", result.content)
        self.assertIn("line 110", result.content)


if __name__ == "__main__":
    unittest.main()
