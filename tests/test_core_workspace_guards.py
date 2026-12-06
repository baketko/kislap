"""The two audit-mandated fixes: line-anchored edits and read-only tests.

The audit named JSON escaping in old_string/new_string as the #1 cause of
tool failure at this scale, and named reward-hacking test edits as the
failure mode of aggressive RL. Both are guards in code, not advice.
"""
import os
import tempfile
import unittest

from kislap.core.tools import ToolRegistry
from kislap.core.workspace import Workspace, WorkspaceError

CODE = ("def add(a, b):\n    return a - b  # BUG\n\n"
        "def sub(a, b):\n    return a + b\n")


class GuardCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name
        with open(os.path.join(self.root, "m.py"), "w", encoding="utf-8") as fh:
            fh.write(CODE)
        self.workspace = Workspace(self.root)
        self.registry = ToolRegistry()
        Workspace(self.root).register(self.registry, write=True, run=True)

    def text_of(self, name="m.py"):
        with open(os.path.join(self.root, name), encoding="utf-8") as fh:
            return fh.read()


class TestLineAnchoredEdit(GuardCase):
    """The mode that removes the escaping problem entirely."""

    def test_a_line_anchor_removes_the_need_to_escape(self):
        result = self.workspace.apply_patch(
            "m.py", [["    return a - b  # BUG", "    return a + b", 2]])
        self.assertTrue(result["changed"])
        self.assertEqual(self.text_of(),
                         "def add(a, b):\n    return a + b\n\n"
                         "def sub(a, b):\n    return a + b\n")

    def test_a_wrong_line_number_says_what_is_there(self):
        with self.assertRaises(WorkspaceError) as caught:
            self.workspace.apply_patch(
                "m.py", [["    return a + b", "    return a * b", 9]])
        self.assertIn("outside the file", str(caught.exception))

    def test_a_line_that_does_not_start_the_block_is_refused(self):
        # Line 3 is blank; the model claimed the block started there.
        with self.assertRaises(WorkspaceError) as caught:
            self.workspace.apply_patch(
                "m.py", [["    return a + b", "    return a * b", 3]])
        self.assertIn("does not start the block", str(caught.exception))

    def test_every_other_line_is_untouched(self):
        self.workspace.apply_patch(
            "m.py", [["    return a - b  # BUG", "    return a + b", 2]])
        self.assertIn("def sub(a, b):\n    return a + b", self.text_of())

    def test_a_non_integer_anchor_is_refused(self):
        with self.assertRaises(WorkspaceError) as caught:
            self.workspace.apply_patch(
                "m.py", [["x", "y", "line-two"]])
        self.assertIn("not an integer", str(caught.exception))

    def test_the_stale_error_points_at_the_anchor_escape_hatch(self):
        # A model whose string is stale must be told the line-anchored mode
        # exists, or the only advice it gets is "read it again" forever.
        with self.assertRaises(WorkspaceError) as caught:
            self.workspace.apply_patch("m.py", [["return a - b  # NOPE", "x"]])
        self.assertIn("anchor the edit by line", str(caught.exception))


class TestReadOnlyTestFiles(GuardCase):
    """Reward hacking, blocked at the write path."""

    def _write(self, name, text):
        with open(os.path.join(self.root, name), "w", encoding="utf-8") as fh:
            fh.write(text)

    def test_a_python_test_file_cannot_be_patched(self):
        self._write("test_thing.py", "def test_a():\n    assert False\n")
        with self.assertRaises(WorkspaceError) as caught:
            self.workspace.apply_patch("test_thing.py", [["assert False", "assert True"]])
        self.assertIn("read-only", str(caught.exception))

    def test_a_pytest_style_test_file_cannot_be_written(self):
        self._write("thing_test.py", "def test_a():\n    pass\n")
        with self.assertRaises(WorkspaceError):
            self.workspace.write("thing_test.py", "def test_a():\n    assert True\n")

    def test_a_ts_test_file_cannot_be_patched(self):
        self._write("app.test.ts", "it('works', () => { expect(1).toBe(2) })\n")
        with self.assertRaises(WorkspaceError):
            self.workspace.apply_patch("app.test.ts", [["toBe(2)", "toBe(1)"]])

    def test_a_spec_file_cannot_be_patched(self):
        self._write("app.spec.js", "expect(1).toBe(2);\n")
        with self.assertRaises(WorkspaceError):
            self.workspace.apply_patch("app.spec.js", [["toBe(2)", "toBe(1)"]])

    def test_conftest_is_locked(self):
        self._write("conftest.py", "x = 1\n")
        with self.assertRaises(WorkspaceError):
            self.workspace.write("conftest.py", "x = 2\n")

    def test_ordinary_code_stays_writable(self):
        # The guard must not become a blanket read-only workspace.
        result = self.workspace.apply_patch("m.py", [["    return a - b  # BUG",
                                                     "    return a + b"]])
        self.assertTrue(result["changed"])


if __name__ == "__main__":
    unittest.main()
