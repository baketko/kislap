"""Tests for the contained workspace tools.

Containment is the security property, so it is tested from the outside: a
path with `..`, an absolute path and a symlink out of the root must all be
refused *before* any bytes are read or written.
"""
import os
import shutil
import tempfile
import unittest

from kislap.core.session import Session
from kislap.core.workspace import Workspace, WorkspaceError, workspace_tools


class WorkspaceCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.outside = tempfile.mkdtemp()
        self.ws = Workspace(self.root)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)
        shutil.rmtree(self.outside, ignore_errors=True)

    def write(self, rel, text, base=None):
        path = os.path.join(base or self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path


class TestContainment(WorkspaceCase):
    def test_a_relative_path_resolves_inside(self):
        self.write("src/app.py", "print('hi')\n")
        self.assertEqual(self.ws.read("src/app.py"), "print('hi')\n")

    def test_parent_traversal_is_refused(self):
        with self.assertRaises(WorkspaceError) as caught:
            self.ws.read("../secret.txt")
        self.assertIn("escapes", str(caught.exception))

    def test_an_absolute_path_is_refused(self):
        with self.assertRaises(WorkspaceError) as caught:
            self.ws.read("/etc/passwd")
        self.assertIn("absolute", str(caught.exception))

    def test_a_symlink_out_of_the_root_is_refused(self):
        target = os.path.join(self.outside, "secret.txt")
        with open(target, "w", encoding="utf-8") as fh:
            fh.write("secret")
        link = os.path.join(self.root, "link.txt")
        try:
            os.symlink(target, link)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available here")
        with self.assertRaises(WorkspaceError):
            self.ws.read("link.txt")

    def test_a_symlinked_directory_out_of_the_root_is_refused(self):
        try:
            os.symlink(self.outside, os.path.join(self.root, "escape"))
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available here")
        with self.assertRaises(WorkspaceError):
            self.ws.write("escape/pwned.txt", "x")
        self.assertFalse(os.path.exists(os.path.join(self.outside, "pwned.txt")))

    def test_a_nul_byte_in_a_path_is_refused(self):
        with self.assertRaises(WorkspaceError):
            self.ws.read("a\x00b")


class TestRead(WorkspaceCase):
    def test_a_missing_file_is_a_clear_error(self):
        with self.assertRaises(WorkspaceError) as caught:
            self.ws.read("nope.txt")
        self.assertIn("no such file", str(caught.exception))

    def test_a_directory_is_not_a_file(self):
        os.makedirs(os.path.join(self.root, "d"))
        with self.assertRaises(WorkspaceError):
            self.ws.read("d")

    def test_binary_is_refused(self):
        with open(os.path.join(self.root, "x.bin"), "wb") as fh:
            fh.write(b"\x00\x01\x02")
        with self.assertRaises(WorkspaceError) as caught:
            self.ws.read("x.bin")
        self.assertIn("binary", str(caught.exception))

    def test_the_size_cap_is_enforced(self):
        ws = Workspace(self.root, max_read_bytes=10)
        self.write("big.txt", "x" * 11)
        with self.assertRaises(WorkspaceError) as caught:
            ws.read("big.txt")
        self.assertIn("read limit", str(caught.exception))

    def test_invalid_utf8_is_refused(self):
        with open(os.path.join(self.root, "latin1.txt"), "wb") as fh:
            fh.write(b"caf\xe9")
        with self.assertRaises(WorkspaceError) as caught:
            self.ws.read("latin1.txt")
        self.assertIn("UTF-8", str(caught.exception))


class TestWrite(WorkspaceCase):
    def test_a_write_is_atomic_and_readable(self):
        os.makedirs(os.path.join(self.root, "notes"))
        count = self.ws.write("notes/todo.md", "one\ntwo\n")
        self.assertEqual(count, 8)
        self.assertEqual(self.ws.read("notes/todo.md"), "one\ntwo\n")
        leftovers = [n for n in os.listdir(os.path.join(self.root, "notes"))
                     if n.startswith(".kislap-write-")]
        self.assertEqual(leftovers, [])

    def test_a_missing_parent_is_an_error_not_a_mkdir(self):
        with self.assertRaises(WorkspaceError) as caught:
            self.ws.write("deep/nested/file.txt", "x")
        self.assertIn("parent", str(caught.exception))

    def test_the_write_cap_is_enforced(self):
        ws = Workspace(self.root, max_write_bytes=4)
        with self.assertRaises(WorkspaceError):
            ws.write("x.txt", "12345")

    def test_non_string_content_is_refused(self):
        with self.assertRaises(WorkspaceError):
            self.ws.write("x.txt", b"bytes")


class TestListAndSearch(WorkspaceCase):
    def test_directories_come_first_with_sizes(self):
        self.write("b.txt", "12345")
        os.makedirs(os.path.join(self.root, "a"))
        listing = self.ws.list(".")
        lines = listing.splitlines()
        self.assertEqual(lines[0], "a/")
        self.assertEqual(lines[1], "b.txt (5 bytes)")

    def test_an_empty_directory_says_so(self):
        self.assertEqual(self.ws.list("."), "(empty directory)")

    def test_search_reports_path_and_line(self):
        self.write("src/app.py", "import os\nprint('needle')\n")
        hits = self.ws.search("needle")
        self.assertIn("src/app.py:2:", hits)
        self.assertIn("print('needle')", hits)

    def test_search_skips_binary_and_skipped_dirs(self):
        self.write("ok.txt", "needle\n")
        with open(os.path.join(self.root, "bin.dat"), "wb") as fh:
            fh.write(b"\x00needle")
        self.write(".git/objects/x", "needle\n")
        hits = self.ws.search("needle")
        self.assertIn("ok.txt:1:", hits)
        self.assertNotIn("bin.dat", hits)
        self.assertNotIn(".git", hits)

    def test_search_hit_cap_is_reported(self):
        self.write("many.txt", "\n".join("needle" for _ in range(10)))
        hits = self.ws.search("needle", max_hits=3)
        self.assertIn("stopped after 3 hits", hits)

    def test_no_match_is_an_answer(self):
        self.assertIn("no matches", self.ws.search("absent"))


class TestRunCommand(WorkspaceCase):
    def test_a_command_runs_in_the_root_and_reports_its_exit(self):
        self.write("ok.py", "print('hello from the workspace')\n")
        out = self.ws.command("python3 ok.py")
        self.assertIn("exit=0", out)
        self.assertIn("hello from the workspace", out)

    def test_a_failing_command_is_reported_not_raised(self):
        self.write("bad.py", "import sys\nsys.exit(3)\n")
        out = self.ws.command("python3 bad.py")
        self.assertIn("exit=3", out)

    def test_a_shell_metacharacter_is_refused(self):
        with self.assertRaises(WorkspaceError) as caught:
            self.ws.command("python3 ok.py | head")
        self.assertIn("no shell", str(caught.exception))

    def test_an_absolute_argument_is_refused(self):
        with self.assertRaises(WorkspaceError) as caught:
            self.ws.command("python3 /etc/passwd")
        self.assertIn("absolute", str(caught.exception))

    def test_a_traversal_argument_is_refused(self):
        with self.assertRaises(WorkspaceError):
            self.ws.command("python3 ../outside.py")

    def test_a_network_binary_is_refused_at_t0(self):
        with self.assertRaises(WorkspaceError) as caught:
            self.ws.command("curl https://example.com")
        self.assertIn("refused", str(caught.exception))

    def test_an_over_long_command_is_refused(self):
        with self.assertRaises(WorkspaceError):
            self.ws.command("x" * 5000)

    def test_the_run_registers_a_named_check(self):
        from kislap.core.verify import Verifier
        verifier = Verifier()
        ws = Workspace(self.root, verifier=verifier)
        self.write("ok.py", "print('ok')\n")
        ws.command("python3 ok.py")
        self.assertEqual(verifier.checks, {"ok.py": True})

    def test_a_failed_run_registers_a_failed_check(self):
        from kislap.core.verify import Verifier
        verifier = Verifier()
        ws = Workspace(self.root, verifier=verifier)
        self.write("bad.py", "import sys\nsys.exit(1)\n")
        ws.command("python3 bad.py")
        self.assertEqual(verifier.checks, {"bad.py": False})

    def test_a_same_size_edit_is_seen_by_the_next_run(self):
        # The regression: Python validates a .pyc by (mtime seconds, size),
        # so a same-size edit in the same second used to be invisible and the
        # agent would see its own fix "fail".
        self.write("m.py", "print('AAA')\n")
        self.assertIn("AAA", self.ws.command("python3 m.py"))
        self.ws.write("m.py", "print('BBB')\n")
        self.assertIn("BBB", self.ws.command("python3 m.py"))


class TestTools(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        with open(os.path.join(self.root, "app.py"), "w", encoding="utf-8") as fh:
            fh.write("def main():\n    return 42\n")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_read_only_registry_has_no_write_tool(self):
        registry = workspace_tools(self.root)
        self.assertIn("read_file", registry.names())
        self.assertNotIn("write_file", registry.names())

    def test_write_tool_is_present_when_opted_in(self):
        registry = workspace_tools(self.root, write=True)
        self.assertIn("write_file", registry.names())

    def test_a_tool_error_is_a_result_not_a_crash(self):
        registry = workspace_tools(self.root)
        result = registry.dispatch(_call("read_file", {"path": "../nope"}))
        self.assertFalse(result.ok)
        self.assertIn("escapes", result.error)

    def test_a_read_through_the_dispatcher(self):
        registry = workspace_tools(self.root)
        result = registry.dispatch(_call("read_file", {"path": "app.py"}))
        self.assertTrue(result.ok, result.error)
        self.assertIn("return 42", result.content)


TOOL_CALL = '<|tool_call|>\n{"tool": "read_file", "args": {"path": "app.py"}}\n<|/tool_call|>'


class TestSessionWithWorkspace(unittest.TestCase):
    """The P7 shape: read a file, then explain it — no real model needed."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        with open(os.path.join(self.root, "app.py"), "w", encoding="utf-8") as fh:
            fh.write("def main():\n    return 42\n")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_a_scripted_model_reads_a_file_and_answers(self):
        replies = [TOOL_CALL, "main returns 42."]
        seen = []

        def model(messages):
            seen.append(messages)
            return replies.pop(0)

        result = Session(model, tools=workspace_tools(self.root)).run(
            "what does main return?")
        self.assertEqual(result.answer, "main returns 42.")
        self.assertEqual(len(result.loop.tool_results), 1)
        self.assertIn("return 42", result.loop.tool_results[0].content)
        self.assertTrue(any(m["role"] == "tool" for m in seen[1]))


def _call(tool, args):
    from kislap.core.tools import ToolCall
    return ToolCall(id="t1", tool=tool, args=args)


if __name__ == "__main__":
    unittest.main()
