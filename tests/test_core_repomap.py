"""The repo map: inspecting a codebase without reading all of it."""
import os
import tempfile
import unittest

from kislap.core.repomap import build_repo_map, register_repo_map_tools
from kislap.core.tools import ToolCall, ToolRegistry

FILES = {
    "mathutil.py": "def add(a, b):\n    return a - b\n\ndef sub(a, b):\n    return a + b\n",
    "test_mathutil.py": (
        "import unittest\nfrom mathutil import add, sub\n\n"
        "class TestMath(unittest.TestCase):\n"
        "    def test_adds(self):\n        self.assertEqual(add(2, 3), 5)\n"
    ),
    "notes.txt": "not code, so it gets no symbols\n",
}


class RepoMapCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = os.path.join(self.tmp.name, "project")
        os.makedirs(self.root)
        for name, text in FILES.items():
            with open(os.path.join(self.root, name), "w", encoding="utf-8") as fh:
                fh.write(text)
        self.map = build_repo_map(self.root)
        self.registry = ToolRegistry()
        register_repo_map_tools(self.registry, self.map)


class TestBuild(RepoMapCase):
    def test_it_indexes_definitions(self):
        self.assertIn("add", [s.name for s in self.map.symbols])
        self.assertIn("sub", [s.name for s in self.map.symbols])
        self.assertIn("TestMath", [s.name for s in self.map.symbols])

    def test_it_records_the_file_and_line(self):
        symbol = next(s for s in self.map.symbols if s.name == "add")
        self.assertEqual(symbol.file, "mathutil.py")
        self.assertEqual(symbol.kind, "function")
        self.assertEqual(symbol.line, 1)

    def test_text_files_are_not_code(self):
        self.assertNotIn("notes.txt", self.map.files)

    def test_a_syntax_error_does_not_blind_the_map(self):
        with open(os.path.join(self.root, "broken.py"), "w", encoding="utf-8") as fh:
            fh.write("def (:\n  this is not python\n")
        fresh = build_repo_map(self.root)
        self.assertIn("add", [s.name for s in fresh.symbols])
        self.assertIn("broken.py", fresh.files)


class TestQuery(RepoMapCase):
    def test_define_answers_where(self):
        self.assertEqual([s.file for s in self.map.define("add")], ["mathutil.py"])

    def test_references_answers_who(self):
        # mathutil.py defines add (so it references nothing), and the test
        # imports it. The self-file is excluded because a definition is not a
        # use.
        self.assertEqual(self.map.references("add"), ["test_mathutil.py"])

    def test_files_with_finds_by_fragment(self):
        # Only symbol *names* are searched: TestMath matches "math", and
        # add/sub in mathutil.py do not. The file name is not the index.
        self.assertEqual(self.map.files_with("math"), ["test_mathutil.py"])
        self.assertEqual(self.map.files_with("add"), ["mathutil.py"])
        self.assertEqual(self.map.files_with("zzz"), [])

    def test_prompt_block_is_bounded(self):
        block = self.map.prompt_block()
        self.assertIn("mathutil.py", block)
        self.assertIn("Code map", block)


class TestTools(RepoMapCase):
    def test_code_map_returns_the_block(self):
        result = self.registry.dispatch(ToolCall("code_map", {}))
        self.assertTrue(result.ok)
        self.assertIn("mathutil.py", result.content)

    def test_find_symbol_names_the_file_and_the_callers(self):
        result = self.registry.dispatch(ToolCall("find_symbol", {"name": "add"}))
        self.assertTrue(result.ok)
        self.assertIn("mathutil.py", result.content)
        self.assertIn("test_mathutil.py", result.content)

    def test_an_unknown_symbol_is_said_plainly(self):
        result = self.registry.dispatch(ToolCall("find_symbol", {"name": "zzz"}))
        self.assertTrue(result.ok)
        self.assertIn("no symbol named", result.content)

    def test_read_only(self):
        # A map is consulted, never written: nothing here can mutate the tree.
        self.assertEqual(sorted(self.registry.names()),
                         ["code_map", "find_symbol"])


if __name__ == "__main__":
    unittest.main()
