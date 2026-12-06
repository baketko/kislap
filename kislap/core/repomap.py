"""A code map: the symbols a workspace defines, without reading every file.

Long-horizon coding breaks a small model in a specific way: the *codebase* is
bigger than its context. Ask it to edit one function across a 50-file project
and it either reads files it does not need (burning context) or guesses the
call site (and is wrong).

A repo-map answers "what is here and what does it call" in a few hundred
tokens, so the model reads the one function it needs instead of the tree.

What it is
----------
A **symbol index** built with Python's own ``ast`` module: for every source
file, the names it defines (functions, classes, module-level assignments) and
the names it references. It is deliberately *not* an embeddings index — it is
exact, it needs no model and no vectors, and it is computable on the phone
with the stdlib.

What it is honest about
-----------------------
It is a *name* index, not a semantic one. It will tell you that ``add`` is
defined in ``mathutil.py`` and referenced in ``test_mathutil.py``; it will not
tell you what ``add`` means. A model that wants more must still read.
"""
from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

#: Extensions indexed as code. Text files are not code and get no symbols.
CODE_SUFFIXES = (".py", ".js", ".ts", ".go", ".rs", ".java", ".rb", ".sh")

#: Symbols a project defines but nobody should look for.
SKIP_NAMES = frozenset({"__init__", "__main__", "__name__", "__file__",
                        "__doc__", "__all__", "__version__"})

#: Caps. A repo map is context budget, so it is bounded like everything else.
MAX_FILES = 500
MAX_SYMBOLS_PER_FILE = 200
MAX_MAP_CHARS = 24_000


@dataclass
class Symbol:
    """One definition: where it is, and what it references."""

    name: str
    kind: str            # "function" | "class" | "assignment"
    file: str            # root-relative
    line: int
    references: Tuple[str, ...] = ()

    def to_json(self) -> dict:
        return {"name": self.name, "kind": self.kind, "file": self.file,
                "line": self.line, "references": list(self.references)}


@dataclass
class RepoMap:
    """The symbol index for one directory tree."""

    root: str = ""
    files: List[str] = field(default_factory=list)
    symbols: List[Symbol] = field(default_factory=list)
    truncated: bool = False

    # -- querying ---------------------------------------------------------

    def define(self, name: str) -> List[Symbol]:
        """Every place ``name`` is defined."""
        return [s for s in self.symbols if s.name == name]

    def references(self, name: str) -> List[str]:
        """Files that reference ``name`` (deduplicated, sorted)."""
        out = {s.file for s in self.symbols if name in s.references}
        return sorted(out)

    def files_with(self, fragment: str) -> List[str]:
        """Files whose symbol names contain ``fragment`` (case-insensitive)."""
        needle = (fragment or "").lower()
        return sorted({s.file for s in self.symbols if needle in s.name.lower()})

    def prompt_block(self, max_chars: int = MAX_MAP_CHARS) -> str:
        """The compact form for a system prompt — one line per file.

        Not the whole index: the top symbols of the files that fit, which is
        what a model needs to decide what to read.
        """
        if not self.symbols:
            return ""
        by_file: Dict[str, List[Symbol]] = {}
        for symbol in self.symbols:
            by_file.setdefault(symbol.file, []).append(symbol)
        lines: List[str] = []
        total = 0
        for path in sorted(by_file):
            names = [s.name for s in sorted(by_file[path], key=lambda s: s.line)
                     if s.name not in SKIP_NAMES][:MAX_SYMBOLS_PER_FILE]
            if not names:
                continue
            line = f"- {path}: {', '.join(names)}"
            if total + len(line) > max_chars:
                self.truncated = True
                break
            lines.append(line)
            total += len(line)
        header = (f"Code map ({len(by_file)} files, {len(self.symbols)} symbols"
                  + ", truncated):" if self.truncated else
                  f"Code map ({len(by_file)} files, {len(self.symbols)} symbols):")
        return header + "\n" + "\n".join(lines)


def _references(node: ast.AST) -> Tuple[str, ...]:
    """Names this node's subtree loads."""
    names: List[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
            names.append(child.id)
        elif isinstance(child, ast.Attribute):
            names.append(child.attr)
    return tuple(sorted(set(names)))


def _symbol_from_node(node: ast.AST, path: str) -> Optional[Symbol]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return Symbol(node.name, "function", path, node.lineno, _references(node))
    if isinstance(node, ast.ClassDef):
        return Symbol(node.name, "class", path, node.lineno, _references(node))
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name) and not target.id.startswith("_"):
                return Symbol(target.id, "assignment", path, node.lineno)
    return None


def build_repo_map(root: str,
                   suffixes: Sequence[str] = CODE_SUFFIXES) -> RepoMap:
    """Index ``root``. Unparseable files are skipped silently, never fatal:
    a syntax error in one file must not blind the map to the other fifty."""
    root = os.path.abspath(root)
    result = RepoMap(root=root)
    if not os.path.isdir(root):
        return result
    count = 0
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in {"__pycache__", ".git",
                                                      "node_modules", ".venv",
                                                      "venv"})
        for name in sorted(files):
            if not name.endswith(tuple(suffixes)):
                continue
            path = os.path.join(current, name)
            relative = os.path.relpath(path, root)
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as fh:
                    source = fh.read()
            except OSError:
                continue
            count += 1
            if count > MAX_FILES:
                result.truncated = True
                continue
            result.files.append(relative)
            try:
                tree = ast.parse(source, filename=path)
            except (SyntaxError, ValueError, RecursionError):
                continue  # a file we cannot read is a file we cannot index
            for node in tree.body:
                symbol = _symbol_from_node(node, relative)
                if symbol is not None and symbol.name not in SKIP_NAMES:
                    result.symbols.append(symbol)
    return result


def register_repo_map_tools(registry, repo: RepoMap, verifier=None) -> None:
    """Register the two tools that let a *model* use the map.

    ``code_map`` is the compact block (what to read); ``find_symbol`` answers
    one question exactly (where is it defined, who references it). Both are
    read-only, which is the point: a map is something to consult, not change.

    The optional ``verifier`` records that the map was **actually
    consulted**: a trajectory that claims to have used the repo map but
    never called it has no evidence of that, and the SFT quality bar
    refuses a claim it cannot check (audit 14).
    """
    from .tools import ToolSpec

    def code_map(args: Dict[str, object]) -> str:
        block = repo.prompt_block()
        if verifier is not None:
            verifier.add_check("repo-map consulted", bool(block))
        return block or "no code symbols found"

    def find_symbol(args: Dict[str, object]) -> str:
        name = str(args["name"]).strip()
        if not name:
            return "a symbol name is required"
        definitions = repo.define(name)
        users = repo.references(name)
        if verifier is not None:
            verifier.add_check(f"repo-map resolved {name!r}",
                               bool(definitions or users))
        if not definitions and not users:
            return f"no symbol named {name!r} in the code map"
        lines = [f"{name!r} defined in "
                 + (", ".join(f"{s.file}:{s.line}" for s in definitions) or "nowhere")]
        if users:
            lines.append("referenced by: " + ", ".join(users))
        return "\n".join(lines)

    registry.register(
        ToolSpec("code_map", "the symbols this codebase defines, per file "
                  "(read-only)",
                 ()),
        code_map,
    )
    registry.register(
        ToolSpec("find_symbol", "where a name is defined and which files "
                  "reference it",
                 (("name", "string", True),)),
        find_symbol,
    )


if __name__ == "__main__":  # a smoke check on the repo itself
    import json

    mapping = build_repo_map(os.path.join(os.path.dirname(__file__), ".."))
    print(json.dumps({
        "files": len(mapping.files),
        "symbols": len(mapping.symbols),
        "sample": [s.to_json() for s in mapping.symbols[:4]],
        "ToolRegistry defined in": [s.file for s in mapping.define("ToolRegistry")],
        "who references Session": mapping.references("Session")[:5],
    }, indent=2))