"""A contained workspace: the file tools an agent actually needs.

The tool dialect in :mod:`kislap.core.tools` is only useful if the tools
exist. This module is the smallest set that makes a real task possible —
list, read, search, and (opt-in) write — with the containment rules written
down as code rather than assumed:

* **One root.** Every path is relative to it. An absolute path is refused
  instead of silently rebased.
* **Real paths only.** ``..`` and symlinks are resolved before the check, so
  a link inside the workspace cannot point outside it.
* **Bounded.** Reads, writes, directory listings and searches all have a
  byte/entry cap. A 2 GB log is an error with a size in it, not an OOM.
* **Write is opt-in.** ``register(registry, write=False)`` is the default;
  a read-only agent cannot be talked into writing by the model.

Everything is stdlib-only, and the tools return text (what the model reads),
never raise: a missing file is a tool result, not a crashed run.
"""
from __future__ import annotations

import os
import tempfile
from typing import List, Tuple

from .tools import ToolRegistry, ToolSpec

MAX_READ_BYTES = 256 * 1024
MAX_WRITE_BYTES = 256 * 1024
MAX_LIST_ENTRIES = 200
MAX_SEARCH_HITS = 50
MAX_SEARCH_FILES = 2000
SKIP_DIRS = frozenset({".git", "__pycache__", "node_modules", ".venv", "venv"})


class WorkspaceError(ValueError):
    """The request is outside the workspace or over a limit."""


class Workspace:
    """A directory an agent may read (and optionally write)."""

    def __init__(
        self,
        root: str,
        *,
        max_read_bytes: int = MAX_READ_BYTES,
        max_write_bytes: int = MAX_WRITE_BYTES,
    ) -> None:
        root = os.path.realpath(os.path.expanduser(root))
        if not os.path.isdir(root):
            raise WorkspaceError(f"workspace root is not a directory: {root}")
        self.root = root
        self.max_read_bytes = max_read_bytes
        self.max_write_bytes = max_write_bytes

    # -- containment -----------------------------------------------------

    def resolve(self, path: str) -> str:
        """The absolute real path for ``path``, or :class:`WorkspaceError`."""
        if not isinstance(path, str) or not path.strip():
            raise WorkspaceError("a path is required")
        if "\x00" in path:
            raise WorkspaceError("a path cannot contain NUL")
        if os.path.isabs(path):
            raise WorkspaceError(
                f"{path!r} is absolute; workspace paths are relative to the root"
            )
        candidate = os.path.realpath(os.path.join(self.root, path))
        if candidate != self.root:
            try:
                inside = os.path.commonpath([self.root, candidate]) == self.root
            except ValueError:  # different drives on Windows
                inside = False
            if not inside:
                raise WorkspaceError(f"{path!r} escapes the workspace")
        return candidate

    def relative(self, absolute: str) -> str:
        return os.path.relpath(absolute, self.root)

    # -- read ------------------------------------------------------------

    def read(self, path: str) -> str:
        """Read a UTF-8 text file, bounded."""
        target = self.resolve(path)
        if not os.path.exists(target):
            raise WorkspaceError(f"no such file: {path}")
        if os.path.isdir(target):
            raise WorkspaceError(f"{path!r} is a directory; use list_dir")
        size = os.path.getsize(target)
        if size > self.max_read_bytes:
            raise WorkspaceError(
                f"{path!r} is {size} bytes, over the {self.max_read_bytes}-byte read limit"
            )
        with open(target, "rb") as fh:
            raw = fh.read(self.max_read_bytes + 1)
        if b"\x00" in raw:
            raise WorkspaceError(f"{path!r} looks binary (contains NUL bytes)")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            raise WorkspaceError(f"{path!r} is not valid UTF-8") from None

    # -- write -----------------------------------------------------------

    def write(self, path: str, text: str) -> int:
        """Atomically write UTF-8 text; returns the byte count."""
        if not isinstance(text, str):
            raise WorkspaceError("content must be a string")
        target = self.resolve(path)
        if os.path.isdir(target):
            raise WorkspaceError(f"{path!r} is a directory")
        payload = text.encode("utf-8")
        if len(payload) > self.max_write_bytes:
            raise WorkspaceError(
                f"content is {len(payload)} bytes, over the "
                f"{self.max_write_bytes}-byte write limit"
            )
        parent = os.path.dirname(target) or self.root
        if not os.path.isdir(parent):
            raise WorkspaceError(f"the parent directory does not exist: {self.relative(parent)}")
        fd, tmp = tempfile.mkstemp(dir=parent, prefix=".kislap-write-")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return len(payload)

    # -- list ------------------------------------------------------------

    def list(self, path: str = ".") -> str:
        """A directory listing: directories first, then files with sizes."""
        target = self.resolve(path)
        if not os.path.isdir(target):
            raise WorkspaceError(f"{path!r} is not a directory")
        entries: List[Tuple[bool, str]] = []
        with os.scandir(target) as scan:
            for entry in scan:
                try:
                    is_dir = entry.is_dir()
                except OSError:
                    is_dir = False
                entries.append((is_dir, entry.name))
        entries.sort(key=lambda item: (not item[0], item[1].lower()))
        shown = entries[:MAX_LIST_ENTRIES]
        lines = []
        for is_dir, name in shown:
            if is_dir:
                lines.append(f"{name}/")
            else:
                try:
                    size = os.path.getsize(os.path.join(target, name))
                except OSError:
                    size = -1
                lines.append(f"{name} ({size} bytes)" if size >= 0 else name)
        if len(entries) > len(shown):
            lines.append(f"… {len(entries) - len(shown)} more entries")
        return "\n".join(lines) if lines else "(empty directory)"

    # -- search ----------------------------------------------------------

    def search(self, query: str, path: str = ".", *,
               max_hits: int = MAX_SEARCH_HITS) -> str:
        """Literal, case-sensitive search; returns ``path:line: text``."""
        if not isinstance(query, str) or not query:
            raise WorkspaceError("a non-empty query is required")
        start = self.resolve(path)
        if not os.path.isdir(start):
            raise WorkspaceError(f"{path!r} is not a directory")
        hits: List[str] = []
        visited = 0
        for directory, dirnames, filenames in os.walk(start):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for name in sorted(filenames):
                if visited >= MAX_SEARCH_FILES:
                    hits.append(f"… stopped after {MAX_SEARCH_FILES} files")
                    return "\n".join(hits)
                visited += 1
                full = os.path.join(directory, name)
                try:
                    if os.path.getsize(full) > self.max_read_bytes:
                        continue
                    with open(full, "rb") as fh:
                        raw = fh.read()
                except OSError:
                    continue
                if b"\x00" in raw:
                    continue
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                rel = self.relative(full)
                for number, line in enumerate(text.splitlines(), 1):
                    if query in line:
                        hits.append(f"{rel}:{number}: {line.strip()[:200]}")
                        if len(hits) >= max_hits:
                            hits.append(f"… stopped after {max_hits} hits")
                            return "\n".join(hits)
        return "\n".join(hits) if hits else f"no matches for {query!r}"

    # -- tools -----------------------------------------------------------

    def register(self, registry: ToolRegistry, *, write: bool = False) -> ToolRegistry:
        """Add the workspace tools to ``registry``; writing is opt-in."""

        # A WorkspaceError propagates: the dispatcher turns it into an
        # ok=False result the model reads, so a failure is visible to both
        # the model and the harness's own counters.
        def read_file(args):
            return self.read(args["path"])

        def list_dir(args):
            return self.list(args.get("path", "."))

        def search_files(args):
            return self.search(args["query"], args.get("path", "."))

        def write_file(args):
            count = self.write(args["path"], args["content"])
            return f"wrote {count} bytes to {args['path']}"

        registry.register(
            ToolSpec("read_file", "read a UTF-8 text file",
                     (("path", "string", True),)),
            read_file,
        )
        registry.register(
            ToolSpec("list_dir", "list a directory (dirs first)",
                     (("path", "string", False),)),
            list_dir,
        )
        registry.register(
            ToolSpec("search_files", "find a literal string in files",
                     (("query", "string", True), ("path", "string", False))),
            search_files,
        )
        if write:
            registry.register(
                ToolSpec("write_file", "write a UTF-8 text file (atomic)",
                         (("path", "string", True), ("content", "string", True)),
                         dangerous=True),
                write_file,
            )
        return registry


def workspace_tools(root: str, *, write: bool = False) -> ToolRegistry:
    """A registry with just the workspace tools, for one-off use."""
    registry = ToolRegistry()
    return Workspace(root).register(registry, write=write)
