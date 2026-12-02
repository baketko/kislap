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
import shlex
import tempfile
from typing import Any, List, Optional, Sequence, Tuple

from .tools import ToolRegistry, ToolSpec

MAX_READ_BYTES = 256 * 1024
MAX_WRITE_BYTES = 256 * 1024
MAX_LIST_ENTRIES = 200
MAX_SEARCH_HITS = 50
MAX_SEARCH_FILES = 2000
MAX_COMMAND_CHARS = 2000
SKIP_DIRS = frozenset({".git", "__pycache__", "node_modules", ".venv", "venv"})

#: Characters that only mean something to a shell. They are refused rather
#: than passed through, because a model that writes `a | b` expects a pipe and
#: would silently get the literal text `|` as an argument.
SHELL_METACHARACTERS = frozenset("|&;<>`$*?[]{}()~!\n\r")


class WorkspaceError(ValueError):
    """The request is outside the workspace or over a limit."""


INTERPRETERS = frozenset({"python", "python3", "node", "bash", "sh", "ruby", "perl"})


def _check_name(argv: Sequence[str]) -> str:
    """The citable name of a command, e.g. ``unittest test_mathutil``.

    The interpreter and flags are dropped so a claim can name the thing that
    ran ("the suite passes [unittest test_mathutil]") rather than the
    invocation ("python3 -m unittest test_mathutil").
    """
    tail: Sequence[str] = argv
    if tail and os.path.basename(tail[0]) in INTERPRETERS:
        tail = tail[1:]
    if "-m" in tail:
        tail = tail[list(tail).index("-m") + 1:]
    parts = [part for part in tail if not part.startswith("-")]
    return " ".join(parts[:3])


def _format_run(argv: Sequence[str], run) -> str:
    """Render a sandboxed run the way a model needs to read it."""
    head = (f"$ {' '.join(argv)}\n"
            f"exit={run.returncode} tier={run.policy.name} "
            f"{run.result.duration_s:.2f}s")
    if run.result.timed_out:
        head += " TIMEOUT"
    parts = [head]
    if run.stdout.strip():
        parts.append("--- stdout ---\n" + run.stdout.rstrip())
    if run.stderr.strip():
        parts.append("--- stderr ---\n" + run.stderr.rstrip())
    if not run.stdout.strip() and not run.stderr.strip():
        parts.append("(no output)")
    return "\n".join(parts)


class Workspace:
    """A directory an agent may read (and optionally write)."""

    def __init__(
        self,
        root: str,
        *,
        max_read_bytes: int = MAX_READ_BYTES,
        max_write_bytes: int = MAX_WRITE_BYTES,
        verifier: Optional[Any] = None,
    ) -> None:
        root = os.path.realpath(os.path.expanduser(root))
        if not os.path.isdir(root):
            raise WorkspaceError(f"workspace root is not a directory: {root}")
        self.root = root
        self.max_read_bytes = max_read_bytes
        self.max_write_bytes = max_write_bytes
        #: When set, every command run registers a named check, so a claim
        #: can cite the run that proves it. This is what makes Verified Mode
        #: work on *actions*, not just on retrieved text.
        self.verifier = verifier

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
        if self.verifier is not None:
            # The run produced this file. A later claim that names it can be
            # checked against what actually happened, not against the model's
            # memory of what it thinks it did.
            self.verifier.add_artifact(self.relative(target))
        self._invalidate_bytecode(target)
        return len(payload)

    @staticmethod
    def _invalidate_bytecode(target: str) -> None:
        """Drop cached ``.pyc`` files for a source file that was just rewritten.

        Python validates a cached module by ``(source mtime in seconds, source
        size)``. An edit that keeps the size and lands in the same second as
        the previous import is therefore **invisible**: the next run executes
        the old code and reports the old failure. That is a "my fix did not
        take" bug for an agent, and it is exactly the case here (a one-line
        change is usually the same length). Removing the stale cache is the
        only correct response.
        """
        directory = os.path.dirname(target) or "."
        base = os.path.basename(target)
        stem, dot, ext = base.rpartition(".")
        if not stem or ext != "py":
            return
        cache = os.path.join(directory, "__pycache__")
        try:
            names = os.listdir(cache)
        except OSError:
            return
        prefix = stem + "."
        for name in names:
            if name.startswith(prefix) and name.endswith(".pyc"):
                try:
                    os.unlink(os.path.join(cache, name))
                except OSError:
                    pass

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
                        # bounded even if the file grew after the size check
                        # (TOCTOU): read one extra byte and refuse the file
                        raw = fh.read(self.max_read_bytes + 1)
                    if len(raw) > self.max_read_bytes:
                        continue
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

    # -- run -------------------------------------------------------------

    def command(self, line: str, *, timeout: float = 20.0,
                tier: str = "T0") -> str:
        """Run one command in the workspace root, sandboxed.

        What this **is**: no shell (so no pipes, redirects or globbing), a
        scrubbed environment, a wall-clock timeout, CPU and file-size
        rlimits, bounded output, and a working directory inside the root.
        What this is **not**: a privilege boundary. A process the user could
        have started can still do what that user can do; the sandbox limits
        the blast radius of a runaway command, not the command's authority.
        """
        if not isinstance(line, str) or not line.strip():
            raise WorkspaceError("a command is required")
        if len(line) > MAX_COMMAND_CHARS:
            raise WorkspaceError(
                f"the command is {len(line)} chars, over the "
                f"{MAX_COMMAND_CHARS}-char limit"
            )
        bad = sorted({ch for ch in line if ch in SHELL_METACHARACTERS})
        if bad:
            raise WorkspaceError(
                "no shell here: " + " ".join(repr(c) for c in bad)
                + " would be passed as literal text; run one command per call"
            )
        try:
            argv = shlex.split(line)
        except ValueError as e:
            raise WorkspaceError(f"cannot parse the command: {e}") from None
        if not argv:
            raise WorkspaceError("a command is required")
        for arg in argv[1:]:
            if os.path.isabs(arg):
                raise WorkspaceError(
                    f"{arg!r} is an absolute path; use a path inside the workspace"
                )
            if ".." in arg.split(os.sep):
                raise WorkspaceError(f"{arg!r} walks outside the workspace")

        from kislap.sandbox.tiers import PolicyError, resolve_tier, run_in_tier

        try:
            policy = resolve_tier(tier)
        except PolicyError as e:
            raise WorkspaceError(str(e)) from None
        run = run_in_tier(argv, policy, cwd=self.root, timeout=timeout)
        if run.denied:
            raise WorkspaceError(f"refused by tier {tier}: {run.reason}")
        if self.verifier is not None:
            self.verifier.add_check(_check_name(argv), run.returncode == 0)
        return _format_run(argv, run)

    # -- tools -----------------------------------------------------------

    def register(self, registry: ToolRegistry, *, write: bool = False,
                 run: bool = False) -> ToolRegistry:
        """Add the workspace tools to ``registry``; writing and running are opt-in."""

        def read_file(args):
            return self.read(args["path"])

        def list_dir(args):
            return self.list(args.get("path", "."))

        def search_files(args):
            return self.search(args["query"], args.get("path", "."))

        def write_file(args):
            count = self.write(args["path"], args["content"])
            return f"wrote {count} bytes to {args['path']}"

        def run_command(args):
            return self.command(args["command"])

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
        if run:
            registry.register(
                ToolSpec("run_command",
                         "run one command (no shell) in the workspace root, "
                         "sandboxed with a timeout and no network",
                         (("command", "string", True),),
                         dangerous=True),
                run_command,
            )
        return registry


def workspace_tools(root: str, *, write: bool = False, run: bool = False,
                    verifier: Optional[Any] = None) -> ToolRegistry:
    """A registry with just the workspace tools, for one-off use."""
    registry = ToolRegistry()
    return Workspace(root, verifier=verifier).register(
        registry, write=write, run=run)
