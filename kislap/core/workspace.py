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

import json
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
#: How many lines an unqualified read_file returns. Micro-context: a model
#: that wants more must ask, which is what keeps a long-horizon task inside
#: a phone's context budget.
DEFAULT_READ_LINES = 200
MAX_PATCH_EDITS = 16
#: Files the harness refuses to let a model modify. An RL agent that can
#: delete or weaken a test to make a run pass is reward hacking, not
#: debugging -- the audit's exact failure mode. A verifier's verdict must not
#: be editable by the thing it judges.
READONLY_SUFFIXES = (".test.ts", ".test.js", ".spec.ts", ".spec.js",
                     "_test.py", "test_.py", "conftest.py")
MAX_PATCH_BLOCK = 32 * 1024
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

    def read(self, path: str, offset: int = 0, limit: int = 0) -> str:
        """Read a UTF-8 text file, bounded — and by default *a slice* of it.

        ``offset``/``limit`` are **line** numbers, 1-based, not bytes. A model
        reading a 2,000-line file to change one function does not need the
        other 1,950 lines in its context: on a phone those lines are RAM,
        prefill time, and attention it will waste re-reading them every turn.
        Micro-context is the discipline that makes a 500M model usable on a
        long-horizon task, and the harness enforces it by making the *default*
        a slice (the first ``DEFAULT_READ_LINES``) rather than the whole file.

        ``limit=0`` means "rest of file, up to the cap", so a caller that
        genuinely wants more asks for it.
        """
        target = self.resolve(path)
        if not os.path.exists(target):
            raise WorkspaceError(f"no such file: {path}")
        if os.path.isdir(target):
            raise WorkspaceError(f"{path!r} is a directory; use list_dir")
        if self.verifier is not None:
            # The run **saw** this file. A later claim that names it is
            # checkable against what the run actually read, not against the
            # model's memory of what it thinks it did — the same rule the
            # write path follows, applied to the read path (audit 14).
            self.verifier.add_artifact(self.relative(target))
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
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise WorkspaceError(f"{path!r} is not valid UTF-8") from None

        lines = text.splitlines(keepends=True)
        if offset < 0 or limit < 0:
            raise WorkspaceError("offset and limit must be >= 0")
        if offset >= len(lines):
            return (f"[{path}: offset {offset} is past the end — the file has "
                    f"{len(lines)} lines]")
        chosen = lines[offset:]
        if limit:
            chosen = chosen[:limit]
        elif offset == 0:
            # No slice requested at all: honour it, but only up to the
            # micro-context default, so an unqualified read cannot dump a
            # whole repository into the context by accident.
            chosen = chosen[:DEFAULT_READ_LINES]
        body = "".join(chosen)
        shown = offset + len(chosen)
        if offset or shown < len(lines):
            body += (f"\n[{path}: showing lines {offset + 1}-{shown} of "
                     f"{len(lines)} — read more with offset={shown}]")
        return body

    # -- write -----------------------------------------------------------

    @staticmethod
    def _apply_at_line(text: str, search: str, replace: str,
                       anchor: str, index: int) -> tuple:
        """Replace the block starting at ``anchor`` (a 1-based line number).

        The line number is a *claim the model makes about the file it read*,
        so it is verified rather than trusted: the line at that position must
        contain the search text (or be the start of it), otherwise the edit is
        refused with what is actually there. A model that guessed the line
        number is told so, exactly as a model that guessed the string is.
        """
        lines = text.splitlines(keepends=True)
        try:
            start = int(str(anchor).strip())
        except ValueError:
            raise WorkspaceError(
                f"edit {index}: the line anchor {anchor!r} is not an integer; "
                "give the 1-based line the block starts on") from None
        if start < 1 or start > len(lines):
            raise WorkspaceError(
                f"edit {index}: line {start} is outside the file (1..{len(lines)})")
        block, width = search, None
        # The block may span several lines; the search string's newline count
        # says how many, and the model does not have to count them.
        wanted = search.count("\n") + 1
        for width in range(wanted, min(len(lines) - start + 2, wanted + 1)):
            candidate = "".join(lines[start - 1:start - 1 + width]).rstrip("\n")
            if candidate.startswith(block.split("\n")[0]):
                break
        else:
            width = wanted
        actual = "".join(lines[start - 1:start - 1 + width])
        if block.split("\n")[0].strip() not in actual:
            raise WorkspaceError(
                f"edit {index}: line {start} does not start the block you "
                f"described. Found:\n{actual.rstrip()[:200]!r}\n"
                "The file changed since it was read — read it again.")
        tail = lines[start - 1 + width:]
        new_lines = (replace if replace.endswith("\n") else replace + "\n")
        return "".join(lines[:start - 1]) + new_lines + "".join(tail), 1

    def _require_mutable(self, path: str) -> None:
        """Refuse to modify a file the verifier depends on.

        A test file is the evidence a run is measured against. An agent that
        can edit it can make any run pass, which is reward hacking rather
        than problem solving -- the audit's named failure mode for aggressive
        RL on small models. The guard is on the *path*, so it holds for every
        write path (write_file, apply_patch), not one of them.

        The match is by *convention*, not by suffix, because the conventions
        differ by language: pytest uses ``test_*.py`` and ``*_test.py``, JS/TS
        uses ``*.test.ts`` / ``*.spec.ts``. A pure ``endswith`` misses
        ``test_m.py`` entirely, which is the case that matters.
        """
        name = os.path.basename(path or "")
        if not name:
            return
        locked = (
            name in ("conftest.py", "pytest.ini", "tox.ini", "jest.config.js")
            or name.startswith("test_")
            or name.endswith("_test.py")
            or name.endswith(READONLY_SUFFIXES)
        )
        if locked:
            raise WorkspaceError(
                f"{name!r} is a test/verification file and is read-only to the "
                "model: weakening a test to make it pass is not a fix. Change "
                "the code under test instead.")

    def apply_patch(self, path: str, edits: Sequence[Sequence[str]]) -> dict:
        """Apply ordered ``(search, replace)`` edits; return what happened.

        This is the tool the "smart small agent" loop needs, and the reason
        is measured rather than stylistic: a small model asked to rewrite a
        500-line file regenerates the whole thing, and every unregenerated
        line is a chance to silently change something it did not mean to.
        A surgical edit touches only the lines the model actually decided to
        change, so the failure surface is the size of the intent.

        Rules that keep it honest:

        * **Every edit must match exactly once.** Zero matches means the
          model's idea of the file is stale — that is a *read* error, and the
          fix is to read again, not to guess harder. More than one match
          means the edit is ambiguous, and applying it to the first hit would
          be a coin flip.
        * **Edits apply in order**, so a later edit sees the result of an
          earlier one and cannot silently revert it.
        * **All-or-nothing per file.** If any edit fails the file is left
          untouched, so a partially-applied patch cannot be mistaken for a
          complete one.
        """
        if not isinstance(edits, (list, tuple)) or not edits:
            raise WorkspaceError("a patch needs a non-empty list of "
                                 "[search, replace] pairs")
        if len(edits) > MAX_PATCH_EDITS:
            raise WorkspaceError(
                f"{len(edits)} edits is over the {MAX_PATCH_EDITS}-edit limit; "
                "split the patch")
        self._require_mutable(path)
        target = self.resolve(path)
        if os.path.isdir(target):
            raise WorkspaceError(f"{path!r} is a directory")
        if not os.path.exists(target):
            raise WorkspaceError(f"no such file: {self.relative(target)}")

        with open(target, "r", encoding="utf-8", errors="replace") as fh:
            original = fh.read()

        text = original
        applied = 0
        for index, pair in enumerate(edits):
            if not isinstance(pair, (list, tuple)) or len(pair) not in (2, 3):
                raise WorkspaceError(
                    f"edit {index} must be [search, replace] or "
                    "[search, replace, line], got {type(pair).__name__}")
            search, replace = str(pair[0]), str(pair[1])
            if not search:
                raise WorkspaceError(f"edit {index} has an empty search string")
            if len(search) > MAX_PATCH_BLOCK or len(replace) > MAX_PATCH_BLOCK:
                raise WorkspaceError(
                    f"edit {index} is over the {MAX_PATCH_BLOCK}-byte block limit")
            if len(pair) == 3:
                # Line-anchored: the model names the line the block starts on
                # instead of reproducing the text. This is the mode a small
                # model should prefer, because it removes the #1 cause of tool
                # failure -- reproducing old_string/new_string exactly, with
                # every quote and newline escaped correctly.
                anchor = str(pair[2])
                text, applied = self._apply_at_line(
                    text, search, replace, anchor, index)
                continue
            hits = text.count(search)
            if hits == 0:
                raise WorkspaceError(
                    f"edit {index} found no match for:\n{search[:200]!r}\n"
                    "The file may have changed since it was read — read it again, "
                    "or anchor the edit by line: [\"old\", \"new\", 14].")
            if hits > 1:
                raise WorkspaceError(
                    f"edit {index} matches {hits} times; widen the search "
                    "string so it is unique, or anchor it by line.")
            text = text.replace(search, replace, 1)
            applied += 1

        if text == original:
            return {"applied": 0, "changed": False, "bytes": len(original.encode("utf-8"))}

        with open(target, "w", encoding="utf-8") as fh:
            fh.write(text)
        self._invalidate_bytecode(target)
        if self.verifier is not None:
            self.verifier.add_artifact(self.relative(target))
        return {
            "applied": applied,
            "changed": True,
            "bytes": len(text.encode("utf-8")),
            "before_bytes": len(original.encode("utf-8")),
            "lines_before": original.count("\n") + 1,
            "lines_after": text.count("\n") + 1,
        }

    def write(self, path: str, text: str) -> int:
        """Atomically write UTF-8 text; returns the byte count."""
        if not isinstance(text, str):
            raise WorkspaceError("content must be a string")
        self._require_mutable(path)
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
                        if self.verifier is not None:
                            # The search **showed** this file's content: the
                            # matching line is in the result the model read.
                            # A claim naming the file is therefore backed by
                            # the run, not by the model's memory (audit 14).
                            self.verifier.add_artifact(rel)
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
        check_name = _check_name(argv)
        if self.verifier is not None:
            self.verifier.add_check(check_name, run.returncode == 0)
        # The command's own evidence handle, in the verifier's syntax: the
        # model can only cite a check name it was given, and it cannot guess
        # "unittest test_mathutil" from "python3 -m unittest test_mathutil"
        # (audit 14).
        return f"{_format_run(argv, run)}\nevidence: [{check_name}]"

    # -- tools -----------------------------------------------------------

    def register(self, registry: ToolRegistry, *, write: bool = False,
                 run: bool = False) -> ToolRegistry:
        """Add the workspace tools to ``registry``; writing and running are opt-in.

        Every tool here returns **its evidence in the verifier's own syntax**
        and records the same handle as a named check. Two things depend on it:

        * the SFT quality bar refuses a trajectory whose outcome was never
          measured -- "no *passed* check — an unmeasured outcome is a story,
          not training data". A tool that ran and returned content *is* a
          measurement; without this the terminal and repo-map tasks could
          never produce training data;
        * the teacher can only cite a handle it was *given*. A tool that
          returns a fact but not the handle that proves it forces the model to
          guess a citation format -- and the guess is wrong, so the answer is
          flagged "cites unknown check" (audit 14, measured on the live GLM
          teacher).

        The evidence line is the last line of the output, in the form
        ``evidence: [<check name>]``, so it is the easiest thing for the model
        to copy into its answer.
        """

        def _evidence(check_name: str, passed: bool, text: str) -> str:
            if self.verifier is not None:
                self.verifier.add_check(check_name, passed)
            return f"{text}\nevidence: [{check_name}]"

        def list_dir(args):
            text = self.list(args.get("path", "."))
            entries = [line for line in text.splitlines()
                       if line and not line.startswith("…")]
            return _evidence(f"list_dir returned {len(entries)} entries",
                             bool(entries), text)

        def search_files(args):
            text = self.search(args["query"], args.get("path", "."))
            hits = [line for line in text.splitlines()
                    if line and not line.startswith("…") and not line.startswith("no matches")]
            return _evidence(f"search_files returned {len(hits)} hit(s)",
                             bool(hits), text)

        def write_file(args):
            count = self.write(args["path"], args["content"])
            return _evidence(f"write_file wrote {count} bytes to {args['path']}",
                             True, f"wrote {count} bytes to {args['path']}")

        def apply_patch(args):
            raw = args.get("edits", "")
            # Errors here RAISE, like every other workspace failure: a result
            # whose content merely *starts with* "error:" would arrive with
            # ok=True, and a model cannot tell "the tool failed" from "the tool
            # said the word error" — which is the difference between retrying
            # and proceeding.
            if isinstance(raw, str):
                try:
                    edits = json.loads(raw) if raw.strip() else []
                except json.JSONDecodeError as e:
                    raise WorkspaceError(
                        f"'edits' is not valid JSON ({e.msg}) — expected "
                        '[[\"search\", \"replace\"], ...]') from None
            else:
                edits = raw
            if not isinstance(edits, list):
                raise WorkspaceError(
                    "'edits' must be a JSON list of [search, replace] pairs")
            result = self.apply_patch(args["path"], edits)
            if not result.get("changed"):
                return _evidence(
                    f"apply_patch made no change to {args['path']}", False,
                    "nothing changed: the edits were already in the file")
            text = (f"patched {args['path']}: {result['applied']} edit(s) applied, "
                    f"{result['lines_before']} -> {result['lines_after']} lines")
            return _evidence(
                f"apply_patch applied {result['applied']} edit(s) to {args['path']}",
                True, text)

        def run_command(args):
            return self.command(args["command"])

        def read_file(args):
            offset = int(args.get("offset", 0) or 0)
            limit = int(args.get("limit", 0) or 0)
            text = self.read(args["path"], offset=offset, limit=limit)
            lines = len([line for line in text.splitlines() if line.strip()])
            return _evidence(f"read_file returned {lines} lines from {args['path']}",
                             lines > 0, text)

        registry.register(
            ToolSpec("read_file", "read a UTF-8 text file (line offset/limit; "
                                 "defaults to the first %d lines)" % DEFAULT_READ_LINES,
                     (("path", "string", True),
                      ("offset", "integer", False),
                      ("limit", "integer", False))),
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
            # Preferred over write_file for existing code: a surgical edit
            # cannot silently change a line the model did not decide to
            # change, which is the dominant failure mode of a small model
            # rewriting a long file.
            registry.register(
                ToolSpec("apply_patch",
                         "apply ordered search/replace edits to an existing "
                         "file; each search must match exactly once. 'edits' is "
                         "a JSON string: [[\"old\",\"new\"],[\"old2\",\"new2\"]]",
                         (("path", "string", True),
                          ("edits", "string", True)),
                         dangerous=True),
                apply_patch,
            )
        if run:
            registry.register(
                ToolSpec("run_command",
                         "run one command (no shell) in the workspace root. "
                         "CPU/memory/time caps and a proxy pin apply, and "
                         "network/write coreutils are denied; this is a "
                         "blast-radius limiter, not a filesystem jail — use "
                         "write_file/apply_patch for contained writes",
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
