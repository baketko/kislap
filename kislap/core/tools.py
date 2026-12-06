"""Tool calling for a small model: a flat, constrained dialect.

Why not JSON Schema
-------------------
A 275M model cannot reliably emit nested schemas. What it *can* emit, with
supervision, is one flat JSON object per line inside a tagged block::

    <|tool_call|>
    {"tool": "read_file", "args": {"path": "src/app.py"}, "id": "t1"}
    {"tool": "list_dir", "args": {"path": "."}, "id": "t2"}
    <|/tool_call|>

Design rules that follow from the model's size:

* **Flat arguments.** Values are strings, numbers or booleans. A nested
  object is rejected by the parser, not silently accepted.
* **One call per line.** A malformed line cannot corrupt the other calls.
* **Named calls, not schema-shaped ones.** The tool list in the system prompt
  is ``name — one-line description``; the model never sees a JSON Schema.
* **Errors are results, not exceptions.** An unknown tool, a bad argument or
  a handler crash comes back as a structured error the model can read and
  react to (one retry is allowed).

Everything here is stdlib-only and deterministic: the same input always
produces the same output, which is what makes the harness replayable.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

TOOL_CALL_OPEN = "<|tool_call|>"
TOOL_CALL_CLOSE = "<|/tool_call|>"
TOOL_RESULT_OPEN = "<|tool_result|>"
TOOL_RESULT_CLOSE = "<|/tool_result|>"

#: Closing fences, in **either** byte order. The repo was internally
#: inconsistent — ``</|think|>`` (pipe-then-slash) for the thinking block but
#: ``<|/tool_call|>`` (slash-then-pipe) for tools — so a model shown both in
#: one prompt copies whichever pattern it saw *nearer* the fence it is
#: writing. A live Nemotron teacher produced exactly ``</|tool_call|>`` and
#: the harness rejected its perfectly good call as malformed (audit track
#: 13). A fence scanner that accepts one spelling is a parser bug dressed as
#: a model error.
TOOL_CLOSE_FENCES = (TOOL_CALL_CLOSE, "</|tool_call|>")
RESULT_CLOSE_FENCES = (TOOL_RESULT_CLOSE, "</|tool_result|>")


def find_fence(text: str, fences: Sequence[str]) -> Tuple[int, int]:
    """``(index, length)`` of the earliest closing fence, or ``(-1, 0)``.

    Accepts every spelling in ``fences``, so a swapped-order close does not
    turn a well-formed call into a malformed one.
    """
    best, best_len = -1, 0
    for fence in fences:
        at = text.find(fence)
        if at < 0:
            continue
        if best < 0 or at < best or (at == best and len(fence) > best_len):
            best, best_len = at, len(fence)
    return best, best_len

# Argument types a small model can be trusted with.
ARG_TYPES = ("string", "integer", "number", "boolean")


class ToolCallError(ValueError):
    """Raised when a line is not a valid tool call. Carries a reason."""


def _strip_fence(text: str) -> str:
    """Remove a markdown code fence around a JSON line.

    Models wrap JSON in fences often enough that the parser has to cope:
    ```` ```json ```` on the first line and ```` ``` ```` on the last. The
    fence is removed *before* the JSON is parsed, so a fenced call is
    exactly as valid as a bare one.
    """
    if not text.startswith("```"):
        return text
    if "\n" not in text:
        body = text[3:]
        return body[:-3].strip() if body.endswith("```") else body.strip()
    body = text.split("\n", 1)[1]
    stripped = body.rstrip()
    if stripped.endswith("```"):
        body = stripped[:-3]
    return body.strip()


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may call."""

    name: str
    description: str
    args: Tuple[Tuple[str, str, bool], ...] = ()  # (name, type, required)
    dangerous: bool = False

    def __post_init__(self) -> None:
        if not self.name or " " in self.name:
            raise ValueError(f"invalid tool name: {self.name!r}")
        for arg_name, arg_type, _required in self.args:
            if arg_type not in ARG_TYPES:
                raise ValueError(f"unsupported arg type {arg_type!r} for {arg_name}")

    @property
    def required_args(self) -> Tuple[str, ...]:
        return tuple(n for n, _t, req in self.args if req)

    @property
    def optional_args(self) -> Tuple[str, ...]:
        return tuple(n for n, _t, req in self.args if not req)

    def prompt_line(self) -> str:
        """One line in the system prompt: ``name — description (args)``."""
        bits = []
        for arg_name, arg_type, required in self.args:
            bits.append(f"{arg_name}:{arg_type}{'' if required else '?'}")
        suffix = f" ({', '.join(bits)})" if bits else ""
        return f"- {self.name} — {self.description}{suffix}"

    def to_json(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "args": [{"name": n, "type": t, "required": r} for n, t, r in self.args],
            "dangerous": self.dangerous,
        }


@dataclass(frozen=True)
class ToolCall:
    """A parsed call: which tool, with which flat arguments."""

    tool: str
    args: Dict[str, Any] = field(default_factory=dict)
    id: str = ""

    def to_json(self) -> str:
        payload: Dict[str, Any] = {"tool": self.tool}
        if self.args:
            payload["args"] = self.args
        if self.id:
            payload["id"] = self.id
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)

    @classmethod
    def parse(cls, line: str) -> "ToolCall":
        """Parse one line. Raises :class:`ToolCallError` with a reason."""
        text = _strip_fence((line or "").strip())
        if not text:
            raise ToolCallError("empty line")
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as e:
            raise ToolCallError(f"invalid JSON: {e.msg} at position {e.pos}") from e
        if not isinstance(obj, dict):
            raise ToolCallError("a tool call must be a JSON object")
        tool = obj.get("tool")
        if not isinstance(tool, str) or not tool:
            raise ToolCallError("missing 'tool' name")
        args = obj.get("args", {})
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ToolCallError("'args' must be an object")
        for key, value in args.items():
            if isinstance(value, (dict, list)):
                raise ToolCallError(
                    f"argument {key!r} is nested; only flat values are allowed"
                )
        call_id = obj.get("id", "")
        if not isinstance(call_id, str):
            raise ToolCallError("'id' must be a string")
        return cls(tool=tool, args=args, id=call_id)


@dataclass(frozen=True)
class ToolResult:
    """The outcome of one call. Always returned — never raised."""

    id: str
    tool: str
    ok: bool
    content: str = ""
    error: str = ""

    def to_block(self) -> str:
        """The block the model sees after a call."""
        payload = {
            "id": self.id,
            "tool": self.tool,
            "ok": self.ok,
            "content": self.content,
        }
        if not self.ok:
            payload["error"] = self.error
        return f"{TOOL_RESULT_OPEN}{json.dumps(payload, ensure_ascii=False)}{TOOL_RESULT_CLOSE}"

    def to_json(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "tool": self.tool,
            "ok": self.ok,
            "content": self.content,
            "error": self.error,
        }


Handler = Callable[[Dict[str, Any]], str]


class ToolRegistry:
    """The set of tools the model may call, and the dispatcher for them.

    A registry is a *deep* module: the caller gives it a call and gets a
    result; the validation, the error shaping and the id handling all live
    inside. ``dispatch`` never raises — a crashing handler becomes an error
    result, because an exception here would take down the agent loop and
    lose the trace.
    """

    def __init__(self, specs: Optional[Iterable[ToolSpec]] = None) -> None:
        self._specs: Dict[str, ToolSpec] = {}
        self._handlers: Dict[str, Handler] = {}
        for spec in specs or ():
            self.register(spec, self._missing_handler(spec.name))

    # -- registration ---------------------------------------------------

    def register(self, spec: ToolSpec, handler: Handler) -> None:
        if spec.name in self._specs:
            raise ValueError(f"tool already registered: {spec.name}")
        self._specs[spec.name] = spec
        self._handlers[spec.name] = handler

    def unregister(self, name: str) -> None:
        self._specs.pop(name, None)
        self._handlers.pop(name, None)

    def clone(self) -> "ToolRegistry":
        """A registry with the same specs and handlers, safe to extend.

        Handlers are shared (they are normally closures over immutable
        state); the spec and handler *maps* are copied, so registering a
        tool on the clone never changes the original.
        """
        other = ToolRegistry()
        other._specs = dict(self._specs)
        other._handlers = dict(self._handlers)
        return other

    @staticmethod
    def _missing_handler(name: str) -> Handler:
        def _handler(_args: Dict[str, Any]) -> str:
            raise RuntimeError(f"no handler registered for tool {name!r}")

        return _handler

    # -- inspection -----------------------------------------------------

    def names(self) -> List[str]:
        return sorted(self._specs)

    def specs(self) -> List[ToolSpec]:
        return [self._specs[n] for n in self.names()]

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._specs.get(name)

    def prompt_block(self) -> str:
        """The tool list for the system prompt — one line per tool."""
        if not self._specs:
            return ""
        lines = ["Tools you may call (one JSON object per line inside "
                 f"{TOOL_CALL_OPEN}):"]
        lines += [spec.prompt_line() for spec in self.specs()]
        return "\n".join(lines)

    # -- dispatch -------------------------------------------------------

    def validate_args(self, spec: ToolSpec, args: Dict[str, Any]) -> Optional[str]:
        """Return a reason string if ``args`` do not fit ``spec``."""
        for name in spec.required_args:
            if name not in args:
                return f"missing required argument {name!r}"
        for name, arg_type, _required in spec.args:
            if name not in args:
                continue
            value = args[name]
            if arg_type == "string" and not isinstance(value, str):
                return f"argument {name!r} must be a string"
            if arg_type == "integer" and (not isinstance(value, int) or isinstance(value, bool)):
                return f"argument {name!r} must be an integer"
            if arg_type == "number" and (not isinstance(value, (int, float)) or isinstance(value, bool)):
                return f"argument {name!r} must be a number"
            if arg_type == "boolean" and not isinstance(value, bool):
                return f"argument {name!r} must be a boolean"
        return None

    def dispatch(self, call: ToolCall) -> ToolResult:
        """Run one call. Never raises; failures come back as results."""
        spec = self._specs.get(call.tool)
        if spec is None:
            return ToolResult(
                id=call.id,
                tool=call.tool,
                ok=False,
                error=f"unknown tool {call.tool!r}; available: {', '.join(self.names()) or 'none'}",
            )
        reason = self.validate_args(spec, call.args)
        if reason:
            return ToolResult(id=call.id, tool=call.tool, ok=False, error=reason)
        handler = self._handlers.get(call.tool)
        if handler is None:
            return ToolResult(id=call.id, tool=call.tool, ok=False,
                              error=f"tool {call.tool!r} has no handler")
        try:
            content = handler(call.args)
        except Exception as e:  # noqa: BLE001 — a tool crash must not kill the loop
            return ToolResult(
                id=call.id,
                tool=call.tool,
                ok=False,
                error=f"{type(e).__name__}: {e}",
            )
        if content is None:
            content = ""
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, default=str)
        return ToolResult(id=call.id, tool=call.tool, ok=True, content=content)


# ---------------------------------------------------------------------------
# Parsing the model's output
# ---------------------------------------------------------------------------


def extract_tool_blocks(text: str) -> Tuple[List[str], List[str]]:
    """Split model output into (tool-call lines, other text).

    Handles several blocks, and a block that was never closed (a truncated
    generation): the lines before the end are still returned, because a
    partial call is better than a dropped one — the runtime will report the
    parse error.

    A closing fence is accepted in **either** byte order
    (``TOOL_CLOSE_FENCES``): a model that writes ``</|tool_call|>`` — which
    it will, having seen ``</|think|>`` in the same prompt — is not punished
    for it (audit track 13).
    """
    calls: List[str] = []
    rest: List[str] = []
    remaining = text or ""
    while True:
        start = remaining.find(TOOL_CALL_OPEN)
        if start < 0:
            rest.append(remaining)
            break
        if start:
            rest.append(remaining[:start])
        after = remaining[start + len(TOOL_CALL_OPEN):]
        end, close_len = find_fence(after, TOOL_CLOSE_FENCES)
        if end < 0:
            calls.extend(line for line in after.splitlines() if line.strip())
            break
        block = after[:end]
        calls.extend(line for line in block.splitlines() if line.strip())
        remaining = after[end + close_len:]
    return calls, [chunk for chunk in rest if chunk.strip()]


def parse_calls(text: str) -> Tuple[List[ToolCall], List[str]]:
    """Parse every tool-call line. Returns (calls, errors)."""
    lines, _ = extract_tool_blocks(text)
    calls: List[ToolCall] = []
    errors: List[str] = []
    for line in lines:
        try:
            calls.append(ToolCall.parse(line))
        except ToolCallError as e:
            errors.append(f"{line.strip()[:120]}: {e}")
    return calls, errors


def tool_result_message(results: List[ToolResult]) -> str:
    """The message that carries tool results back to the model."""
    if not results:
        return ""
    return "\n".join(r.to_block() for r in results)


def extract_result_blocks(text: str) -> List[str]:
    """Split a tool message into its result payloads (one block per call).

    A tool message may carry **several** blocks: the harness answers every
    call the model made in that message, and the blueprint wants parallel
    read-only calls. The parser used to assume exactly one block and fell
    back to ``{"raw": ...}`` for the rest, which silently dropped their
    ids — so a perfectly good parallel-call trajectory failed the SFT
    validator with "tool ids do not pair" (audit 14, found by running the
    live GLM teacher rather than by reading the code).

    A closing fence is accepted in either byte order
    (``RESULT_CLOSE_FENCES``), like the call parser.
    """
    blocks: List[str] = []
    remaining = text or ""
    while True:
        start = remaining.find(TOOL_RESULT_OPEN)
        if start < 0:
            break
        after = remaining[start + len(TOOL_RESULT_OPEN):]
        end, close_len = find_fence(after, RESULT_CLOSE_FENCES)
        if end < 0:
            # An unterminated block is still a result the model must see.
            block = after.strip()
            if block:
                blocks.append(block)
            break
        block = after[:end].strip()
        if block:
            blocks.append(block)
        remaining = after[end + close_len:]
    return blocks


def parse_result_blocks(text: str) -> List[Dict[str, Any]]:
    """Every result payload in a tool message, as dicts.

    A block that is not JSON is returned as ``{"raw": ...}`` — the shape
    the trajectory builder has always used, so a malformed result is
    visible in the trace instead of vanishing.
    """
    out: List[Dict[str, Any]] = []
    for block in extract_result_blocks(text):
        try:
            payload = json.loads(block)
        except json.JSONDecodeError:
            payload = {"raw": block}
        out.append(payload if isinstance(payload, dict) else {"raw": block})
    return out
