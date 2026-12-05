"""The tools a *client* declares, in the model's flat dialect.

Six harnesses (OpenCode, Cline, Kilo, Codex, the DeepSeek harness and Claude
Code) drive their own tool loop: they send their tool schemas with every
request and expect the server to answer with calls they can execute. The
server-side harness has its own registry, so the two must never be confused:

* a **client tool** is named by the client, described by a JSON Schema, and
  executed **by the client**. The server only tells the model that it exists
  and translates the model's answer back into the client's wire shape.
* a **harness tool** lives in the server's registry and is executed here.

This module owns the first kind. It converts the two wire schemas (OpenAI
``tools[].function.parameters`` and Anthropic ``tools[].input_schema``) into
the flat dialect the model knows, renders them into the prompt, and converts
the client's tool results back into the ``<|tool_result|>`` blocks the
harness produces — so a client-driven loop and a harness-driven loop produce
the same thing in the model's context.

Two rules keep the translation honest:

* **A tool whose schema needs nested arguments is not offered to the model.**
  The flat dialect carries primitives only; a required object or array
  property would be dropped silently, and the model would then emit a call
  the client rejects. Such a tool is skipped and reported.
* **A tool result becomes a native block.** The client sends prose; the model
  was shaped on ``<|tool_result|>{json}<|/tool_result|>``. Anything else is
  a different prompt format at inference time than at training time.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..core.tools import TOOL_RESULT_CLOSE, TOOL_RESULT_OPEN

#: JSON Schema types the flat dialect can carry.
FLAT_TYPES = {
    "string": "string",
    "integer": "integer",
    "number": "number",
    "boolean": "boolean",
}

#: How many characters of a tool description reach the prompt. The tool list
#: is context budget, and the model only needs enough to choose a tool.
MAX_DESCRIPTION_CHARS = 200


@dataclass(frozen=True)
class ClientTool:
    """One client-declared tool, flattened for the model."""

    name: str
    description: str = ""
    #: ``(name, type, required)`` tuples — the flat dialect's argument list.
    args: Tuple[Tuple[str, str, bool], ...] = ()
    #: Required properties the flat dialect cannot express.
    unsupported: Tuple[str, ...] = ()

    @property
    def callable(self) -> bool:
        """True when the model can express a call to this tool."""
        return not self.unsupported

    def prompt_line(self) -> str:
        """One line in the prompt: ``name — description (arg:type, …)``."""
        bits = []
        for arg_name, arg_type, required in self.args:
            bits.append(f"{arg_name}:{arg_type}{'' if required else '?'}")
        suffix = f" ({', '.join(bits)})" if bits else ""
        description = self.description or self.name
        if len(description) > MAX_DESCRIPTION_CHARS:
            description = description[:MAX_DESCRIPTION_CHARS - 1].rstrip() + "…"
        return f"- {self.name} — {description}{suffix}"


def _flatten(schema: Any) -> Tuple[Tuple[Tuple[str, str, bool], ...], Tuple[str, ...]]:
    """Flatten a JSON Schema into the flat dialect.

    Returns ``(args, unsupported)`` where ``unsupported`` names the required
    properties the flat dialect cannot carry. A *required* property that
    cannot be expressed makes the whole tool uncallable; an optional one is
    simply left out of the prompt.
    """
    if not isinstance(schema, dict):
        return (), ()
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        properties = {}
    required = schema.get("required")
    required_names = set(required) if isinstance(required, (list, tuple)) else set()

    args: List[Tuple[str, str, bool]] = []
    unsupported: List[str] = []
    for name, spec in properties.items():
        if not isinstance(spec, dict):
            continue
        json_type = spec.get("type")
        flat_type = FLAT_TYPES.get(json_type) if isinstance(json_type, str) else None
        if flat_type is None:
            if str(name) in required_names:
                unsupported.append(str(name))
            continue
        args.append((str(name), flat_type, str(name) in required_names))
    return tuple(args), tuple(unsupported)


def _tool(name: Any, description: Any, schema: Any) -> Optional[ClientTool]:
    """Build one :class:`ClientTool`; ``None`` when it cannot be used."""
    if not isinstance(name, str) or not name.strip():
        return None
    args, unsupported = _flatten(schema)
    text = description if isinstance(description, str) else ""
    return ClientTool(name=name.strip(), description=text.strip(),
                      args=args, unsupported=unsupported)


def parse_openai_tools(body: Dict[str, Any]) -> List[ClientTool]:
    """The client's tools in the OpenAI shape.

    ``tools: [{"type": "function", "function": {"name", "description",
    "parameters"}}]``. Entries that are not function tools are ignored — a
    client may send other tool types this server does not implement, and
    refusing the whole request would break the conversation.
    """
    raw = body.get("tools")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("tools must be an array")
    tools: List[ClientTool] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        function = item.get("function")
        if not isinstance(function, dict):
            continue
        tool = _tool(function.get("name"), function.get("description"),
                     function.get("parameters"))
        if tool is not None:
            tools.append(tool)
    return tools


def parse_anthropic_tools(body: Dict[str, Any]) -> List[ClientTool]:
    """The client's tools in the Anthropic shape.

    ``tools: [{"name", "description", "input_schema"}]``.
    """
    raw = body.get("tools")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("tools must be an array")
    tools: List[ClientTool] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        tool = _tool(item.get("name"), item.get("description"),
                     item.get("input_schema"))
        if tool is not None:
            tools.append(tool)
    return tools


def callable_tools(tools: Sequence[ClientTool]) -> List[ClientTool]:
    """The tools the model can actually call."""
    return [tool for tool in tools if tool.callable]


def skipped_tools(tools: Sequence[ClientTool]) -> List[ClientTool]:
    """The tools that were dropped, and why (for the operator's log)."""
    return [tool for tool in tools if not tool.callable]


def render_prompt(tools: Sequence[ClientTool]) -> str:
    """The tool list for the system prompt — the harness's wording.

    The wording is the harness's on purpose: the model sees the same tool
    list format whether the tools came from the server's registry or from the
    client, so there is one dialect to learn, not two.
    """
    usable = callable_tools(tools)
    if not usable:
        return ""
    lines = ["Tools you may call (one JSON object per line inside "
             "<|tool_call|>):"]
    lines += [tool.prompt_line() for tool in usable]
    return "\n".join(lines)


def tool_names(body: Dict[str, Any]) -> Dict[str, str]:
    """Map the client's call ids to tool names.

    OpenAI sends ``tool_call_id`` on the result and the id on the assistant's
    ``tool_calls``; Anthropic sends ``tool_use_id`` and the id on the
    assistant's ``tool_use`` block. Both are resolved to the tool name here,
    so a result can be labelled with the tool it belongs to.
    """
    names: Dict[str, str] = {}
    raw = body.get("messages")
    if not isinstance(raw, list):
        return names
    for item in raw:
        if not isinstance(item, dict):
            continue
        if item.get("role") == "assistant":
            for call in item.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                call_id = call.get("id")
                function = call.get("function")
                name = function.get("name") if isinstance(function, dict) else None
                if isinstance(call_id, str) and isinstance(name, str):
                    names[call_id] = name
            content = item.get("content")
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "tool_use":
                        block_id = block.get("id")
                        name = block.get("name")
                        if isinstance(block_id, str) and isinstance(name, str):
                            names[block_id] = name
    return names


def tool_result_block(name: str, content: str, *,
                      ok: bool = True, call_id: str = "") -> str:
    """One native tool-result block — the harness's exact format."""
    payload: Dict[str, Any] = {
        "id": call_id or "",
        "tool": name or "",
        "ok": bool(ok),
        "content": content or "",
    }
    return (f"{TOOL_RESULT_OPEN}"
            f"{json.dumps(payload, ensure_ascii=False)}"
            f"{TOOL_RESULT_CLOSE}")


def rewrite_tool_results(messages: Sequence[Dict[str, Any]],
                         names: Dict[str, str]) -> List[Dict[str, Any]]:
    """Turn client tool results into native blocks.

    A ``role: "tool"`` message becomes a ``role: "tool"`` message whose
    content is the ``<|tool_result|>`` block — the same shape the harness
    produces, so the model reads a client-driven result and a harness-driven
    result identically. A result whose id is unknown keeps its text (the
    model still sees what happened; it just has no tool label).
    """
    out: List[Dict[str, Any]] = []
    for message in messages:
        if message.get("role") != "tool":
            out.append(dict(message))
            continue
        content = message.get("content")
        text = content if isinstance(content, str) else ""
        call_id = message.get("tool_call_id")
        call_id = call_id if isinstance(call_id, str) else ""
        name = names.get(call_id, "")
        block = tool_result_block(name, text, call_id=call_id)
        out.append({"role": "tool", "content": block})
    return out
