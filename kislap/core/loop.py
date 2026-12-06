"""The agent loop: model ⇄ tools, under a mode policy, with a replayable trace.

The loop is deliberately tiny and deterministic. It owns five things and
nothing else:

1. **The conversation** — a list of ``{"role", "content"}`` dicts. No class,
   no serialization: a message is a dict, so it can be logged as-is.
2. **The tool rounds** — how many times the model may call tools before the
   loop stops, and how many malformed calls it may make before the loop
   gives up on the model and answers with what it has.
3. **The mode policy** — the thinking budget and the tool-round cap come from
   the :mod:`kislap.core.modes` mode, so "Flash never thinks" is enforced
   here rather than hoped for in a prompt.
4. **The tool-first policy** — with tools registered, a model that would
   answer from its own weights is nudged (bounded), not obeyed. Enforced
   here because a 53–275M model has not learned to call tools reliably and
   "the prompt said so" is not a mechanism.
5. **The trace** — every model call, every tool call, every result and every
   nudge is recorded, so a run can be replayed and audited afterwards. The
   trace is the harness's answer to "what actually happened?".

Nothing in this module knows about HTTP, models, or the filesystem. The model
is any callable, which is what makes the loop testable without a GPU and
reusable with a local model, a server, or a scripted mock.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from .modes import Mode, THINK, enforce_thinking_budget, mode_descriptions
from .tools import ToolRegistry, ToolResult, parse_calls, tool_result_message

Message = Dict[str, str]
ModelFn = Callable[[List[Message]], str]


@dataclass
class LoopConfig:
    """Policy for one agent run."""

    mode: Mode = THINK
    max_tool_rounds: Optional[int] = None  # None → the mode's own cap
    max_model_calls: int = 32
    max_malformed_calls: int = 2
    system_prompt: str = ""
    include_tools_in_prompt: bool = True
    #: **Tool-first policy.** When tools are registered, the model may not
    #: answer from its own weights until it has called at least one — and the
    #: answer it produces must be a response to what a tool actually
    #: returned. This is the "always-on tool calling" the spec asks for, and
    #: it is enforced here rather than hoped for in a prompt: a small model
    #: that has not been trained to call tools will simply answer, and a
    #: nudge costs one extra model call. ``max_nudges`` bounds the retries so
    #: a model that refuses cannot pin the loop.
    require_tool_call: bool = False
    max_nudges: int = 2

    def tool_rounds(self) -> int:
        if self.max_tool_rounds is not None:
            return self.max_tool_rounds
        return self.mode.max_tool_rounds


@dataclass
class TraceEntry:
    """One recorded step of a run."""

    kind: str  # "model" | "tool" | "error" | "stop"
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        return {"kind": self.kind, **self.payload}


@dataclass
class LoopResult:
    """The outcome of an agent run."""

    answer: str = ""
    thinking: str = ""
    messages: List[Message] = field(default_factory=list)
    trace: List[TraceEntry] = field(default_factory=list)
    tool_results: List[ToolResult] = field(default_factory=list)
    tool_rounds: int = 0
    model_calls: int = 0
    malformed_calls: int = 0
    nudges: int = 0
    stop_reason: str = "answer"
    thinking_truncated: bool = False

    @property
    def last_error(self) -> str:
        """The message of the most recent error step (``""`` if none).

        A caller that must distinguish "the model chose to say nothing" from
        "the model crashed" should not have to walk the trace to find out.
        """
        for entry in reversed(self.trace):
            if entry.kind == "error":
                message = str(entry.payload.get("message", ""))
                if not message:
                    # malformed-tool-call entries carry "errors" (a list of
                    # per-call complaints) instead of a single "message"
                    errors = entry.payload.get("errors")
                    if errors:
                        message = "; ".join(str(e) for e in errors)
                return message
        return ""

    def to_json(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "thinking": self.thinking,
            "messages": self.messages,
            "trace": [e.to_json() for e in self.trace],
            "tool_results": [r.to_json() for r in self.tool_results],
            "tool_rounds": self.tool_rounds,
            "model_calls": self.model_calls,
            "malformed_calls": self.malformed_calls,
            "nudges": self.nudges,
            "stop_reason": self.stop_reason,
            "thinking_truncated": self.thinking_truncated,
        }


def default_system_prompt(task: str, registry: ToolRegistry, mode: Mode) -> str:
    """Build the system prompt: the task, the mode, and the tool list."""
    parts = [task.strip()] if task and task.strip() else []
    parts.append("Reasoning modes:\n" + "\n".join(mode_descriptions()))
    if registry.names():
        parts.append(registry.prompt_block())
    return "\n\n".join(parts)


class AgentLoop:
    """Run a model against a tool registry until it produces an answer.

    The loop is a *deep* module: the caller gives it a task and gets back an
    answer, a trace and the tool results. It never raises for a model
    failure — a model that crashes becomes a stop reason, because an
    exception here would lose the trace that explains what went wrong.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        model: ModelFn,
        config: Optional[LoopConfig] = None,
    ) -> None:
        self.registry = registry
        self.model = model
        self.config = config or LoopConfig()

    # -- prompt ---------------------------------------------------------

    def build_messages(self, task: str, history: Sequence[Message] = ()) -> List[Message]:
        messages: List[Message] = []
        system = self.config.system_prompt or default_system_prompt(
            task, self.registry, self.config.mode
        )
        if system:
            messages.append({"role": "system", "content": system})
        messages.extend(dict(m) for m in history)
        messages.append({"role": "user", "content": task})
        return messages

    # -- one model call -------------------------------------------------

    def _call_model(self, messages: List[Message], result: LoopResult) -> str:
        result.model_calls += 1
        started = time.time()
        try:
            text = self.model(messages)
        except Exception as e:  # noqa: BLE001 — a model crash must not lose the trace
            result.trace.append(TraceEntry("error", {
                "message": f"model call failed: {type(e).__name__}: {e}",
                "round": result.tool_rounds,
            }))
            result.stop_reason = "model_error"
            return ""
        if not isinstance(text, str):
            text = json.dumps(text, ensure_ascii=False, default=str)
        result.trace.append(TraceEntry("model", {
            "round": result.tool_rounds,
            "elapsed_ms": int((time.time() - started) * 1000),
            "content": text,
        }))
        return text

    # -- the loop -------------------------------------------------------

    def run(self, task: str, history: Sequence[Message] = ()) -> LoopResult:
        """Run the loop to completion and return the result."""
        result = LoopResult()
        messages = self.build_messages(task, history)
        result.messages = list(messages)
        max_rounds = self.config.tool_rounds()
        max_malformed = self.config.max_malformed_calls

        while True:
            if result.model_calls >= self.config.max_model_calls:
                result.stop_reason = "model_call_budget"
                break
            text = self._call_model(messages, result)
            if result.stop_reason == "model_error":
                break

            messages.append({"role": "assistant", "content": text})
            result.messages.append(messages[-1])

            calls, errors = parse_calls(text)
            if errors:
                result.malformed_calls += len(errors)
                result.trace.append(TraceEntry("error", {
                    "kind": "malformed_tool_call",
                    "errors": errors,
                    "round": result.tool_rounds,
                }))
                # The error results are recorded **before** the budget check,
                # so the final malformed call is in the replayable trace even
                # though the loop stops on it (audit F3).
                err_results = [
                    ToolResult(id="", tool="", ok=False, error=err)
                    for err in errors
                ]
                result.tool_results.extend(err_results)
                if result.malformed_calls > max_malformed:
                    result.stop_reason = "malformed_tool_call"
                    break
                if calls:
                    # A message can hold good calls *and* junk lines. The
                    # good calls did parse, so they are dispatched: throwing
                    # them away wastes work the model already did, and it
                    # leaves the trajectory claiming calls that never ran
                    # (the SFT validator's "tool ids do not pair", audit 14).
                    # The junk is still reported, so the model is told what
                    # was wrong.
                    result.tool_rounds += 1
                    call_results = [self.registry.dispatch(call) for call in calls]
                    result.tool_results.extend(call_results)
                    for call, res in zip(calls, call_results):
                        result.trace.append(TraceEntry("tool", {
                            "round": result.tool_rounds,
                            "call": {"tool": call.tool, "args": call.args,
                                     "id": call.id},
                            "result": res.to_json(),
                        }))
                    block = tool_result_message(err_results + call_results)
                else:
                    # Give the model the parse errors as a tool result so it
                    # can correct itself — the one retry the contract allows.
                    block = tool_result_message(err_results)
                messages.append({"role": "tool", "content": block})
                result.messages.append(messages[-1])
                continue

            if not calls:
                # Tool-first policy: a model that would answer from its own
                # weights when tools are available is nudged, not obeyed. The
                # nudge is a tool message (not a user message) so the model
                # sees it as the harness's instruction and the trace records
                # exactly why the call was made.
                if (self.config.require_tool_call
                        and result.nudges < self.config.max_nudges
                        and self.registry.names()
                        and result.tool_rounds == 0
                        and result.tool_rounds < max_rounds):
                    result.nudges += 1
                    result.trace.append(TraceEntry("nudge", {
                        "round": result.tool_rounds,
                        "reason": "no tool call; tool-first policy",
                        "nudges": result.nudges,
                    }))
                    messages.append({"role": "tool", "content":
                        "You did not call a tool. Call exactly one of: "
                        + ", ".join(self.registry.names())})
                    result.messages.append(messages[-1])
                    continue
                # No tool calls → this is the answer.
                final, thinking, truncated = enforce_thinking_budget(text, self.config.mode)
                result.answer = final
                result.thinking = thinking
                result.thinking_truncated = truncated
                result.stop_reason = "answer"
                break

            if result.tool_rounds >= max_rounds:
                result.trace.append(TraceEntry("stop", {
                    "reason": "tool_round_budget",
                    "max_rounds": max_rounds,
                }))
                result.stop_reason = "tool_round_budget"
                break

            result.tool_rounds += 1
            call_results = [self.registry.dispatch(call) for call in calls]
            result.tool_results.extend(call_results)
            for call, res in zip(calls, call_results):
                result.trace.append(TraceEntry("tool", {
                    "round": result.tool_rounds,
                    "call": {"tool": call.tool, "args": call.args, "id": call.id},
                    "result": res.to_json(),
                }))
            block = tool_result_message(call_results)
            messages.append({"role": "tool", "content": block})
            result.messages.append(messages[-1])

        return result


def run_task(
    task: str,
    model: ModelFn,
    registry: Optional[ToolRegistry] = None,
    config: Optional[LoopConfig] = None,
    history: Sequence[Message] = (),
) -> LoopResult:
    """Convenience wrapper: one call, one result."""
    return AgentLoop(registry or ToolRegistry(), model, config).run(task, history)
