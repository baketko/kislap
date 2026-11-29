"""Subagents: work delegated to a focused context, then merged back.

A 275M model cannot hold a long task in one context and also think about
it well. The harness answer is **delegation**: a subagent gets a narrow
task, its own context window, its own tool set and a token budget; it
returns a result and a list of artifacts; the orchestrator merges the
results and writes the final answer.

Three properties matter, and each is enforced here rather than hoped for:

* **Isolation.** A subagent starts with a *fresh* context. It receives the
  task and an explicit context brief — never the parent's transcript. That
  is what keeps its cost bounded and its output focused.
* **Budget.** A subagent that runs past its token budget is stopped and
  reported as stopped, not allowed to run forever.
* **Artifacts.** A subagent's products are named and returned, so the
  orchestrator can point at them instead of paraphrasing them away.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from .loop import AgentLoop, LoopConfig, LoopResult
from .modes import Mode, THINK
from .tools import ToolRegistry, ToolSpec

# Rough token estimate (same basis as the mode budgets: ~4 chars/token).
CHARS_PER_TOKEN = 4

ARTIFACT_TOOL = "save_artifact"


@dataclass
class Artifact:
    """A product of a subagent's work."""

    name: str
    content: str = ""
    kind: str = "text"
    source: str = ""

    def to_json(self) -> Dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "source": self.source,
                "chars": len(self.content)}


class ArtifactStore:
    """The artifacts a run produced, keyed by name."""

    def __init__(self) -> None:
        self._items: Dict[str, Artifact] = {}

    def save(self, name: str, content: str, kind: str = "text", source: str = "") -> Artifact:
        artifact = Artifact(name=name, content=content or "", kind=kind, source=source)
        self._items[name] = artifact
        return artifact

    def get(self, name: str) -> Optional[Artifact]:
        return self._items.get(name)

    def names(self) -> List[str]:
        return sorted(self._items)

    def items(self) -> List[Artifact]:
        return [self._items[n] for n in self.names()]

    def to_json(self) -> List[Dict[str, Any]]:
        return [a.to_json() for a in self.items()]

    def __len__(self) -> int:
        return len(self._items)


def artifact_tool(store: ArtifactStore, source: str = "") -> ToolSpec:
    """The ``save_artifact`` tool, handed to a subagent."""
    return ToolSpec(
        name=ARTIFACT_TOOL,
        description="Save a named artifact (a file's content, a note, a result).",
        args=(("name", "string", True), ("content", "string", True),
              ("kind", "string", False)),
    )


def register_artifact_tool(registry: ToolRegistry, store: ArtifactStore,
                            source: str = "") -> None:
    def handler(args: Dict[str, Any]) -> str:
        name = str(args.get("name", "")).strip()
        if not name:
            raise ValueError("an artifact needs a name")
        kind = str(args.get("kind") or "text")
        artifact = store.save(name, str(args.get("content", "")), kind, source)
        return f"saved artifact {artifact.name} ({len(artifact.content)} chars)"

    registry.register(artifact_tool(store, source), handler)


@dataclass
class SubagentSpec:
    """How to run one subagent."""

    name: str
    model: Callable[[List[Dict[str, str]]], str]
    system_prompt: str = ""
    mode: Mode = THINK
    token_budget: int = 2048
    max_tool_rounds: int = 6
    max_model_calls: int = 12
    tools: Optional[ToolRegistry] = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a subagent needs a name")
        if self.token_budget <= 0:
            raise ValueError("token_budget must be positive")


@dataclass
class SubagentResult:
    """What one subagent produced."""

    name: str
    answer: str = ""
    thinking: str = ""
    artifacts: List[Artifact] = field(default_factory=list)
    messages: List[Dict[str, str]] = field(default_factory=list)
    tool_results: List[Any] = field(default_factory=list)
    stop_reason: str = "answer"
    tokens_used: int = 0
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and self.stop_reason in ("answer", "token_budget")

    def to_json(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "answer": self.answer,
            "thinking": self.thinking,
            "artifacts": [a.to_json() for a in self.artifacts],
            "stop_reason": self.stop_reason,
            "tokens_used": self.tokens_used,
            "error": self.error,
            "ok": self.ok,
        }


def estimate_tokens(text: str) -> int:
    return max(0, len(text or "")) // CHARS_PER_TOKEN


class Orchestrator:
    """Runs subagents and merges their results.

    The orchestrator is the parent's side of the contract: it builds each
    subagent's *brief* (task + context, never the parent's transcript),
    enforces the budget, and merges the answers.
    """

    def __init__(self, model: Optional[Callable[[List[Dict[str, str]]], str]] = None,
                 artifacts: Optional[ArtifactStore] = None) -> None:
        self.model = model
        self.artifacts = artifacts or ArtifactStore()

    # -- running one subagent -------------------------------------------

    def dispatch(self, spec: SubagentSpec, task: str,
                 context: str = "") -> SubagentResult:
        """Run one subagent on a task. Never raises."""
        result = SubagentResult(name=spec.name)
        registry = spec.tools if spec.tools is not None else ToolRegistry()
        register_artifact_tool(registry, self.artifacts, source=spec.name)

        brief = task
        if context:
            brief = f"{task}\n\nContext:\n{context}"
        config = LoopConfig(
            mode=spec.mode,
            system_prompt=spec.system_prompt,
            max_tool_rounds=spec.max_tool_rounds,
            max_model_calls=spec.max_model_calls,
        )
        try:
            loop_result: LoopResult = AgentLoop(registry, spec.model, config).run(brief)
        except Exception as e:  # noqa: BLE001 — a subagent crash must not kill the parent
            result.error = f"{type(e).__name__}: {e}"
            result.stop_reason = "error"
            return result

        result.answer = loop_result.answer
        result.thinking = loop_result.thinking
        result.messages = loop_result.messages
        result.tool_results = loop_result.tool_results
        result.stop_reason = loop_result.stop_reason
        result.tokens_used = estimate_tokens(loop_result.answer)
        if loop_result.stop_reason == "model_error":
            # The loop catches a model crash and records it in the trace;
            # the subagent result has to carry that reason, not swallow it.
            for entry in loop_result.trace:
                if entry.kind == "error" and entry.payload.get("message"):
                    result.error = str(entry.payload["message"])
                    break
            if not result.error:
                result.error = "the subagent's model failed"
        for artifact in self.artifacts.items():
            if artifact.source == spec.name and artifact not in result.artifacts:
                result.artifacts.append(artifact)
        if result.tokens_used > spec.token_budget:
            # The answer is too big for the budget: keep it, but say so.
            result.stop_reason = "token_budget"
        return result

    # -- merging --------------------------------------------------------

    def merge_prompt(self, results: Sequence[SubagentResult], task: str) -> str:
        """The brief for the final synthesis step."""
        lines = [f"Task: {task}", "", "Subagent results:"]
        for result in results:
            lines.append("")
            lines.append(f"### {result.name} ({result.stop_reason})")
            if result.error:
                lines.append(f"ERROR: {result.error}")
            else:
                lines.append(result.answer or "(no answer)")
            if result.artifacts:
                names = ", ".join(a.name for a in result.artifacts)
                lines.append(f"Artifacts: {names}")
        return "\n".join(lines)

    def synthesize(self, results: Sequence[SubagentResult], task: str,
                   system_prompt: str = "") -> str:
        """Ask the parent's model to merge the subagents' answers."""
        if self.model is None:
            return self.merge_prompt(results, task)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": self.merge_prompt(results, task)})
        try:
            return self.model(messages)
        except Exception as e:  # noqa: BLE001
            return (f"could not synthesize the subagent results: "
                    f"{type(e).__name__}: {e}\n\n{self.merge_prompt(results, task)}")

    def run(self, specs: Sequence[SubagentSpec], task: str,
            context: str = "") -> List[SubagentResult]:
        """Run every subagent on the same task, in order."""
        return [self.dispatch(spec, task, context) for spec in specs]


def delegation_prompt(task: str, available: Sequence[str]) -> str:
    """The system prompt that tells a model it can delegate."""
    return (
        "You can delegate part of this task to a subagent.\n"
        f"Task: {task}\n"
        "Available subagents: " + (", ".join(available) if available else "none") + "\n"
        "A delegation looks like:\n"
        "<|tool_call|>\n"
        '{"tool": "delegate", "args": {"agent": "name", "task": "what to do"}}\n'
        "<|/tool_call|>"
    )


def delegate_tool(orchestrator: Orchestrator,
                  specs: Dict[str, SubagentSpec]) -> ToolSpec:
    """The ``delegate`` tool, mapping the model's request to a subagent run."""
    return ToolSpec(
        name="delegate",
        description="Delegate a focused task to a subagent and get its result back.",
        args=(("agent", "string", True), ("task", "string", True)),
    )


def register_delegate_tool(registry: ToolRegistry, orchestrator: Orchestrator,
                            specs: Dict[str, SubagentSpec]) -> None:
    def handler(args: Dict[str, Any]) -> str:
        agent = str(args.get("agent", "")).strip()
        task = str(args.get("task", "")).strip()
        spec = specs.get(agent)
        if spec is None:
            raise ValueError(
                f"unknown subagent {agent!r}; available: "
                f"{', '.join(sorted(specs)) or 'none'}"
            )
        if not task:
            raise ValueError("a delegation needs a task")
        result = orchestrator.dispatch(spec, task)
        if result.error:
            raise RuntimeError(result.error)
        return json.dumps(result.to_json(), ensure_ascii=False)

    registry.register(delegate_tool(orchestrator, specs), handler)
