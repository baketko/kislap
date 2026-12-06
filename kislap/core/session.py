"""One session: the module that composes the capability layer.

Every other module in ``kislap.core`` is a single capability — a loop, a
memory store, a retriever, a compactor, a verifier, a language policy. The
design audit (``docs/audit/05-design.md``) found that **nothing composed
them**: seven of the twelve modules had zero production callers, so the
capability contracts were true of the parts and unreachable as a product.

:class:`Session` is that composition, and it is deliberately the only place
that knows the order:

1. **Recall** — memory and retrieval are queried with the task, and their
   blocks go into the system prompt *before* the model sees anything.
2. **Compact** — if the history is over budget, it is compacted and the
   durable state is carried forward; a restart restores the same state.
3. **Act** — :class:`~kislap.core.loop.AgentLoop` runs with tools and the
   selected mode. When subagents are configured, the model can hand a
   focused task to one through the ``delegate`` tool; the subagent gets a
   fresh context, its own tool set and a token budget, and returns its
   answer and artifacts.
4. **Check** — Verified Mode checks every claim against evidence, and the
   language policy checks every sentence. A failure names the exact claim
   or sentence.
5. **Repair** — one bounded correction round, shown the failed answer and
   the specific complaints. It does **not** re-run tools: a repair is about
   wording and evidence, not new side effects.
6. **Remember** — the exchange is stored as one memory entry, so the next
   session starts warmer.

The result carries every intermediate object, not a summary of them, so a
caller can replay the trace, read the claims, and see why a run was flagged.
A flagged answer is returned as flagged — the session never upgrades a
failed check into a success.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence

from .compaction import Compactor
from .langpolicy import OutputVerdict, classify_output
from .loop import AgentLoop, LoopConfig, LoopResult, Message, default_system_prompt
from .memory import MemoryEntry, MemoryStore
from .modes import THINK, Mode
from .rag import Chunk, RagIndex
from .selfcorrect import CorrectionAttempt, build_correction_prompt
from .subagents import (
    Orchestrator,
    SubagentSpec,
    register_delegate_tool,
)
from .tools import ToolRegistry
from .verify import Verifier, VerifiedReport

ModelFn = Any  # Callable[[List[Message]], str]


@dataclass
class SessionConfig:
    """Policy for one session. Every field has a safe default."""

    mode: Mode = THINK
    #: Correction rounds after the first answer. 0 disables repair.
    max_repairs: int = 1
    #: History above this many characters is compacted before the run.
    compact_threshold_chars: int = 12_000
    memory_k: int = 5
    rag_k: int = 4
    #: Verified Mode: every claim must name evidence that resolves.
    verified: bool = False
    #: Reject a sentence that mixes Filipino and English (Taglish is input-only).
    language_policy: bool = True
    #: Store the exchange as one memory entry after the run.
    remember: bool = True
    #: Memory type for the stored exchange (must be in MEMORY_TYPES).
    remember_type: str = "decision"
    #: Extra instructions prepended to the system prompt.
    preamble: str = ""
    max_tool_rounds: Optional[int] = None
    max_model_calls: int = 32
    #: **Tool-first policy** (see ``kislap.core.loop.LoopConfig``): with tools
    #: registered the model must call one before it may answer. This is the
    #: "always-on tool calling" requirement, and it is a runtime policy
    #: rather than a property of the weights — a small model that has not
    #: learned to call tools is nudged, not obeyed. ``max_nudges`` bounds it.
    require_tool_call: bool = False


@dataclass
class SessionResult:
    """Everything one session produced, including why it was flagged."""

    answer: str = ""
    loop: LoopResult = field(default_factory=LoopResult)
    report: Optional[VerifiedReport] = None
    language: Optional[OutputVerdict] = None
    repairs: List[CorrectionAttempt] = field(default_factory=list)
    memory_id: Optional[str] = None
    compacted: bool = False
    recalled: List[str] = field(default_factory=list)
    started: float = 0.0
    finished: float = 0.0

    @property
    def verified(self) -> bool:
        """True only when Verified Mode ran and every claim passed."""
        return self.report is not None and self.report.all_verified

    @property
    def language_ok(self) -> bool:
        return self.language is None or self.language.ok

    @property
    def ok(self) -> bool:
        """A run is ok when nothing that was checked failed."""
        if self.report is not None and not self.report.all_verified:
            return False
        return self.language_ok

    @property
    def elapsed(self) -> float:
        return max(0.0, self.finished - self.started)

    def problems(self) -> List[str]:
        """The concrete failures, in the order a caller should show them."""
        out: List[str] = []
        if self.report is not None:
            for claim in self.report.flagged_claims:
                out.append(f"claim: {claim.text} ({claim.reason})")
        if self.language is not None and not self.language.ok:
            out.append(f"language: {self.language.reason}")
        return out

    def to_json(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "ok": self.ok,
            "verified": self.verified,
            "problems": self.problems(),
            "loop": self.loop.to_json(),
            "report": self.report.to_json() if self.report else None,
            "language": self.language.to_json() if self.language else None,
            "repairs": [a.to_json() for a in self.repairs],
            "memory_id": self.memory_id,
            "compacted": self.compacted,
            "recalled": list(self.recalled),
            "elapsed": round(self.elapsed, 3),
        }


class Session:
    """Compose recall, tools, modes, verification, repair and memory.

    ``model`` is the same callable :class:`AgentLoop` takes: messages in,
    text out. Everything else is optional; a session with no memory, no
    index and no verifier is a plain agent loop, which is the right
    behaviour for a stateless one-shot call.
    """

    def __init__(
        self,
        model: ModelFn,
        *,
        tools: Optional[ToolRegistry] = None,
        config: Optional[SessionConfig] = None,
        memory: Optional[MemoryStore] = None,
        rag: Optional[RagIndex] = None,
        compactor: Optional[Compactor] = None,
        verifier: Optional[Verifier] = None,
        subagents: Sequence[SubagentSpec] = (),
        orchestrator: Optional[Orchestrator] = None,
    ) -> None:
        self.model = model
        self.tools = tools if tools is not None else ToolRegistry()
        self.config = config or SessionConfig()
        self.memory = memory
        self.rag = rag
        self.compactor = compactor
        self.verifier = verifier
        self.orchestrator = orchestrator
        specs: Dict[str, SubagentSpec] = {}
        for spec in subagents:
            if spec.name in specs:
                raise ValueError(f"duplicate subagent name: {spec.name!r}")
            specs[spec.name] = spec
        if specs:
            # Delegation is added to a *copy*: the caller's registry is shared
            # and must not grow a tool just because it was passed to a session.
            self.tools = self.tools.clone()
            self.orchestrator = orchestrator or Orchestrator(model=model)
            register_delegate_tool(self.tools, self.orchestrator, specs)
        self.subagents = specs
        if self.config.verified and self.verifier is None:
            raise ValueError(
                "Verified Mode needs a Verifier: without one there is no "
                "evidence to check claims against, and 'verified' would be a lie"
            )
        if self.config.remember and self.memory is None:
            # Remembering is opt-in through the store, not a silent no-op.
            self.config = replace(self.config, remember=False)

    # -- prompt assembly -------------------------------------------------

    def _system_prompt(self, task: str, blocks: Sequence[str],
                       system: str = "") -> str:
        parts: List[str] = []
        # A caller-supplied system prompt (an OpenAI/Anthropic client's own
        # instructions) outranks the configured preamble: the client is the
        # one that knows what the conversation is for.
        preamble = (system or self.config.preamble).strip()
        if preamble:
            parts.append(preamble)
        base = default_system_prompt("", self.tools, self.config.mode)
        if base:
            parts.append(base)
        parts.extend(block for block in blocks if block)
        return "\n\n".join(parts)

    def _recall(self, task: str) -> tuple:
        """Query memory and the index; return (blocks, handles)."""
        blocks: List[str] = []
        handles: List[str] = []
        if self.memory is not None:
            block = self.memory.prompt_block(task, k=self.config.memory_k)
            if block:
                blocks.append(block)
                handles.append("memory")
        chunks: List[Chunk] = []
        if self.rag is not None:
            block, chunks = self.rag.context_for(task, k=self.config.rag_k)
            if block:
                blocks.append(block)
                handles.append("rag")
            if chunks and self.verifier is not None:
                for handle, meta in self.rag.citations(chunks).items():
                    self.verifier.add_citation(handle, meta)
        return blocks, handles, chunks

    # -- one run ---------------------------------------------------------

    def run(
        self,
        task: str,
        history: Sequence[Message] = (),
        system: str = "",
    ) -> SessionResult:
        """Run one task. Never raises for a model or tool failure.

        ``system`` replaces the configured ``preamble`` for this run. It is
        how a serving front end honours a client's own system prompt without
        giving up the mode and tool descriptions the loop needs.
        """
        if not isinstance(task, str) or not task.strip():
            raise ValueError("a session needs a non-empty task")
        result = SessionResult(started=time.time())
        # The session owns the system prompt; a system message in the history
        # would be a second, competing instruction set.
        messages = [dict(m) for m in history if m.get("role") != "system"]

        blocks: List[str] = []
        if self.compactor is not None:
            if self.compactor.state.is_empty():
                self.compactor.load()
            if self.compactor.needs_compaction(
                messages, self.config.compact_threshold_chars
            ):
                messages = self.compactor.compact(messages)
                result.compacted = True
            elif not self.compactor.state.is_empty():
                # A previous process left durable state: carry it forward
                # even when this transcript is short.
                blocks.append(self.compactor.state.prompt_block())

        recall_blocks, recalled, _ = self._recall(task)
        blocks.extend(recall_blocks)
        result.recalled = recalled

        config = LoopConfig(
            mode=self.config.mode,
            max_tool_rounds=self.config.max_tool_rounds,
            max_model_calls=self.config.max_model_calls,
            system_prompt=self._system_prompt(task, blocks, system),
            require_tool_call=self.config.require_tool_call,
        )
        loop = AgentLoop(self.tools, self.model, config)
        loop_result = loop.run(task, history=messages)
        result.loop = loop_result
        answer = loop_result.answer

        report, language = self._check(answer)
        result.report, result.language = report, language

        for _ in range(max(0, self.config.max_repairs)):
            problems = self._problems(report, language)
            if not problems:
                break
            try:
                repaired = self.model(
                    build_correction_prompt(answer, "\n".join(problems))
                )
            except Exception as e:  # noqa: BLE001 — a repair crash keeps the answer
                result.repairs.append(
                    CorrectionAttempt(answer="", feedback=str(e),
                                      attempt=len(result.repairs) + 1)
                )
                break
            attempt = CorrectionAttempt(
                answer=repaired, feedback="\n".join(problems),
                attempt=len(result.repairs) + 1,
            )
            result.repairs.append(attempt)
            answer = repaired
            report, language = self._check(answer)
            result.report, result.language = report, language

        result.answer = answer
        if self.config.remember and self.memory is not None:
            entry = self._remember(task, answer, result)
            result.memory_id = entry.id if entry else None
        result.finished = time.time()
        return result

    __call__ = run

    # -- pieces ----------------------------------------------------------

    def _check(self, answer: str) -> tuple:
        report = self.verifier.check_answer(answer) if self.verifier else None
        language = classify_output(answer) if self.config.language_policy else None
        return report, language

    @staticmethod
    def _problems(report: Optional[VerifiedReport],
                  language: Optional[OutputVerdict]) -> List[str]:
        problems: List[str] = []
        if report is not None:
            for claim in report.flagged_claims:
                problems.append(f'- "{claim.text}": {claim.reason}')
        if language is not None and not language.ok:
            problems.append(f"- {language.reason}")
        return problems

    def _remember(self, task: str, answer: str,
                  result: SessionResult) -> Optional[MemoryEntry]:
        text = f"Task: {task.strip()[:300]}"
        if answer.strip():
            text += f"\nOutcome: {answer.strip()[:500]}"
        if not result.ok:
            text += "\nFlagged: " + "; ".join(result.problems())[:300]
        tags = ["session"]
        if not result.ok:
            tags.append("flagged")
        try:
            return self.memory.add(
                text, type=self.config.remember_type, source="session",
                tags=tags,
            )
        except ValueError:
            # A misconfigured memory type must not lose the run's answer.
            return None
