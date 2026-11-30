"""Context compaction that *keeps the work state* and survives a restart.

The requirement is not "fit the transcript into the window". It is: when
the context crosses the threshold, the agent must still know what it is
doing, what it decided, what is still open and what it produced — after a
compaction, and after the process dies and comes back.

A truncated transcript loses all of that. So compaction here is **structured**:

* the transcript is replaced by a :class:`ConversationState` — goal,
  decisions, open questions, artifacts, next action, notes;
* the state is written to **disk**, atomically, so it survives a crash;
* the tail of the conversation (the last few messages) is kept verbatim, so
  the model still has the immediate context;
* on restart, :meth:`Compactor.restore` rebuilds the context from the file
  alone — no in-memory history required.

If a model is supplied, it writes the state (under a strict prompt, parsed
as JSON). If it is not — or if its output cannot be parsed — a deterministic
heuristic builds the state instead. The fallback is not a degradation of
correctness: it is a different, more conservative way of producing the same
shape, and it never invents a decision.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

STATE_VERSION = 1

# How many trailing messages are kept verbatim after a compaction.
DEFAULT_KEEP_LAST = 6

# Heuristic extractors. Deliberately conservative: a phrase has to look
# like a decision to count as one.
_DECISION_RE = re.compile(
    r"^\s*(?:decision|decided|we will|let's|plan)\b[:\s-]+(.+)$", re.IGNORECASE | re.MULTILINE
)
_QUESTION_RE = re.compile(r"^\s*(?:open question|question|unclear|unknown)\b[:\s-]+(.+)$",
                          re.IGNORECASE | re.MULTILINE)
_ARTIFACT_RE = re.compile(r"\b((?:[\w.-]+/)*[\w.-]+\.(?:py|md|json|txt|log|csv|yaml|yml|sh))\b")
_NEXT_RE = re.compile(r"^\s*(?:next|next step|up next|todo)\b[:\s-]+(.+)$",
                      re.IGNORECASE | re.MULTILINE)

# Phrases that look like certainty but are not evidence.
_UNVERIFIED_MARKERS = ("i think", "probably", "maybe", "i believe", "seems like",
                       "presumably", "should be", "might be")


@dataclass
class ConversationState:
    """The durable shape of a conversation.

    This is what replaces the transcript when the context overflows. It is
    deliberately small: goal, decisions, open questions, artifacts, next
    action, notes. A small state is one the model can actually read at the
    start of every turn.
    """

    goal: str = ""
    decisions: List[str] = field(default_factory=list)
    open_questions: List[str] = field(default_factory=list)
    artifacts: List[str] = field(default_factory=list)
    next_action: str = ""
    notes: str = ""
    version: int = STATE_VERSION
    created: float = 0.0
    updated: float = 0.0

    # -- serialization --------------------------------------------------

    def to_json(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "goal": self.goal,
            "decisions": list(self.decisions),
            "open_questions": list(self.open_questions),
            "artifacts": list(self.artifacts),
            "next_action": self.next_action,
            "notes": self.notes,
            "created": self.created,
            "updated": self.updated,
        }

    @classmethod
    def from_json(cls, obj: Dict[str, Any]) -> "ConversationState":
        def _list(key: str) -> List[str]:
            value = obj.get(key) or []
            if isinstance(value, list):
                return [str(v) for v in value if str(v).strip()]
            return []

        def _text(key: str) -> str:
            value = obj.get(key) or ""
            return str(value) if isinstance(value, (str, int, float)) else ""

        try:
            version = int(obj.get("version", STATE_VERSION))
        except (TypeError, ValueError):
            version = STATE_VERSION
        return cls(
            goal=_text("goal"),
            decisions=_list("decisions"),
            open_questions=_list("open_questions"),
            artifacts=_list("artifacts"),
            next_action=_text("next_action"),
            notes=_text("notes"),
            version=version,
            created=float(obj.get("created") or 0.0),
            updated=float(obj.get("updated") or 0.0),
        )

    # -- merging --------------------------------------------------------

    def merge(self, other: "ConversationState") -> "ConversationState":
        """Fold a newer state into this one, keeping the history.

        Decisions accumulate (the newest wins on a duplicate); the goal is
        replaced only if the newer one says something.
        """
        merged = ConversationState(
            goal=other.goal or self.goal,
            decisions=_merge_unique(self.decisions, other.decisions),
            open_questions=_merge_unique(self.open_questions, other.open_questions),
            artifacts=_merge_unique(self.artifacts, other.artifacts),
            next_action=other.next_action or self.next_action,
            notes=other.notes or self.notes,
            version=STATE_VERSION,
            created=self.created or other.created,
            updated=other.updated or self.updated,
        )
        return merged

    # -- rendering ------------------------------------------------------

    def prompt_block(self) -> str:
        """The state, rendered for the prompt."""
        lines = ["[conversation state]"]
        if self.goal:
            lines.append(f"Goal: {self.goal}")
        if self.decisions:
            lines.append("Decisions:")
            lines += [f"- {d}" for d in self.decisions]
        if self.open_questions:
            lines.append("Open questions:")
            lines += [f"- {q}" for q in self.open_questions]
        if self.artifacts:
            lines.append("Artifacts:")
            lines += [f"- {a}" for a in self.artifacts]
        if self.next_action:
            lines.append(f"Next action: {self.next_action}")
        if self.notes:
            lines.append(f"Notes: {self.notes}")
        return "\n".join(lines)

    def is_empty(self) -> bool:
        return not (self.goal or self.decisions or self.open_questions
                    or self.artifacts or self.next_action or self.notes)


def _merge_unique(old: Sequence[str], new: Sequence[str]) -> List[str]:
    """Append the new items, skipping exact duplicates (case-insensitive)."""
    out = list(old)
    seen = {s.strip().lower() for s in out}
    for item in new:
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out


# ---------------------------------------------------------------------------
# State construction
# ---------------------------------------------------------------------------

StateFn = Callable[[Sequence[Dict[str, str]], ConversationState], ConversationState]


def heuristic_state(messages: Sequence[Dict[str, str]],
                    previous: Optional[ConversationState] = None) -> ConversationState:
    """Build a state from the transcript without a model.

    The heuristic is conservative on purpose: it copies the goal from the
    first user message, collects explicit "decision:" / "next:" lines, and
    lists the file paths that were mentioned. It never guesses.
    """
    previous = previous or ConversationState()
    texts = [(m.get("role", ""), str(m.get("content", ""))) for m in messages]
    user_texts = [c for r, c in texts if r == "user" and c.strip()]

    goal = previous.goal
    if not goal and user_texts:
        goal = user_texts[0].strip().splitlines()[0][:400]

    decisions = list(previous.decisions)
    questions = list(previous.open_questions)
    artifacts = list(previous.artifacts)
    next_action = previous.next_action

    for _role, content in texts:
        for match in _DECISION_RE.finditer(content):
            decisions.append(match.group(1).strip()[:300])
        for match in _QUESTION_RE.finditer(content):
            questions.append(match.group(1).strip()[:300])
        for match in _NEXT_RE.finditer(content):
            next_action = match.group(1).strip()[:300]
        for match in _ARTIFACT_RE.finditer(content):
            artifacts.append(match.group(1))

    return ConversationState(
        goal=goal,
        decisions=_merge_unique([], decisions),
        open_questions=_merge_unique([], questions),
        artifacts=_merge_unique([], artifacts),
        next_action=next_action,
        notes=previous.notes,
        created=previous.created or time.time(),
        updated=time.time(),
    )


STATE_PROMPT = """You are compacting an agent conversation into a structured state.
Return ONLY a JSON object with these keys:
{"goal": "string", "decisions": ["string"], "open_questions": ["string"],
 "artifacts": ["string"], "next_action": "string", "notes": "string"}
Keep only what was actually decided or established. Do not invent facts.
List file paths under artifacts. If something is unresolved, put it in
open_questions."""


def model_state(model: Callable[[List[Dict[str, str]]], str],
                messages: Sequence[Dict[str, str]],
                previous: Optional[ConversationState] = None,
                max_chars: int = 12000) -> ConversationState:
    """Ask a model for the state, falling back to the heuristic.

    The model's output must parse as JSON with the expected keys; if it does
    not, the heuristic's state is used instead. A compaction that loses
    information is worse than one that is merely terse, so the fallback is
    always available.
    """
    previous = previous or ConversationState()
    transcript = "\n".join(
        f"[{m.get('role', '?')}] {str(m.get('content', ''))[:2000]}"
        for m in messages
    )[-max_chars:]
    request = [
        {"role": "system", "content": STATE_PROMPT},
        {"role": "user", "content": transcript},
    ]
    try:
        raw = model(request)
    except Exception:
        return heuristic_state(messages, previous)
    if not isinstance(raw, str):
        return heuristic_state(messages, previous)
    try:
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("no JSON object")
        obj = json.loads(raw[start:end + 1])
        if not isinstance(obj, dict):
            raise ValueError("not an object")
    except (ValueError, json.JSONDecodeError):
        return heuristic_state(messages, previous)

    parsed = ConversationState.from_json(obj)
    parsed.created = previous.created or time.time()
    parsed.updated = time.time()
    return previous.merge(parsed) if not previous.is_empty() else parsed


# ---------------------------------------------------------------------------
# The compactor
# ---------------------------------------------------------------------------


class Compactor:
    """Compact a conversation, and keep the state on disk.

    The state file is the point: after a compaction, a *new* process can
    call :meth:`restore` and get the working context back. The write is
    atomic (temp file + ``os.replace``), so a crash mid-write cannot leave
    a half-written state behind.
    """

    def __init__(
        self,
        state_path: str,
        keep_last: int = DEFAULT_KEEP_LAST,
        model: Optional[Callable[[List[Dict[str, str]]], str]] = None,
    ) -> None:
        if keep_last < 0:
            raise ValueError("keep_last must be >= 0")
        self.state_path = state_path
        self.keep_last = keep_last
        self.model = model
        self.state = ConversationState()

    # -- persistence ----------------------------------------------------

    def load(self) -> Optional[ConversationState]:
        """Load the saved state, if any. A corrupt file yields ``None``."""
        if not os.path.exists(self.state_path):
            return None
        try:
            with open(self.state_path, "r", encoding="utf-8") as fh:
                obj = json.load(fh)
            if not isinstance(obj, dict):
                return None
            self.state = ConversationState.from_json(obj)
            return self.state
        except (OSError, json.JSONDecodeError):
            return None

    def save(self, state: Optional[ConversationState] = None) -> ConversationState:
        """Write the state atomically."""
        if state is not None:
            self.state = state
        directory = os.path.dirname(os.path.abspath(self.state_path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        handle, tmp_path = tempfile.mkstemp(dir=directory or ".", prefix=".state-", suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as fh:
                json.dump(self.state.to_json(), fh, ensure_ascii=False, indent=2, sort_keys=True)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.state_path)
        except BaseException:
            # Never let the cleanup mask the real failure: an unlink that
            # raises (a read-only or vanished temp dir) would otherwise
            # replace the json/fsync error the caller needs to see.
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass
            raise
        return self.state

    # -- compacting -----------------------------------------------------

    def compact(self, messages: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
        """Compact a transcript and return the new context.

        The returned context is: the system message (if any), a state
        block, and the last ``keep_last`` messages verbatim. The caller
        feeds it back into the loop as if it were the whole conversation.
        """
        previous = self.state
        if self.model is not None:
            new_state = model_state(self.model, messages, previous)
        else:
            new_state = heuristic_state(messages, previous)
        # The newer state wins on goal/next-action; decisions accumulate.
        self.state = previous.merge(new_state) if not previous.is_empty() else new_state
        self.save()

        rebuilt: List[Dict[str, str]] = []
        system = [m for m in messages if m.get("role") == "system"]
        rebuilt.extend(dict(m) for m in system[:1])
        if not self.state.is_empty():
            rebuilt.append({"role": "user", "content": self.state.prompt_block()})
        tail = [m for m in messages if m.get("role") != "system"]
        if self.keep_last:
            rebuilt.extend(dict(m) for m in tail[-self.keep_last:])
        return rebuilt

    def restore(self, messages: Optional[Sequence[Dict[str, str]]] = None) -> List[Dict[str, str]]:
        """Rebuild the context from the saved state (after a restart).

        With no messages, the restored context is the system message (if
        the caller passes one) plus the state block — enough for the agent
        to know what it was doing without the original transcript.
        """
        state = self.load()
        if state is None:
            state = self.state
        rebuilt: List[Dict[str, str]] = []
        if messages:
            rebuilt.extend(dict(m) for m in messages if m.get("role") == "system")
        if not state.is_empty():
            rebuilt.append({"role": "user", "content": state.prompt_block()})
        return rebuilt

    def needs_compaction(self, messages: Sequence[Dict[str, str]],
                         threshold_chars: int) -> bool:
        """Whether a transcript has grown past the compaction threshold."""
        if threshold_chars <= 0:
            return False
        total = sum(len(str(m.get("content", ""))) for m in messages)
        return total > threshold_chars


def unverified_markers(text: str) -> List[str]:
    """Phrases in ``text`` that hedge a claim without evidence.

    Used by Verified Mode to flag a claim rather than pass it silently.
    """
    lowered = (text or "").lower()
    return [marker for marker in _UNVERIFIED_MARKERS if marker in lowered]
