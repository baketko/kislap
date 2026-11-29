"""Self-correction: a bounded retry, a critique, and an honest escalation.

A small model gets things wrong. The harness's job is not to pretend
otherwise but to give it a **bounded** chance to fix its work and then to
say plainly that it could not.

The escalation ladder is fixed:

1. **Retry** — the failure (a tool error, a failing test, a reviewer's
   objection) is put back in front of the model, together with the
   previous attempt. At most ``max_retries`` times: an unbounded retry
   loop is how a small model burns a quota on the same mistake.
2. **Critique** — a separate pass (Boost mode) looks at the attempt
   against explicit criteria and returns a verdict.
3. **Escalate** — if it still does not pass, the answer is not a confident
   guess; it is an explicit statement of what could not be verified and
   why.

Every step is recorded, so a run that ended in an escalation shows exactly
how it got there.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

ModelFn = Callable[[List[Dict[str, str]]], str]

CORRECTION_SYSTEM = (
    "Your previous attempt was wrong. Here is the failure feedback. "
    "Produce a corrected answer. Do not repeat the failure. If the feedback "
    "does not contain enough information to fix the problem, say exactly what "
    "is missing instead of guessing."
)

CRITIQUE_SYSTEM = (
    "You are reviewing another attempt. Judge it against the criteria. "
    "Answer with JSON: {\"verdict\": \"ok\" | \"needs_work\", \"reason\": \"...\", "
    "\"suggestion\": \"...\"}. Be strict: a claim without evidence is needs_work."
)

ESCALATION_TEMPLATE = (
    "I could not verify this: {reason}\n"
    "What I tried: {attempts}\n"
    "What is needed to finish it: {needed}"
)


@dataclass
class CorrectionAttempt:
    """One attempt at the task."""

    answer: str
    feedback: str = ""
    attempt: int = 1

    def to_json(self) -> Dict[str, Any]:
        return {"answer": self.answer, "feedback": self.feedback, "attempt": self.attempt}


@dataclass
class Critique:
    """The verdict of the critique pass."""

    verdict: str = "needs_work"
    reason: str = ""
    suggestion: str = ""

    @property
    def ok(self) -> bool:
        return self.verdict == "ok"

    def to_json(self) -> Dict[str, Any]:
        return {"verdict": self.verdict, "reason": self.reason, "suggestion": self.suggestion}


@dataclass
class CorrectionResult:
    """The outcome of the whole ladder."""

    answer: str = ""
    attempts: List[CorrectionAttempt] = field(default_factory=list)
    critique: Optional[Critique] = None
    escalated: bool = False
    escalation_reason: str = ""

    @property
    def attempt_count(self) -> int:
        return len(self.attempts)

    def to_json(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "attempts": [a.to_json() for a in self.attempts],
            "critique": self.critique.to_json() if self.critique else None,
            "escalated": self.escalated,
            "escalation_reason": self.escalation_reason,
        }


def build_correction_prompt(previous: str, feedback: str) -> List[Dict[str, str]]:
    """The prompt that puts the failure back in front of the model."""
    return [
        {"role": "system", "content": CORRECTION_SYSTEM},
        {"role": "user", "content": f"Previous attempt:\n{previous}\n\n"
                                    f"Failure feedback:\n{feedback}\n\n"
                                    f"Corrected answer:"},
    ]


def parse_critique(raw: str) -> Critique:
    """Parse a critique response, falling back to a strict default.

    A critique that cannot be parsed is treated as ``needs_work`` — the
    safe direction: an unreadable review never turns into a pass.
    """
    if not isinstance(raw, str) or not raw.strip():
        return Critique(verdict="needs_work", reason="the critique was empty")
    text = raw.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start:end + 1])
            if isinstance(obj, dict):
                verdict = str(obj.get("verdict") or "needs_work").strip().lower()
                if verdict not in ("ok", "needs_work"):
                    verdict = "needs_work"
                return Critique(
                    verdict=verdict,
                    reason=str(obj.get("reason") or ""),
                    suggestion=str(obj.get("suggestion") or ""),
                )
        except (ValueError, json.JSONDecodeError):
            pass
    return Critique(verdict="needs_work", reason="the critique could not be parsed",
                    suggestion=text[:300])


def critique(answer: str, criteria: str,
             model: ModelFn) -> Critique:
    """Ask a model to judge an attempt against criteria."""
    messages = [
        {"role": "system", "content": CRITIQUE_SYSTEM},
        {"role": "user", "content": f"Criteria:\n{criteria}\n\nAttempt:\n{answer}"},
    ]
    try:
        raw = model(messages)
    except Exception as e:  # noqa: BLE001
        return Critique(verdict="needs_work", reason=f"the critique failed: {e}")
    return parse_critique(raw)


def escalation(reason: str, attempts: Sequence[CorrectionAttempt],
               needed: str = "") -> str:
    """The explicit "I could not verify this" answer."""
    summary = "; ".join(
        f"attempt {a.attempt}: {a.feedback[:120]}" for a in attempts
    ) or "no attempt could be made"
    return ESCALATION_TEMPLATE.format(reason=reason, attempts=summary, needed=needed)


def correct(
    task: str,
    model: ModelFn,
    feedback: str = "",
    initial_answer: str = "",
    max_retries: int = 1,
    criteria: str = "",
    critic: Optional[ModelFn] = None,
    needed: str = "",
) -> CorrectionResult:
    """Run the correction ladder for one task.

    ``initial_answer`` is a failed attempt the caller already has. The
    ladder always makes a **fresh** attempt first; if the caller supplied
    feedback (or a critic says the attempt is not good enough), it then
    makes up to ``max_retries`` correction attempts, each one shown the
    previous attempt *and* the failure feedback. If the attempts still do
    not pass, the result is an explicit escalation — never the last
    attempt dressed up as a success.
    """
    result = CorrectionResult()
    previous = ""
    needs_correction = bool(feedback) or bool(criteria and critic is not None)
    total = (max(1, max_retries + 1) if needs_correction else 1)

    for index in range(total):
        if index == 0:
            messages = [{"role": "user", "content": task}]
        else:
            messages = build_correction_prompt(previous, feedback)
            if initial_answer and initial_answer != previous:
                messages[-1]["content"] += (f"\n\nEarlier failed attempt:\n"
                                           f"{initial_answer}")
        try:
            answer = model(messages)
        except Exception as e:  # noqa: BLE001
            result.attempts.append(CorrectionAttempt(answer="", feedback=str(e),
                                                     attempt=index + 1))
            result.escalated = True
            result.escalation_reason = f"the model failed: {type(e).__name__}: {e}"
            result.answer = escalation(result.escalation_reason, result.attempts, needed)
            return result

        attempt = CorrectionAttempt(answer=answer, feedback=feedback, attempt=index + 1)
        result.attempts.append(attempt)
        previous = answer

        if criteria and critic is not None:
            review = critique(answer, criteria, critic)
            result.critique = review
            if review.ok:
                result.answer = answer
                return result
            feedback = f"{review.reason}\n{review.suggestion}".strip()
            continue

        if feedback and index + 1 < total:
            # The caller told us this failed: try once more with the
            # feedback in hand.
            continue

        result.answer = answer
        return result

    result.escalated = True
    result.escalation_reason = (result.critique.reason if result.critique
                                else "the attempts did not pass the criteria")
    result.answer = escalation(result.escalation_reason, result.attempts, needed)
    return result


def self_check(task: str, model: ModelFn, check: Callable[[str], bool],
               max_retries: int = 1) -> CorrectionResult:
    """Correct until a *programmatic* check passes.

    This is the case where the harness itself knows the answer is wrong —
    a test failed, a file is missing, a command exited non-zero — so no
    critic model is needed: the check is the critic.

    The argument order matches :func:`correct` — the task first, the
    model second — so the two entry points can be swapped without
    thinking about it.
    """
    result = CorrectionResult()
    previous = ""
    feedback = ""
    for index in range(max(1, max_retries + 1)):
        messages = (build_correction_prompt(previous, feedback)
                    if previous else [{"role": "user", "content": task}])
        try:
            answer = model(messages)
        except Exception as e:  # noqa: BLE001
            result.attempts.append(CorrectionAttempt(answer="", feedback=str(e),
                                                     attempt=index + 1))
            result.escalated = True
            result.escalation_reason = f"the model failed: {type(e).__name__}: {e}"
            result.answer = escalation(result.escalation_reason, result.attempts)
            return result
        result.attempts.append(CorrectionAttempt(answer=answer, feedback=feedback,
                                                 attempt=index + 1))
        try:
            passed = bool(check(answer))
        except Exception as e:  # noqa: BLE001
            passed = False
            feedback = f"the check itself failed: {e}"
            continue
        if passed:
            result.answer = answer
            return result
        feedback = "the check still failed; fix the answer and try again"
        previous = answer

    result.escalated = True
    result.escalation_reason = "the check never passed"
    result.answer = escalation(result.escalation_reason, result.attempts)
    return result
