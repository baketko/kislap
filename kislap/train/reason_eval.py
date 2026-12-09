"""Score a checkpoint on reasoning problems whose answers are *computed*.

Why this module exists
----------------------
``cot_seed`` builds training data from a solver, so the same generator can
produce problems the student never saw — with answers that are right by
construction. That is what makes the first reasoning number a measurement
instead of an impression: the grader does not trust the model's prose, it
compares the number the model emitted against the number the solver
computed.

The hard part is not the comparison, it is telling three different failures
apart, because they need three different fixes:

* ``no_answer`` — the model never closed its thinking block (or emitted
  nothing). That is a **format/length** problem: more steps, longer budget,
  or the thinking block was never taught.
* ``no_number`` / ``incomplete`` — the model answered in words the grader
  could not read. That is a **grading** problem, not necessarily a model
  problem, and it is why this counter exists next to the accuracy: a low
  accuracy that is really a parse failure would send someone to retrain when
  they should fix the reader.
* ``wrong`` — the model produced a number, and the number is not the one the
  solver computed. *That* is the reasoning failure.

A grader that folded all three into "accuracy" would report a regression for
a truncated answer and for a differently-worded right answer, and neither is
a reasoning regression. The counts are reported separately for that reason.

This module is pure stdlib and takes the generator as a callable, so the
whole scoring path is testable on a phone with no torch, no tokenizer and no
GPU — the kernel passes the real model in.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, Iterable, List, Sequence

from kislap.core.modes import split_thinking

#: Kinds whose answer is a single integer.
NUMERIC_KINDS = frozenset({"arith", "rate"})

_INT = re.compile(r"-?\d+")
_ASSIGN = re.compile(r"\b([A-Z][a-z]+)\s+has\s+the\s+([a-z]+)\b")


def answer_of(raw: str) -> str:
    """The assistant's answer, with the thinking block removed.

    ``split_thinking`` is the runtime's own parser: an unterminated block
    comes back as "all thinking", which is exactly the signal that the model
    was cut off mid-reasoning rather than that it answered wrongly.
    """
    _thinking, answer = split_thinking(str(raw or ""))
    return answer.strip()


def numbers(text: str) -> List[int]:
    """Every integer in ``text``, in order, thousands separators removed."""
    return [int(m) for m in _INT.findall(str(text or "").replace(",", ""))]


def assignments(text: str) -> Dict[str, str]:
    """Every ``Name has the pet`` claim in ``text`` (last claim wins)."""
    found: Dict[str, str] = {}
    for name, pet in _ASSIGN.findall(str(text or "")):
        found[name] = pet
    return found


def score(kind: str, expected: str, raw: str) -> Dict[str, Any]:
    """One problem: the model's raw output against the computed answer.

    ``status`` is the diagnosis (``correct``/``wrong``/``no_answer``/
    ``no_number``/``incomplete``/``bad_expected``); ``ok`` is only true for
    ``correct`` so a caller cannot accidentally count a parse failure as a
    pass.
    """
    answer = answer_of(raw)
    expected = str(expected or "").strip()
    result: Dict[str, Any] = {"kind": str(kind), "expected": expected,
                              "answer": answer, "ok": False}
    if not expected:
        result["status"] = "bad_expected"
        return result
    if not answer:
        result["status"] = "no_answer"
        return result

    if str(kind) in NUMERIC_KINDS:
        want = numbers(expected)
        got = numbers(answer)
        result["got"] = got[-1] if got else None
        if not want:
            result["status"] = "bad_expected"
        elif not got:
            result["status"] = "no_number"
        elif got[-1] == want[-1]:
            result["status"] = "correct"
            result["ok"] = True
        else:
            result["status"] = "wrong"
        return result

    want_map = assignments(expected)
    got_map = assignments(answer)
    result["missing"] = sorted(name for name in want_map if name not in got_map)
    result["got"] = got_map
    if not want_map:
        result["status"] = "bad_expected"
    elif result["missing"]:
        # The model named some people and not others: unreadable as an
        # answer, and not the same failure as naming the wrong pets.
        result["status"] = "incomplete"
    elif all(got_map[name] == pet for name, pet in want_map.items()):
        result["status"] = "correct"
        result["ok"] = True
    else:
        result["status"] = "wrong"
    return result


def thinking_steps(raw: str) -> int:
    """How many numbered steps the thinking block carries (0 = none).

    A shape metric, not a correctness metric: it says whether the model is
    reasoning at all before it answers, which is the first thing to check
    when ``no_answer`` is high and ``wrong`` is not.
    """
    thinking, _answer = split_thinking(str(raw or ""))
    return len(re.findall(r"(?m)^\s*\d+[.)]\s", thinking))


def run(cases: Sequence[Dict[str, str]],
        generate: Callable[[Dict[str, str]], str]) -> List[Dict[str, Any]]:
    """Generate an answer per case and score it.

    A generation that raises is recorded as ``status="error"`` with the
    exception type, not as a wrong answer: an OOM or a stopped session is an
    infrastructure failure, and counting it as a model failure is how a
    broken run gets reported as a bad model.
    """
    rows: List[Dict[str, Any]] = []
    for case in cases:
        try:
            raw = generate(case)
        except Exception as exc:  # noqa: BLE001 — the status is the report
            rows.append({"kind": str(case.get("kind", "")),
                         "expected": str(case.get("answer", "")),
                         "answer": "", "ok": False, "status": "error",
                         "error": type(exc).__name__})
            continue
        row = score(str(case.get("kind", "")), str(case.get("answer", "")), raw)
        row["steps"] = thinking_steps(raw)
        rows.append(row)
    return rows


def summarize(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Counts per status, overall and per kind, plus the two accuracy views.

    ``accuracy`` is over every problem (a model that never answers scores 0,
    which is the honest number). ``accuracy_answered`` is over the problems
    the grader could read, so a formatting problem stays visibly separate
    from a reasoning problem.
    """
    rows = list(rows)
    keys = ("correct", "wrong", "no_answer", "no_number", "incomplete",
            "bad_expected", "error")
    total = {k: 0 for k in keys}
    per_kind: Dict[str, Dict[str, int]] = {}
    steps = 0
    for row in rows:
        status = str(row.get("status", "error"))
        total[status] = total.get(status, 0) + 1
        kind = str(row.get("kind", ""))
        bucket = per_kind.setdefault(kind, {k: 0 for k in keys})
        bucket[status] = bucket.get(status, 0) + 1
        steps += int(row.get("steps", 0) or 0)
    n = len(rows)
    answered = n - total.get("no_answer", 0) - total.get("error", 0) \
        - total.get("bad_expected", 0)
    return {
        "problems": n,
        "accuracy": round(total.get("correct", 0) / n, 4) if n else 0.0,
        "accuracy_answered": (round(total.get("correct", 0) / answered, 4)
                              if answered > 0 else 0.0),
        "answered": answered,
        "statuses": total,
        "per_kind": per_kind,
        "mean_steps": round(steps / n, 2) if n else 0.0,
    }
