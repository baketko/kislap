"""Trajectory → SFT training example, with the anti-slop quality bar.

Why this module exists
----------------------
The owner's bar: the model must learn **real-world complex tasks**, not
basic AI slop. Slop comes from three sources, and this module blocks all
three:

1. **No verification signal** — every trajectory must carry at least one
   *real* check that ran and passed (a test run, a sandbox exit, a resolved
   citation). A trajectory whose outcome nobody measured is not training
   data; it is a story.
2. **Wrong wire format** — the rendered text is the exact chat template the
   runtime speaks (``chat_ids``): the same role tokens, the same
   ``<|tool_call|>`` dialect (re-parsed with the *runtime's own parser*),
   the same mode control block. A train/serve format drift would teach a
   dialect the harness never parses.
3. **Unlicensed teachers** — the ``teacher`` field goes through
   :mod:`kislap.train.teachers` (the Llama clause is enforced by refusal,
   not by prose).

A trajectory that fails validation is **refused, loudly** — the same
discipline the data kernels apply to a missing source.

The trajectory shape (what the harness records)
-----------------------------------------------
``SessionResult.to_json()`` plus provenance::

    {
      "id": "t-0001", "class": "agentic_task", "mode": "think",
      "task": "read these files, fix the failing test, explain the change",
      "system": "<the exact prompt the harness built>",
      "teacher": "google/gemma-3-27b-it",
      "turns": [
        {"role": "assistant", "thinking": "…", "tool_calls": [{"tool": …, "args": …, "id": "t1"}]},
        {"role": "tool_result", "payload": {"id": "t1", "tool": …, "ok": true, "content": …}},
        …
      ],
      "answer": "…",
      "checks": [{"name": "unittest test_mathutil", "ok": true}]
    }
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from kislap.core.modes import MODES
from kislap.core.tools import (
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_RESULT_CLOSE,
    TOOL_RESULT_OPEN,
    parse_calls,
)
from kislap.infer.chat import ROLE_TOKENS
from kislap.train.teachers import teacher_allowed

ASST = ROLE_TOKENS["assistant"]
SYS = ROLE_TOKENS["system"]
TOOL = ROLE_TOKENS["tool"]
USER = ROLE_TOKENS["user"]

#: Tool rounds a class must show to count as *that behavior* at all. A
#: "terminal" example with zero terminal calls is a label, not a skill.
CLASS_MIN_TOOL_ROUNDS: Dict[str, int] = {
    "agentic_task": 2,
    "terminal": 1,
    "rag": 1,
    "memory": 0,
    "delegate": 1,
    "mode_discipline": 0,
    "language": 0,
    # The repo-map task must consult the symbol index before reading the
    # files: a model that greps the directory itself has not demonstrated the
    # capability, it has demonstrated ``ls``.
    "repomap": 1,
    # The recovery task's whole point is the failed first attempt, so it must
    # have tried something before it succeeded.
    "recovery": 2,
    # Reasoning examples are tool-less by design: the capability is the
    # trace between the question and the answer, not a tool round. Their
    # check is the solver that produced the answer (see cot_seed).
    "reasoning": 0,
}

#: Classes whose answer must **cite** the evidence the tool returned.
#:
#: For the other classes the evidence is a *check* that ran (the suite
#: passed, the file was written, the command returned a number), and the
#: claim-level verdict is informational. For RAG and memory the citation
#: *is* the capability: an answer that states a retrieved fact without
#: naming its handle is exactly the failure this class exists to prevent
#: (audit 14).
CLASS_REQUIRE_VERIFIED = frozenset({"rag", "memory"})

_MAX_MALFORMED_CALLS = 2


def _turn_tool_ids(turn: Dict[str, Any]) -> List[str]:
    return [str(call.get("id", "")) for call in turn.get("tool_calls", [])]


def validate(t: Dict[str, Any]) -> List[str]:
    """Every reason the trajectory must not enter the SFT set (empty = ok)."""
    issues: List[str] = []
    where = f"[{t.get('id', '?')}]"

    # A run whose model crashed is diagnosed as a crash, FIRST — before any
    # behavioural complaint. Otherwise the empty thinking block and the zero
    # tool rounds get blamed on the teacher ("answered blind", "a label, not
    # the behavior"), which is a false diagnosis for a dead endpoint and
    # sends an operator hunting a behaviour problem that is an availability
    # problem (audit track 13).
    stop_reason = str(t.get("stop_reason") or (t.get("loop") or {}).get("stop_reason") or "")
    if stop_reason == "model_error":
        detail = str(t.get("model_error") or "the model call raised")
        issues.append(
            f"{where} the teacher CRASHED (stop_reason=model_error): "
            f"{detail[:200]} — fix availability before reading any "
            "behavioural complaint below")
        return issues

    teacher = str(t.get("teacher", ""))
    # The offline stand-in proves the harness-to-SFT plumbing and is NOT a
    # teacher. ``teachers.py`` keeps it on the *license* allowlist so a
    # factory run can pass the license check without credentials; this is the
    # matching *set* gate that stops it from ever being training data. The
    # two must both exist: without this one, the allowlist entry is a hole,
    # and a shipped SFT set containing scripted trajectories is exactly the
    # "basic AI slop" the owner barred (audit track 13).
    if teacher == "scripted-offline":
        issues.append(
            f"{where} teacher 'scripted-offline' is an offline pipeline proof, "
            "not a teacher — it must never enter a shipped SFT set")
        return issues

    ok, reason = teacher_allowed(teacher)
    if not ok:
        issues.append(f"{where} teacher: {reason}")

    mode = str(t.get("mode", "think"))
    if mode not in MODES:
        issues.append(f"{where} unknown mode {mode!r}")
        return issues
    thinking = str(t.get("loop", {}).get("thinking", "") or "")
    if mode == "flash" and thinking:
        issues.append(f"{where} flash must not carry a thinking block")
    if mode in ("think", "boost") and not thinking.strip():
        # Before this, the message was "must think, not answer blind" for a
        # run that never got to answer at all. The stop reason says which
        # happened, and the two need different fixes (audit 14).
        stop = str(t.get("stop_reason")
                   or (t.get("loop") or {}).get("stop_reason") or "")
        if stop and stop != "answer":
            issues.append(
                f"{where} the teacher never finished (stop_reason={stop}) — "
                "this is not an answer-blind run")
        else:
            issues.append(
                f"{where} {mode} must think (bounded), not answer blind")

    loop = t.get("loop", {}) or {}
    malformed = int(loop.get("malformed_calls", 0) or 0)
    if malformed > _MAX_MALFORMED_CALLS:
        issues.append(
            f"{where} {malformed} malformed calls exceeds {_MAX_MALFORMED_CALLS}")

    # Wire consistency: every call id must get exactly one result.
    #
    # Two kinds of result carry no usable id, and they are different:
    #
    # * a result with an ``error`` and an empty id is a **parse error** — the
    #   harness could not read the call, so there was never an id to pair.
    #   Counting it as an unpaired result produced a false "tool ids do not
    #   pair" complaint (audit 14).
    # * a result with an empty id and **no** error is a call the teacher
    #   wrote without an id. It pairs with the empty id of that call.
    call_ids: List[str] = []
    result_ids: List[str] = []
    for turn in t.get("turns", []):
        if turn.get("role") == "assistant":
            call_ids.extend(_turn_tool_ids(turn))
        elif turn.get("role") == "tool_result":
            payload = turn.get("payload", {})
            if "id" not in payload:
                continue
            call_id = str(payload["id"])
            if not call_id and payload.get("error"):
                continue  # a parse error, not a result
            result_ids.append(call_id)
    if sorted(call_ids) != sorted(result_ids):
        issues.append(
            f"{where} tool ids do not pair: calls={sorted(call_ids)} "
            f"results={sorted(result_ids)}")

    rounds = int(loop.get("tool_rounds", len(call_ids)) or len(call_ids))
    need = CLASS_MIN_TOOL_ROUNDS.get(str(t.get("class", "")), 0)
    if rounds < need:
        issues.append(
            f"{where} class {t.get('class')!r} needs ≥{need} tool rounds, "
            f"has {rounds} — it is a label, not the behavior")

    checks = t.get("checks", []) or []
    if not any(bool(c.get("ok")) for c in checks):
        issues.append(
            f"{where} no *passed* check — an unmeasured outcome is a story, "
            "not training data")
    for c in checks:
        if not c.get("name") or "ok" not in c:
            issues.append(f"{where} a check needs a name and an ok flag")

    # The answer must be the one the recorded turns produced. The
    # distillation path runs with no repair round, so the answer and the
    # turns always belong to the same transcript (audit 14).
    verification = t.get("verification") or {}
    if int(verification.get("repairs", 0) or 0) > 0:
        flagged = "; ".join(str(f) for f in verification.get("flagged", []))
        issues.append(
            f"{where} the teacher's own answer failed the evidence check and "
            f"was replaced by a repair round ({flagged[:200]}) — a repaired "
            "answer under the original turns is a transcript that never "
            "happened")

    # For the classes whose capability *is* citing evidence, the answer has
    # to name the handle the tool gave it. The tools now return that handle
    # in the verifier's own syntax, so an answer without it is a teacher
    # that did not do the task — not a stylistic difference.
    if str(t.get("class", "")) in CLASS_REQUIRE_VERIFIED:
        if not bool(verification.get("verified", False)):
            flagged = "; ".join(str(f) for f in verification.get("flagged", []))
            issues.append(
                f"{where} the answer cites no evidence ({flagged[:200]}) — "
                "this class is about naming the handle the tool returned")

    answer = str(t.get("answer", "") or loop.get("answer", "") or "")
    if not answer.strip():
        issues.append(f"{where} empty answer")
    if not str(t.get("system", "")).strip():
        issues.append(f"{where} empty system prompt — the runtime always has one")
    return issues


def render(t: Dict[str, Any]) -> str:
    """The exact training text, byte-comparable to what ``chat_ids`` builds.

    No separator is injected anywhere: the runtime concatenates role tokens
    and encoded content directly, so the SFT text must too. The tool-call
    block is re-parsed with the runtime's own parser — if it cannot round-
    trip, the example is broken no matter how it looks.
    """
    mode = str(t.get("mode", "think"))
    user_text = str(t.get("task", ""))
    if mode != "think":
        # The mode travels as a control block in the prompt (modes.py);
        # think is the default and needs no marker.
        user_text = f"<|mode:{mode}|>\n{user_text}"

    parts: List[str] = ["<|bos|>", f"{SYS}{t.get('system', '')}<|eos|>",
                        f"{USER}{user_text}<|eos|>"]
    turns = list(t.get("turns", []))
    # The **last** assistant turn is the answer turn: the same message whose
    # raw text is appended below. Rendering it twice — once as a turn with
    # only its thinking, once as the answer — taught the student to emit a
    # thinking-only message and *then* a second message with the answer,
    # which is not what the runtime ever shows (the runtime renders each
    # message once, and ``chat_ids`` is the byte-for-byte reference).
    # Audit 14: found by rendering a live trajectory and reading the tail.
    if (turns and turns[-1].get("role") == "assistant"
            and not (turns[-1].get("tool_calls") or [])):
        turns = turns[:-1]
    for turn in turns:
        if turn.get("role") == "assistant":
            content = ""
            thinking = str(turn.get("thinking", "") or "")
            if thinking:
                content += f"<|think|>{thinking}</|think|>"
            calls = turn.get("tool_calls", []) or []
            if calls:
                lines = "\n".join(
                    json.dumps({"tool": c.get("tool", ""),
                                "args": c.get("args", {}),
                                "id": c.get("id", "")},
                               ensure_ascii=False)
                    for c in calls)
                content += f"{TOOL_CALL_OPEN}\n{lines}\n{TOOL_CALL_CLOSE}"
            parts.append(f"{ASST}{content}<|eos|>")
        elif turn.get("role") == "tool_result":
            payload = turn.get("payload", {})
            # The runtime's own ``chat_ids`` does NOT prepend the tool role
            # token for a tool message — the block already carries
            # ``<|tool_result|>…<|/tool_result|>`` (see its comment in
            # kislap/infer/chat.py). Rendering the role token on top produced
            # a **doubled** open fence, i.e. a train/serve drift: the model
            # would have learned to expect a marker the harness never sends
            # (audit track 13, caught while rendering the first live Nemotron
            # trajectory). Render exactly what the wire carries.
            block = f"{TOOL_RESULT_OPEN}{json.dumps(payload, ensure_ascii=False)}{TOOL_RESULT_CLOSE}"
            parts.append(f"{block}<|eos|>")
    parts.append(f"{ASST}{t.get('answer', '')}<|eos|>")
    return "".join(parts)


def roundtrip_ok(t: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Re-parse every rendered assistant turn with the runtime's parser."""
    errors: List[str] = []
    for turn in t.get("turns", []):
        if turn.get("role") != "assistant":
            continue
        content = ""
        thinking = str(turn.get("thinking", "") or "")
        if thinking:
            content += f"<|think|>{thinking}</|think|>"
        calls = turn.get("tool_calls", []) or []
        if calls:
            lines = "\n".join(
                json.dumps({"tool": c.get("tool", ""),
                            "args": c.get("args", {}),
                            "id": c.get("id", "")},
                           ensure_ascii=False)
                for c in calls)
            content += f"{TOOL_CALL_OPEN}\n{lines}\n{TOOL_CALL_CLOSE}"
        parsed, errs = parse_calls(content)
        errors.extend(errs)
        want = [(c.get("tool", ""), c.get("id", "")) for c in calls]
        got = [(c.tool, c.id) for c in parsed]
        if want != got:
            errors.append(f"tool block does not round-trip: {want} != {got}")
    return (not errors), errors


def write_examples(path: str, trajectories: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate every trajectory, then write the JSONL. Refuses partial sets.

    One bad trajectory fails the batch: a silent skip here would put an
    unmeasured story into the training data, which is the slop this module
    exists to prevent.
    """
    rejected: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    with open(path, "w", encoding="utf-8") as fh:
        for t in trajectories:
            issues = validate(t)
            ok_wire, wire_errors = roundtrip_ok(t)
            if issues or wire_errors or not ok_wire:
                rejected.append({"id": t.get("id", "?"),
                                 "issues": issues + wire_errors})
                continue
            record = {
                "id": t.get("id", ""),
                "class": t.get("class", ""),
                "mode": t.get("mode", "think"),
                "teacher": t.get("teacher", ""),
                "checks": t.get("checks", []),
                "text": render(t),
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[record["class"]] = counts.get(record["class"], 0) + 1
    summary = {"written": sum(counts.values()), "by_class": counts,
               "rejected": len(rejected)}
    if rejected:
        summary["rejected_detail"] = rejected[:20]
        summary["error"] = (
            f"{len(rejected)} trajectory/ies rejected — see rejected_detail")
    return summary
