"""The SFT trace factory v0: scripted **real** tasks → trajectories.

This is the "harness is the data factory" plan (premium-data-plan §3) made
executable. A task is a real workspace with a real bug and a real test; the
model (a teacher, or a scripted stand-in offline) drives the actual tools;
the sandbox runs the actual commands; the verifier records the actual
outcome. What comes out is a trajectory dict that
:mod:`kislap.train.sft_examples` will accept only if a check really passed
and the wire format really round-trips.

Two tasks ship with v0:

* ``fix_test`` — run the suite, fix the code (not the test), re-run until
  green, explain the change. The P7 gate, as training data.
* ``terminal`` — find the file containing a marker using the directory and
  read tools, then count its TODOs with one command.

The model is injectable: offline tests use a scripted reacting model; a
live run passes a :class:`kislap.nim.NimClient` teacher through
:func:`nim_model` — and the teacher id goes through the license gate in
:mod:`kislap.train.teachers` before anything runs.
"""
from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List, Optional

from kislap.core.loop import default_system_prompt
from kislap.core.modes import THINK, split_thinking
from kislap.core.session import Session, SessionConfig
from kislap.core.tools import (
    TOOL_RESULT_CLOSE,
    TOOL_RESULT_OPEN,
    ToolRegistry,
    parse_calls,
)
from kislap.core.verify import Verifier
from kislap.core.workspace import Workspace
from kislap.train.teachers import teacher_allowed

ModelFn = Callable[[List[Dict[str, str]]], str]

FIX_TEST_FILES = {
    "mathutil.py": "def add(a, b):\n    return a - b\n",
    "test_mathutil.py": (
        "import unittest\n"
        "from mathutil import add\n\n"
        "class TestAdd(unittest.TestCase):\n"
        "    def test_adds(self):\n"
        "        self.assertEqual(add(2, 3), 5)\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n"
    ),
}
FIX_TEST_TASK = (
    "The suite in this workspace is failing. Run it, fix the CODE (never the "
    "test), re-run until it is green, then explain in one sentence what was "
    "wrong."
)

TERMINAL_FILES = {
    "README.md": "# workspace\n\nkislap is the model.\n",
    "deploy.md": "# deploy\n\ntodo: pin the tokenizer hash\n\ntodo: bump min-sdk\n",
    "notes.txt": "nothing to see here\n",
}
TERMINAL_TASK = (
    "Find the file that mentions 'kislap', then tell me how many 'todo' "
    "items the workspace's markdown files contain in total."
)


def build_fix_test_workspace(root: str) -> Dict[str, Any]:
    return {"class": "agentic_task", "task": FIX_TEST_TASK,
            "write": True, "run": True, "files": dict(FIX_TEST_FILES)}


def build_terminal_workspace(root: str) -> Dict[str, Any]:
    return {"class": "terminal", "task": TERMINAL_TASK,
            "write": False, "run": True, "files": dict(TERMINAL_FILES)}


TASKS = {"fix_test": build_fix_test_workspace,
         "terminal": build_terminal_workspace}


def nim_model(client: Any, model: str, *, max_tokens: int = 512) -> ModelFn:
    """A teacher over NIM as the harness's ``ModelFn``.

    The id is license-gated here, at the factory, so a refused teacher
    never reaches the network — the gate is the entry point, not a review.
    """
    ok, reason = teacher_allowed(model)
    if not ok:
        raise ValueError(f"refused teacher: {reason}")

    def chat(messages):
        return client.chat(model, messages, max_tokens=max_tokens)

    return chat


def scripted_model(script: List[str]) -> ModelFn:
    """An offline stand-in that reacts to the transcript it is shown.

    Each call returns the next scripted message; a ``{n}`` slot in the
    script is replaced with the number of tool results seen so far, so a
    test can prove the loop feeds results back.
    """
    calls = {"n": 0}

    def chat(messages):
        seen = sum(1 for m in messages if m.get("role") == "tool")
        text = script[min(calls["n"], len(script) - 1)]
        calls["n"] += 1
        return text.replace("{n}", str(seen))

    return chat


def session_to_trajectory(result: Any, *, example_id: str, example_class: str,
                          mode: str, task: str, system: str, teacher: str,
                          verifier: Optional[Verifier]) -> Dict[str, Any]:
    """A ``SessionResult`` → the trajectory dict the SFT factory accepts.

    Turns are rebuilt from the loop's own messages using the runtime's own
    parsers (``split_thinking`` + ``parse_calls``), so the trajectory cannot
    drift from the wire format.
    """
    turns: List[Dict[str, Any]] = []
    for message in result.loop.messages:
        role = message.get("role")
        content = str(message.get("content", ""))
        if role == "assistant":
            thinking, _rest = split_thinking(content)
            calls, _errors = parse_calls(content)
            turns.append({
                "role": "assistant",
                "thinking": thinking,
                "tool_calls": [{"tool": c.tool, "args": dict(c.args),
                                "id": c.id} for c in calls],
            })
        elif role == "tool":
            if content.startswith(TOOL_RESULT_OPEN):
                inner = content[len(TOOL_RESULT_OPEN):]
                if inner.endswith(TOOL_RESULT_CLOSE):
                    inner = inner[: -len(TOOL_RESULT_CLOSE)]
            else:
                inner = content
            try:
                payload = json.loads(inner)
            except json.JSONDecodeError:
                payload = {"raw": inner}
            turns.append({"role": "tool_result", "payload": payload})

    checks: List[Dict[str, Any]] = []
    if verifier is not None:
        for name, ok in sorted(verifier.checks.items()):
            checks.append({"name": name, "ok": bool(ok)})

    return {
        "id": example_id,
        "class": example_class,
        "mode": mode,
        "task": task,
        "system": system,
        "teacher": teacher,
        # Why the run ended, verbatim from the loop. A ``model_error`` stop
        # means the teacher *crashed* (a dead endpoint, a bad credential, a
        # refused model) — not that it was lazy. The validator reads this to
        # reject a crashed run with a different message than a lazy one,
        # because "the teacher answered blind" is a false diagnosis for a
        # network failure and would send an operator hunting a behaviour
        # problem that is really an availability problem.
        "stop_reason": result.loop.stop_reason,
        "model_error": (result.loop.last_error or None),
        "tool_rounds": result.loop.tool_rounds,
        "loop": result.loop.to_json(),
        "turns": turns,
        "answer": result.answer,
        "checks": checks,
    }


def run_task(spec: Dict[str, Any], model_fn: ModelFn, *, teacher: str,
             example_id: str, root: str, mode: str = THINK.name,
             verifier: Optional[Verifier] = None) -> Dict[str, Any]:
    """One scripted task end-to-end → a validated-ready trajectory."""
    for name, content in spec["files"].items():
        path = os.path.join(root, name)
        os.makedirs(os.path.dirname(path) or root, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)

    registry: ToolRegistry = ToolRegistry()
    Workspace(root, verifier=verifier).register(
        registry, write=spec["write"], run=spec["run"])
    config = SessionConfig(mode=mode_from_name(mode), remember=False)
    session = Session(model_fn, tools=registry, config=config,
                      verifier=verifier)
    result = session.run(spec["task"])

    system = default_system_prompt(spec["task"], registry, mode_from_name(mode))
    return session_to_trajectory(
        result, example_id=example_id, example_class=spec["class"],
        mode=mode, task=spec["task"], system=system, teacher=teacher,
        verifier=verifier)


def mode_from_name(name: str):
    from kislap.core.modes import mode_from_name as _mfn
    return _mfn(name)
