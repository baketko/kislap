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
    parse_result_blocks,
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


# --- knowledge tasks (audit track 13: RAG and memory were library-only) ---
# These three tasks exist because the RAG and memory modules had no tool
# registration, so a model could never call them and the loop could never be
# trained on them. Each one's outcome is a REAL check that ran, never a
# claim: the rag task's citation resolves through the index, the memory
# task's recall really returns the entry, and the math task's answer comes
# from python running in the sandbox.

RAG_FILES = {
    "spec-tokenizer.md": (
        "# Tokenizer\n\n"
        "The shipping vocabulary is 32k byte-level BPE, chosen by the "
        "parameter-parity val bits/byte bake-off (ADR 0006).\n"
    ),
    "spec-modes.md": (
        "# Reasoning modes\n\n"
        "think is the default with a 512-token budget; flash disables "
        "thinking; boost allows 2048 tokens plus a critique.\n"
    ),
    "notes-unrelated.md": (
        "# Scratch\n\n"
        "A shopping list and a reminder to water the plant.\n"
    ),
}
RAG_TASK = (
    "Using the indexed documents, tell me what vocabulary size the shipping "
    "tokenizer uses and cite the document. Search first — do not answer from "
    "your own knowledge. In your answer, name the citation handle the search "
    "returned (for example spec-tokenizer.md#0)."
)

MEMORY_TASK = (
    "Remember this fact for later: the pilot model was trained with "
    "batch_size 8 and grad_accum 8 at seq_len 1024. Store it, then in the "
    "SAME run recall it back and tell me the batch size you stored. In your "
    "answer, name the evidence handle the tools returned (the bracketed "
    "check name)."
)

MATH_TASK = (
    "Compute 20 tokens-per-parameter times a 53,000,000-parameter model. You "
    "cannot write arithmetic on one command line — the workspace refuses "
    "shell metacharacters (*, (, ) are literal text). So WRITE a small python "
    "file that computes it, RUN it, and report the number it printed."
)

# The script the task expects the model to write. It is *not* given to the
# model: the model has to author it, which is the capability being trained.
MATH_SCRIPT = "params = 53000000\ntokens = 20 * params\nprint(tokens)\n"


def build_rag_workspace(root: str) -> Dict[str, Any]:
    """A retrieval task whose citation the index really produced."""
    root_path = os.path.join(root, "docs")
    os.makedirs(root_path, exist_ok=True)
    for name, text in RAG_FILES.items():
        with open(os.path.join(root_path, name), "w", encoding="utf-8") as fh:
            fh.write(text)
    return {"class": "rag", "task": RAG_TASK,
            "write": False, "run": False,
            "files": dict(RAG_FILES),
            "root": root_path}


def build_memory_workspace(root: str) -> Dict[str, Any]:
    """A memory task: store one entry, then recall it in the same run."""
    return {"class": "memory", "task": MEMORY_TASK,
            "write": False, "run": False, "files": {},
            "memory_path": os.path.join(root, "memory.jsonl")}


# --- a repo-map task (the third capability the harness needed) -----------
# The "smart small agent" loop inspects before it guesses. On a project
# bigger than its context the model cannot read everything, so it needs the
# symbol index: where is this defined, who calls it. That is a real tool now
# (core/repomap.py), so it can be a real training example.

REPOMAP_TASK = (
    "A bug report says the `add` function is wrong. Using the code map, find "
    "where `add` is defined and which files reference it. Do NOT open every "
    "file — consult the map, then read only the file that defines it, then "
    "report the file, the line, and the callers."
)


# --- recovery task: where small models actually fail ---------------------
# A 1B-3B model asked to edit a file it has not re-read will emit a stale
# search string, get "no match", and then *guess harder* — emitting the same
# wrong string, or a wider one that matches the wrong line. The recovery
# behaviour is specific and trainable: read the exact line, then retry with a
# search string copied from it.
#
# This task therefore makes the first edit fail on purpose. The only way
# through is read → retry, and the verifier records that the *second* edit
# succeeded, which is the observable proof of the recovery loop.

RECOVERY_TASK = (
    "In this workspace, `mathutil.py` has a bug: `add` subtracts. Fix it. "
    "Hint: the file on disk may not be what you expect — if your edit does "
    "not apply, read the file and retry with the exact text you find there."
)

RECOVERY_STALE = "    return a - b\n\ndef sub"   # what a stale read would say
RECOVERY_ACTUAL = "    return a - b  # BUG: should add\n\ndef sub(a, b):"


def build_recovery_workspace(root: str) -> Dict[str, Any]:
    """A task whose first, obvious edit is guaranteed to fail."""
    files = {
        "mathutil.py": (
            "def add(a, b):\n    return a - b  # BUG: should add\n\n"
            "def sub(a, b):\n    return a - b\n"
        ),
        "test_mathutil.py": (
            "import unittest\nfrom mathutil import add\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n"
        ),
    }
    root_path = os.path.join(root, "project")
    os.makedirs(root_path, exist_ok=True)
    for name, text in files.items():
        with open(os.path.join(root_path, name), "w", encoding="utf-8") as fh:
            fh.write(text)
    return {"class": "recovery", "task": RECOVERY_TASK,
            "write": True, "run": True,
            "files": dict(files),
            "root": root_path}


def build_repomap_workspace(root: str) -> Dict[str, Any]:
    """A task that must consult the map before reading anything."""
    root_path = os.path.join(root, "project")
    os.makedirs(root_path, exist_ok=True)
    for name, text in REPOMAP_FILES.items():
        with open(os.path.join(root_path, name), "w", encoding="utf-8") as fh:
            fh.write(text)
    return {"class": "repomap", "task": REPOMAP_TASK,
            "write": True, "run": False,
            "files": dict(REPOMAP_FILES),
            "root": root_path}


REPOMAP_FILES = {
    "mathutil.py": (
        "def add(a, b):\n    return a - b\n\n"
        "def sub(a, b):\n    return a - b\n"
    ),
    "test_mathutil.py": (
        "import unittest\nfrom mathutil import add, sub\n\n"
        "class TestMath(unittest.TestCase):\n"
        "    def test_adds(self):\n        self.assertEqual(add(2, 3), 5)\n"
    ),
    "formatting.py": (
        "from mathutil import add\n\n"
        "def render(a, b):\n    return f'{add(a, b)}'\n"
    ),
}


def build_math_workspace(root: str) -> Dict[str, Any]:
    """A math task that must be written, run and read — never remembered.

    The workspace refuses shell metacharacters, so arithmetic has to go into
    a file. That is not a limitation to route around: it is the workflow a
    real agent uses, and it produces two checks (the write and the run)
    instead of a remembered number.
    """
    return {"class": "agentic_task", "task": MATH_TASK,
            "write": True, "run": True, "files": {}}


TASKS = {"recovery": build_recovery_workspace,
         "fix_test": build_fix_test_workspace,
         "terminal": build_terminal_workspace,
         "rag": build_rag_workspace,
         "memory": build_memory_workspace,
         "math": build_math_workspace,
         "repomap": build_repomap_workspace}


#: The dialect a tool-calling teacher must be told, in the harness's exact
#: wire format. Nemotron-class models default to their *native* XML tool
#: format (<tool_name>/<parameter>) and emit a call the harness cannot parse;
#: one worked example in the prompt makes the same teacher emit valid JSON in
#: a single shot (verified against the live NIM API, 2026-12-05; ADR 0008).
#:
#: Three rules are pinned here because each one was *measured*, not assumed:
#:
#: 1. **A ``<|think|>`` block on EVERY turn, including the final answer.**
#:    The SFT validator reads the thinking out of the turn that carries no
#:    tool call, so a teacher that reasons through the tools and then answers
#:    bare produces a rejected trace ("must think, not answer blind").
#: 2. **One call per line, each with a unique ``id``.** A teacher that emits
#:    the same call twice without ids breaks the call/result pairing the
#:    validator checks, and the harness cannot label which result is which.
#: 3. **JSON inside the fence, never XML.** Nemotron's native tool format is
#:    XML and the harness cannot parse it.
#:
#: RULE 4 was added after running the live teacher: without it, the teacher
#: answered in prose and the harness's Verified Mode flagged every claim
#: ("no evidence"), because the answer never named the handle the tool had
#: returned. The rule is not decoration — it is what makes a RAG or memory
#: trajectory *checkable* instead of merely plausible.
DIALECT_INSTRUCTION = """You are an agent. Four rules, no exceptions.

RULE 1 — EVERY message starts with a thinking block, and that includes the
message where you give the FINAL answer (no tool call). A final answer with
no <|think|> block is rejected:
<|think|>
One or two sentences on what you found.
</|think|>

RULE 2 — You call tools with one JSON object per line inside the fences. The
"id" is any short unique label (t1, t2, t3 …) — call the SAME tool again with
a NEW id, never the same one:
<|tool_call|>
{"tool": "TOOL_NAME", "args": {"ARG": "value"}, "id": "t1"}
<|/tool_call|>

RULE 3 — Act on real results. Read the actual tool output before deciding.

RULE 4 — NAME YOUR EVIDENCE. Every tool ends its output with a line
"evidence: [SOME NAME]". When your final answer states a fact that came from
a tool, repeat that name, exactly as written, in brackets:
  - a check name in brackets: [search_docs returned 2 hit(s)]
  - a citation handle: notes.md#0
Repeat the name on EVERY line that states a tool-derived fact — including
each bullet of a list. An answer that states a tool-derived fact without
naming its evidence is rejected as unverified."""


def _tool_call_id_of(content: str) -> str:
    """The call id the harness embedded in a native ``<|tool_result|>`` block.

    The result block is ``<|tool_result|>{"id": …, "tool": …, …}<|/tool_result|>``;
    the API needs that same id as ``tool_call_id``. Returns ``""`` when the
    content is not a native block (a plain text result) — an id of ``""`` is
    still accepted by the API and only loses the pairing label.

    A message may carry several blocks (parallel calls); the first id is
    the one that labels the message in the legacy single-result shape.
    """
    payloads = parse_result_blocks(content or "")
    if not payloads:
        return ""
    return str(payloads[0].get("id", ""))


def _for_wire(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Adapt harness messages for the OpenAI-compatible tool wire format.

    Two changes, both required by the API and neither a loss of information:

    * the dialect instruction is appended to the system message (or a system
      message is created) so a tool-calling teacher speaks the harness's JSON
      dialect instead of its own native XML;
    * a ``role: "tool"`` message gains ``tool_call_id`` — the API refuses the
      whole request (HTTP 400, "missing field tool_call_id") without it, and
      the id is recovered from the native result block so the pairing the
      harness recorded survives the round trip;
    * a tool message carrying **several** result blocks (the model made
      parallel calls) becomes **several** API tool messages, one per call,
      each with its own ``tool_call_id`` — the API pairs results by id, so
      one message with two ids would break the pairing it is meant to
      preserve.
    """
    out: List[Dict[str, str]] = []
    injected = False
    for message in messages:
        role = message.get("role")
        if role == "system" and not injected:
            content = str(message.get("content", ""))
            if DIALECT_INSTRUCTION.strip() not in content:
                content = content.rstrip() + "\n\n" + DIALECT_INSTRUCTION
            out.append({"role": "system", "content": content})
            injected = True
            continue
        if role == "tool":
            content = str(message.get("content", ""))
            payloads = parse_result_blocks(content)
            if len(payloads) > 1:
                for payload in payloads:
                    inner = json.dumps(payload, ensure_ascii=False)
                    out.append({
                        "role": "tool",
                        "content": f"{TOOL_RESULT_OPEN}{inner}{TOOL_RESULT_CLOSE}",
                        "tool_call_id": str(payload.get("id", "")),
                    })
                continue
            adapted = dict(message)
            adapted.setdefault("tool_call_id", _tool_call_id_of(content))
            out.append(adapted)
            continue
        out.append(dict(message))
    if not injected:
        out.insert(0, {"role": "system", "content": DIALECT_INSTRUCTION})
    return out


#: Per-task teacher thinking depth. The effort is a property of the *task*,
#: not of the teacher: a grep-and-count needs one line of thought, a
#: multi-file bug needs the teacher to actually deliberate.
#:
#: GLM-5.3-Flash defaults to ``max`` when the field is absent (ADR 0009),
#: which is the wrong default for a small student — it produces 2,000-token
#: think blocks to teach a 500M model to be brief, and it costs roughly an
#: order of magnitude more tokens per trajectory. So the pipeline sets it
#: explicitly, per task, and the telegraphic compressor cleans up whatever
#: comes back.
TASK_REASONING_EFFORT: Dict[str, str] = {
    "fix_test": "high",     # one bug, but it must read the failing test first
    "terminal": "low",      # list, grep, count
    "rag": "low",           # search, read one document, cite it
    "memory": "low",        # store, recall, report
    "math": "low",          # write a script, run it, read the number
    "repomap": "high",      # choose which symbols matter, then read them
    "recovery": "high",     # the first attempt fails; the teacher must adapt
}


def nim_model(client: Any, model: str, *, max_tokens: int = 1024,
              reasoning_effort: Optional[str] = None) -> ModelFn:
    """A teacher over NIM as the harness's ``ModelFn``.

    The id is license-gated here, at the factory, so a refused teacher
    never reaches the network — the gate is the entry point, not a review.
    The dialect instruction is added on every call: a teacher that speaks its
    own tool format would otherwise emit calls the harness cannot parse, and
    the resulting trajectory is rejected as a malformed call.

    ``reasoning_effort`` is passed through to the API **unchanged**. It is
    never defaulted here: a teacher that does not accept the field rejects
    the request outright, and the caller's own default (see
    :data:`TASK_REASONING_EFFORT`) is the teacher's business, not this
    factory's.
    """
    ok, reason = teacher_allowed(model)
    if not ok:
        raise ValueError(f"refused teacher: {reason}")

    def chat(messages):
        # ``include_reasoning=True`` keeps the teacher's **own** reasoning:
        # NIM returns it in a separate ``reasoning_content`` field, and
        # dropping it forced the teacher to re-type its thinking inline --
        # which GLM did on the first message and then stopped doing, so two
        # thirds of the turns lost their reasoning and the final answer had
        # no think block at all (audit 14, measured live).
        return client.chat(model, _for_wire(list(messages)),
                           max_tokens=max_tokens,
                           reasoning_effort=reasoning_effort,
                           include_reasoning=True)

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
            # A tool message may carry several result blocks — one per call
            # the model made in that message (parallel read-only calls). The
            # runtime's own parser reads them all, so the trajectory must
            # too: parsing only the first block silently dropped the other
            # ids and the SFT validator rejected the trace as unpaired
            # (audit 14).
            payloads = parse_result_blocks(content)
            if not payloads:
                payloads = [{"raw": content}]
            for payload in payloads:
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
        # The **loop's** answer — the one the recorded turns produced. The
        # session's own answer is the *post-repair* one: when Verified Mode
        # flagged the teacher's answer, the session asked for a correction
        # and kept that instead. Shipping the repaired text under the
        # original turns would train the student on a transcript that never
        # happened (audit 14, found by running the live GLM teacher).
        "answer": result.loop.answer,
        # What the session thought of that answer, so the validator can tell
        # "the teacher answered and it was checked" from "the answer needed
        # a repair" and from "the teacher never finished".
        "verification": {
            "repairs": len(result.repairs),
            "verified": bool(result.verified),
            "flagged": list(result.problems()),
        },
        "checks": checks,
    }


def run_task(spec: Dict[str, Any], model_fn: ModelFn, *, teacher: str,
             example_id: str, root: str, mode: str = THINK.name,
             verifier: Optional[Verifier] = None,
             compress: bool = True) -> Dict[str, Any]:
    """One scripted task end-to-end → a validated-ready trajectory.

    ``compress`` runs the teacher's reasoning through the telegraphic
    compressor (ADR 0009). A frontier teacher writes 2,000-token think
    blocks; distilling those verbatim teaches a small student to ramble.
    The compressor is structural, never a model summary, and it keeps the
    source when it cannot make it shorter — so this can only lose
    verbosity, never meaning.

    The session runs with **no repair round** (``max_repairs=0``). A repair
    asks the teacher to rewrite its answer after Verified Mode flagged it,
    and the rewritten answer belongs to a *different* transcript than the
    recorded turns — so the trajectory would show one run and answer with
    another (audit 14). The verdict itself is kept, in
    ``trajectory["verification"]``, and the validator reads it: for the
    classes whose whole point is citing evidence (RAG, memory) an
    unverified answer is refused; for the classes whose evidence is a
    *check* (the test suite passed, the file was written) the check is the
    proof and the claim-level verdict is informational.
    """
    task_root = spec.get("root", root)
    for name, content in spec["files"].items():
        path = os.path.join(task_root, name)
        os.makedirs(os.path.dirname(path) or task_root, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)

    registry: ToolRegistry = ToolRegistry()
    Workspace(task_root, verifier=verifier).register(
        registry, write=spec["write"], run=spec["run"])

    # The knowledge tools are registered per task class, because a capability
    # the model cannot call is a capability only the developer has (audit
    # track 13: RAG and memory were library-only until this wiring).
    if spec["class"] == "rag":
        from kislap.core.knowledge_tools import register_rag_tools
        from kislap.core.rag import RagIndex

        index = RagIndex()
        for name in sorted(os.listdir(task_root)):
            if name.endswith(".md"):
                with open(os.path.join(task_root, name), encoding="utf-8") as fh:
                    index.add_document(name, fh.read())
        register_rag_tools(registry, index, verifier)
    elif spec["class"] == "repomap":
        from kislap.core.repomap import build_repo_map, register_repo_map_tools

        register_repo_map_tools(registry, build_repo_map(spec["root"]),
                                verifier)

    elif spec["class"] == "memory":
        from kislap.core.knowledge_tools import register_memory_tools
        from kislap.core.memory import MemoryStore

        register_memory_tools(registry, MemoryStore(spec["memory_path"]), verifier)

    config = SessionConfig(mode=mode_from_name(mode), remember=False,
                           max_repairs=0)
    session = Session(model_fn, tools=registry, config=config,
                      verifier=verifier)
    result = session.run(spec["task"])

    system = default_system_prompt(spec["task"], registry, mode_from_name(mode))
    trajectory = session_to_trajectory(
        result, example_id=example_id, example_class=spec["class"],
        mode=mode, task=spec["task"], system=system, teacher=teacher,
        verifier=verifier)
    if compress:
        from kislap.train.telegraphic import compress_trace

        trajectory["turns"] = compress_trace(trajectory["turns"])
        # The *answer* is deliberately NOT compressed. The compressor is a
        # phase extractor: it keeps the goal/state/plan/risk blocks and
        # drops the prose around them. That is right for a teacher's
        # reasoning and wrong for a deliverable — an answer that happens
        # to contain "plan:" would lose everything but its plan. The
        # answer is the student's target behaviour; it stays verbatim.
    return trajectory


def mode_from_name(name: str):
    from kislap.core.modes import mode_from_name as _mfn
    return _mfn(name)
