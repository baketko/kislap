#!/usr/bin/env python3
"""Generate SFT trajectories from scripted real tasks (the trace factory).

Offline proof (no network, no credentials — a scripted model drives the
real tools and the real sandbox):

    python3 scripts/generate_sft_traces.py --out /tmp/traces.jsonl

Live teacher run (NIM; the id is license-gated before anything runs):

    python3 scripts/generate_sft_traces.py --live \
        --model google/gemma-3-27b-it --out traces.jsonl

Every trajectory is validated by kislap.train.sft_examples: an unmeasured
outcome, an unlicensed teacher, or a wire-format drift fails the batch —
the factory cannot write slop.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kislap.console.vault import Vault  # noqa: E402
from kislap.core.verify import Verifier  # noqa: E402
from kislap.train import sft_examples  # noqa: E402
from kislap.train.trace_factory import (  # noqa: E402
    TASKS,
    nim_model,
    run_task,
    scripted_model,
)

SCRIPTED = [
    # 1: think, then look
    "<|think|>The suite is failing; read the code before touching anything."
    "</|think|>\n<|tool_call|>\n"
    "{\"tool\": \"read_file\", \"args\": {\"path\": \"mathutil.py\"}, \"id\": \"t1\"}\n"
    "<|/tool_call|>",
    # 2: fix the code (flat args only)
    "<|tool_call|>\n"
    "{\"tool\": \"write_file\", \"args\": {\"path\": \"mathutil.py\", "
    "\"content\": \"def add(a, b):\\n    return a + b\\n\"}, \"id\": \"t2\"}\n"
    "<|/tool_call|>",
    # 3: prove it — the check the verifier will record
    "<|tool_call|>\n"
    "{\"tool\": \"run_command\", \"args\": {\"command\": \"python3 -m unittest test_mathutil\"}, "
    "\"id\": \"t3\"}\n"
    "<|/tool_call|>",
    # 4: the explanation (this is the answer)
    "<|think|>The run after the fix is green; the change is one operator."
    "</|think|>\nadd() returned a-b instead of a+b; I fixed the code, not "
    "the test, and the suite now passes ({n} tool result seen).",
]

TERMINAL_SCRIPTED = [
    "<|think|>List first, read second.</|think|>\n<|tool_call|>\n"
    "{\"tool\": \"list_dir\", \"args\": {\"path\": \".\"}, \"id\": \"t1\"}\n"
    "<|/tool_call|>",
    "<|tool_call|>\n"
    "{\"tool\": \"read_file\", \"args\": {\"path\": \"README.md\"}, \"id\": \"t2\"}\n"
    "<|/tool_call|>",
    "<|tool_call|>\n"
    "{\"tool\": \"run_command\", \"args\": {\"command\": \"grep -c todo deploy.md\"}, "
    "\"id\": \"t3\"}\n<|/tool_call|>",
    "<|think|>README.md is the kislap file; the grep returned the todo "
    "count.</|think|>\nREADME.md mentions kislap; deploy.md holds 2 todo "
    "items (verified by the grep run, {n} tool result seen).",
]


# --- offline scripts for the three knowledge tasks ---------------------
# A scripted model proves the PLUMBING (the right tools exist, the verifier
# records a real check, the wire round-trips). It never proves the model can
# do it — that is what the live teacher run is for.

RAG_SCRIPTED = [
    '<|think|>Search the index before answering.</|think|>\n<|tool_call|>\n'
    '{"tool": "search_docs", "args": {"query": "tokenizer vocabulary size"}, "id": "r1"}\n'
    "<|/tool_call|>",
    '<|think|>The citation resolves to a real document.</|think|>\n'
    "The shipping tokenizer uses a 32k vocabulary [spec-tokenizer.md#0].",
]

MEMORY_SCRIPTED = [
    '<|think|>Store the fact first.</|think|>\n<|tool_call|>\n'
    '{"tool": "remember", "args": {"text": "the pilot was trained with '
    'batch_size 8 grad_accum 8 seq_len 1024", "type": "fact"}, "id": "m1"}\n'
    "<|/tool_call|>",
    '<|think|>Recall it back.</|think|>\n<|tool_call|>\n'
    '{"tool": "recall", "args": {"query": "pilot batch size"}, "id": "m2"}\n'
    "<|/tool_call|>",
    '<|think|>Recall returned the stored entry.</|think|>\n'
    "The stored batch size is 8.",
]

MATH_SCRIPTED = [
    '<|think|>Metacharacters are refused on the command line, so write a '
    'script.</|think|>\n<|tool_call|>\n'
    '{"tool": "write_file", "args": {"path": "compute.py", "content": '
    '"params = 53000000\\ntokens = 20 * params\\nprint(tokens)\\n"}, "id": "a1"}\n'
    "<|/tool_call|>",
    '<|think|>Run it.</|think|>\n<|tool_call|>\n'
    '{"tool": "run_command", "args": {"command": "python3 compute.py"}, "id": "a2"}\n'
    "<|/tool_call|>",
    '<|think|>The run printed the number.</|think|>\n1,060,000,000 tokens.',
]


def main() -> int:
    parser = argparse.ArgumentParser(description="SFT trace factory v0")
    parser.add_argument("--out", default="sft_traces.jsonl")
    parser.add_argument("--tasks", default="fix_test,terminal,rag,memory,math",
                        help="comma-separated task names; all five by default")
    parser.add_argument("--live", action="store_true",
                        help="use a NIM teacher instead of the scripted model")
    parser.add_argument("--offline-proof", action="store_true",
                        help="offline run: also report how many trajectories "
                             "would pass the quality bar if the teacher label "
                             "were real (the label itself is always refused)")
    parser.add_argument("--model", default="",
                        help="teacher model id (required with --live; "
                             "license-gated)")
    args = parser.parse_args()

    if args.live:
        if not args.model:
            print("--live needs --model (license-gated before any call)")
            return 2
        # The vault key is ``nvidia_nim_key`` (the name the console's
        # /api/import_nim writes, and the one ``kislap.nim`` documents).
        # Reading ``nim`` here found nothing and silently fell through to the
        # opencode credential store — which works today only because that
        # store happens to hold the same key.
        vault = Vault()
        key = vault.get("nvidia_nim_key") or vault.get("nim") or ""
        if not key:
            from kislap.nim import key_from_opencode_db

            key = key_from_opencode_db() or ""
        if not key:
            print("no NIM key in the vault or the opencode store")
            return 3
        from kislap.nim import NimClient

        model_fn = nim_model(NimClient(api_key=key), args.model)
        teacher = args.model
    else:
        # Offline: every task gets a scripted model, so the whole pipeline
        # (tools + verifier + validator) is provable on the phone with no
        # credentials. They are labelled scripted-offline and can never enter
        # a shipped SFT set (audit track 13).
        scripts = {"fix_test": SCRIPTED, "terminal": TERMINAL_SCRIPTED,
                   "rag": RAG_SCRIPTED, "memory": MEMORY_SCRIPTED,
                   "math": MATH_SCRIPTED}
        model_fn = scripted_model(SCRIPTED)  # replaced per task below
        teacher = "scripted-offline"
        live = False
    live = args.live

    trajectories = []
    for name in [t for t in args.tasks.split(",") if t]:
        builder = TASKS.get(name)
        if builder is None:
            print(f"unknown task {name!r}; known: {', '.join(sorted(TASKS))}")
            return 2
        verifier = Verifier()
        with tempfile.TemporaryDirectory() as tmp:
            spec = builder(tmp)
            if not live:
                from kislap.train.trace_factory import scripted_model as sm

                model_fn = sm(scripts.get(name, SCRIPTED))
            trajectories.append(run_task(
                spec, model_fn, teacher=teacher,
                example_id=f"{name}-0001", root=tmp, verifier=verifier))

    summary = sft_examples.write_examples(args.out, trajectories)
    print(f"wrote {summary['written']} trajectory/ies to {args.out} "
          f"({summary['rejected']} rejected)")

    if args.offline_proof and not live:
        # The offline factory is a PIPELINE PROOF, and the set gate refuses
        # its teacher label on purpose — so "0 written" would tell an operator
        # nothing about whether the harness works. Report the quality bar with
        # the label substituted for a real one: everything except the
        # provenance check. This is a diagnostic, never a training set.
        from kislap.train.sft_examples import validate

        would_pass = 0
        for trajectory in trajectories:
            probe = dict(trajectory, teacher="google/gemma-3-27b-it")
            issues = validate(probe)
            if not issues:
                would_pass += 1
            else:
                print(f"  quality-bar FAIL {trajectory['id']}: "
                      + "; ".join(issues)[:200])
        print(f"offline proof: {would_pass}/{len(trajectories)} would pass the "
              f"quality bar with a real teacher label")
        print("  (the scripted label is refused from a shipped set by design)")

    if "error" in summary:
        for item in summary.get("rejected_detail", []):
            print("  rejected", item["id"], ":", "; ".join(item["issues"])[:200])
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
