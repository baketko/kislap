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


def main() -> int:
    parser = argparse.ArgumentParser(description="SFT trace factory v0")
    parser.add_argument("--out", default="sft_traces.jsonl")
    parser.add_argument("--tasks", default="fix_test,terminal")
    parser.add_argument("--live", action="store_true",
                        help="use a NIM teacher instead of the scripted model")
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
        scripts = {"fix_test": SCRIPTED, "terminal": TERMINAL_SCRIPTED}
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
    if "error" in summary:
        for item in summary.get("rejected_detail", []):
            print("  rejected", item["id"], ":", "; ".join(item["issues"])[:200])
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
