# 0008 — Add NVIDIA Nemotron as a distillation teacher

Status: accepted · Date: 2026-12-05 · Extends [0002](0002-kaggle-and-pilot-decisions.md)

## Context

Spec 7 requires SFT data distilled from license-gated teachers. The gate is
**code** (`kislap/train/teachers.py`): the allowlist carries the families whose
licences permit training on their outputs, and anything else is refused before
a single network call.

Two facts forced this ADR:

1. **The Gemma teachers are not callable on this account.** `GET /v1/models`
   lists 31 models, but `POST /v1/chat/completions` returns
   `HTTP 404 — Function …: Not found for account …` for **every** Gemma id
   (`google/gemma-3-4b-it`, `google/gemma-3-12b-it`). Probing all 31 listed
   models found **13 that answer** — the Gate was not the binding constraint;
   deployment was.
2. **NVIDIA Nemotron 3 is alive, permissively licensed, and purpose-built for
   this job.** The model card for
   `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` states the
   **NVIDIA Nemotron Open Model License**, "ready for commercial use", and
   NVIDIA's own write-up confirms it is Apache-style: commercial use,
   derivative works and redistribution permitted with attribution, and NVIDIA
   claims no ownership of outputs. NVIDIA *uses it the way we want to use it*:
   "we generate synthetic data by distilling trajectories, solutions, and
   translations from strong teacher models and agent systems."

## The decision

Add **`nemotron`** to `ALLOWED_FAMILIES`, cited by license.

| family | license label | why it is allowed |
|---|---|---|
| `nvidia/nemotron-*` | NVIDIA Nemotron Open Model License | Apache-style: commercial use, derivative works, redistribution with attribution; NVIDIA claims no output ownership; the model is built for agentic trajectories (SWE-Bench 38.8, BFCL v4 53.8, TauBench 49.0) |

## What this ADR does **not** do

* **It does not weaken the Llama clause.** `nvidia/llama-3.1-nemotron-*`
  contains `llama` and is still refused by `DENIED_MARKERS` *before* the
  allowlist is consulted — the deny path is checked first, and a test pins it.
* **It does not add a teacher that answers "yes" to every request.** The
  Nemotron models' supported languages are English, Spanish, French, German,
  Italian and Japanese — **no Filipino**. So a Nemotron teacher produces
  *English* trajectories: correct for code, terminal and tool-use traces
  (where the behaviour, not the language, is what is being learned), and
  **not** a substitute for Filipino output data. The Taglish/Filipino output
  policy stays an open work item (MASTER_LOOP §1 requirement 2).
* **It does not authorise the offline stand-in.** `scripted-offline` is on the
  *license* allowlist for factory plumbing only; the matching *set* gate in
  `sft_examples.validate` refuses it outright (audit track 13).

## Cost of the dialect (an engineering note, not a licence point)

The harness speaks one JSON object per line inside `<|tool_call|> … <|/tool_call|>`.
A Nemotron teacher defaults to its **native XML** tool format
(`<tool_name>`, `<parameter>`), so a raw hand-off emits a call the harness
cannot parse. `trace_factory.nim_model` therefore prefixes the teacher's
prompt with the exact dialect and one worked example; with that prefix the
same teacher emits a valid call in one shot (verified against the live API on
2026-12-05). Without it the trace is rejected as a malformed call — the
anti-slop bar doing its job.

## Verification performed

* all 31 listed models probed for chat availability → 13 alive, Gemma not
  among them (`docs/audit/13` records the probe);
* the Nemotron license read from the model card and NVIDIA's licence summary;
* a live call with the dialect prefix emits a valid JSON call.

## Consequences for the plan

The SFT corpus is no longer blocked on NIM availability. The blocker moves to
**what is written into the corpus**: the offline `scripted-offline` path stays
test-only, and a live Nemotron run must be re-verified against the
anti-slop validator (every trajectory needs a real *passed* check) before any
number of traces is treated as progress.