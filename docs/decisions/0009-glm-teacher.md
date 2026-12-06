# 0009 — Add GLM-5.3-Flash as a distillation teacher

Status: accepted · Date: 2026-12-05 · Extends [0002](0002-kaggle-and-pilot-decisions.md)

## Context

Spec 7 requires SFT data distilled from license-gated teachers. The gate is
[code](../kislap/train/teachers.py), not prose: the allowlist names the
families whose licences permit training on their outputs, and anything else
is refused before a single network call.

Two facts forced this ADR:

1. **The Gemma teachers are not callable on this account.** `GET /v1/models`
   lists 31 models, but `POST /v1/chat/completions` returns
   `HTTP 404 — Function … Not found for account` for every Gemma id. Probing
   all 31 found **13 that answer**; deployment, not licensing, was the binding
   constraint.
2. **GLM-5.3-Flash is alive, MIT-licensed, and purpose-built for this.**
   The model card (`zai-org/GLM-5.3-Flash`, fetched 2026-12-05) states
   **MIT**, 320B total / 18B active, natively multimodal. It also carries an
   explicit `reasoning_effort` control (`low` / `high` / `max`).

## The decision

Add **`glm`** to `ALLOWED_FAMILIES`, cited by license.

| family | license label | why it is allowed |
|---|---|---|
| `z-ai/glm-*` | MIT | model card license; distillation permitted |

## What this ADR does **not** do

* **It does not weaken the Llama clause.** `nvidia/llama-3.1-nemotron-*`
  contains `llama` and is still refused by `DENIED_MARKERS` *before* the
  allowlist is consulted. A test pins it.
* **It does not add Step-5-Preview.** It is also alive, but 600B total / 27B
  active is materially heavier to host for logit distillation, and the
  comparison is about cost per trajectory, not capability. It stays
  unlisted; add it by a later ADR if the hard-task tier needs it.
* **It does not make GLM a Filipino teacher.** Its supported languages are
  English, Spanish, French, German, Italian and Japanese — no Filipino. It
  produces *English* trajectories: correct for code, terminal and tool-use
  traces (where the behaviour is what is learned), and **not** a substitute
  for Filipino output data.

## The `reasoning_effort` rule (an engineering note, not a licence point)

`NimClient.chat` passes `reasoning_effort` through **unchanged** rather than
defaulting it. GLM-5.3-Flash defaults to `max` when the field is absent,
which is exactly the wrong default for distilling a small student: it would
produce 2,000-token think blocks to teach a 500M model to be brief. The
distillation pipeline sets it per task (`low` for a grep/edit, `high` for a
multi-file bug), and `kislap/train/telegraphic.py` compresses whatever comes
back into goal/state/plan/risk checkpoints.

## Verification performed

* all 31 listed models probed for chat availability → 13 alive;
* the GLM licence read from the HuggingFace model card (MIT);
* a live call through `NimClient` with `reasoning_effort` set;
* the telegraphic compressor's 14 tests, including the three bugs found by
  running it (mid-sentence marker matches, a marker skip that did nothing,
  and over-broad cues claiming one offset).

## Cost

Zero GPU-hours: the teacher is an API call. The cost is per-trajectory API
time, which is why `reasoning_effort` is set explicitly — a `max` trace
costs roughly an order of magnitude more tokens than a `low` one.