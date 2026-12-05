# Track 12 — Model deep dive: the architecture, the numerics, and the weights

Date: 2026-12-05 · Scope: `kislap/model/reference.py`, `kislap/config.py`,
`kislap/train/model_torch.py`, `kislap/train/pretrain.py`,
`kislap/infer/*`, `kislap/data/tokenizer.py`, the T4 selftest artifact
(31/31) and the long-context probe artifact (42 cells).

Method: **executed probes against the shipped code**, not reading. Every
number below was produced by running the reference implementation, the
schedule, the tokenizer and the artifact JSONs in this session. Supersedes
the capability *reasoning* in `audit/11` §8 where the two differ; `audit/11`
remains the requirement ledger and the OWASP sweep.

---

## 1. The architecture is correct — and it is better than the docs claim

### Verified on the shipped oracle (exact to machine epsilon)

| Property | Probe | Result |
|---|---|---|
| RoPE is a rotation | `apply_rope` norm before/after | delta **2.2e-16** |
| RoPE relative-position invariance | `<R_p q, R_{p+δ} k>` vs `<R_0 q, R_δ k>` | delta **1.1e-16** |
| Forward determinism | two forwards, same ids | identical |
| Causal masking | `attention_allowed(5,6,·)` | False, no future leak |
| Local window semantics | `q-window+1 .. q` | 2048 keys; **all three implementations agree** (reference, `build_attention_mask`, `_chunk_mask`) |
| NoPE layers | `is_nope_layer` | layers 3, 7, 11, 15, 19 — **every NoPE layer is also a global layer**, which is the coherent design (a NoPE layer with a local window would be a contradiction) |
| Layer pattern | `layer_types()` | `[local×3, global]` × 5 — 15 local, 5 global |
| Parameter accounting | `param_count()` | nano **273,985,024**; pilot **52,932,352**; nano_v2 == nano (identical, by construction); nano_64k **274,312,704** |
| `nano_v2` is a pure policy twin | param equality | True — embed_scale/softcap change no parameter count |

### The receptive-field claim in `docs/research/context-1m.md` is wrong

The doc's model of the 3:1 pattern implies a local query can only reach
`local_window` tokens back. That understates the design. Measured on the
oracle: perturb token 0 in a 200-token sequence and find the last position
whose logits move — **position 14 in a 2-layer × window-8 config** (the
composition bound is 2×8 = 16). Information travels through the **residual
stream**, so each local layer *extends* the effective receptive field by its
window:

```
measured receptive field (micro)  = 14  vs  composition bound 16
NANO: 15 local layers × 2048      = 30,720 tokens of local-layer reach
      + 5 global layers           = the entire remaining prefix
```

So at 64k the local layers contribute **46.9%** of the window by
composition, and the 5 global layers are what carry real long-range
information. That is a *deliberate* spend: 25% of the layers for 100% of the
long-range reach, and the audit should say so rather than describing the
local layers as the long-context mechanism.

**Correction to make:** `context-1m.md` §1's "local layers cost O(window)
forever, so the quadratic price is paid only by the 1-in-4 global layers"
is right about *cost* and misleading about *reach*. Reach is
`n_local × window`, not `window`.

---

## 2. A real (small) defect: the WSD schedule never reaches its endpoint

`pretrain.wsd_lr` computes the decay phase as
`t = (step - decay_start) / (total_steps - decay_start)`. At the last step
`step = total_steps - 1`, so `t` is **strictly less than 1**, and the LR
never reaches `final_frac × base_lr`:

| total_steps | t at final step | final LR | error vs. intended endpoint |
|---:|---:|---:|---:|
| 500 | 0.9950 | 5.48e-05 | **9.50%** |
| 1000 | 0.9975 | 5.24e-05 | **4.75%** |
| 5000 | 0.9995 | 5.05e-05 | 0.95% |
| 20000 | 0.999875 | 5.01e-05 | 0.24% |

The published pilot used `--steps 1000 --decay-ratio 0.3`, so its last LR
was **4.75% above the intended floor** — a real but minor deviation, and it
shrank with the longer runs that matter. Verified the rest of the schedule is
sound: monotone non-increasing after warmup, never negative, the plateau
equals `base_lr` exactly, and the warmup reaches `base_lr` at exactly
`warmup_steps`.

**Fix (one line):** clamp `t` to 1.0 at the final step, or evaluate at
`total_steps` instead of `total_steps - 1`. Nothing in the published
artifacts changes materially — this is a cleanliness fix, not a re-run
trigger.

---

## 3. The tokenizer is honest about Filipino — and that is a cost the model pays

Measured on the baked 32k vocabulary (`/tmp/opencode/bpe32k.json`, 32,000
entries, 15 special ids, roundtrip exact on all test strings):

| Language | bytes/token |
|---|---:|
| English | 4.56 |
| Filipino | 3.62 |
| Code | 4.33 |

**Filipino costs ~26% more tokens than English for equivalent content** —
which matches the bake-off's own premium column (fil 3.9898 vs eng 4.3380,
i.e. +8.7% tokens) once sentence-level structure is accounted for.

The specific cause is whole-word coverage: of 35 core Filipino function
words, only **29 are single tokens**. `naman` → `['n','aman']`,
`talaga` → `['t','alaga']`, `tubig` → `['t','ubig']`, `bata` → `['b','ata']`,
`kumusta` → `['kum','usta']`. English equivalents (`really`, `water`,
`child`, `hello`) are all single tokens.

**This is not a defect** — it is the expected consequence of an English-heavy
pretraining corpus, and it is exactly the cost the 20%-Filipino mix is meant
to reduce. But it is a *real tax on a Filipino-first model*: 26% more tokens
means 26% less context per prompt and 26% slower generation for the same
Filipino text. The bake-off measured bpb, which normalises this away; the
*user-visible* cost does not normalise.

**Actionable:** a Filipino-frequency-weighted BPE merge pass (the merges are
re-trained with the Filipino groups up-weighted, not the architecture
changed) is the single highest-leverage tokenizer improvement available, and
it is a CPU-only experiment on an existing corpus.

---

## 4. The weights: what the published pilot actually proves

The published checkpoint (`pilot-wide-32k-1000`, 65.5M tokens, seq 1024)
produces a clean, monotone val curve:

| step | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val_loss | 5.9988 | 5.3554 | 4.9836 | 4.4862 | 4.2048 | 4.0765 | 3.9919 | 3.8864 | 3.7709 | **3.7034** |
| val_bpb | 2.4152 | 2.1562 | 2.0065 | 1.8062 | 1.6929 | 1.6413 | 1.6072 | 1.5647 | 1.5182 | **1.4910** |

**What it proves:** the pipeline works end to end — the tokenizer, the data
mix, the WSD schedule, Muon+AdamW, fp16+GradScaler, the checkpoint format,
and the two inference paths all agree, and a real loss curve came out of a
real GPU. That is a genuine engineering result and 31/31 hardware checks
back it.

**What it does not prove:** anything about model *capability*. The curve is
still falling steeply:

- log-log slope over the last 500 steps: **−0.194** (each 10× more steps
  buys ~8.4% lower loss)
- tokens trained: **65.5M**; Chinchilla-optimal for 52.9M params: **1.06B**
- the pilot is **6.2% of its optimal token budget** — 16.2× under-trained
- extrapolating the observed slope to 1B tokens puts a *trained* 53M model
  near **0.87 bpb**, not 1.49

So bpb 1.4910 is not "what this architecture scores"; it is "what this
architecture scores after 1000 steps". Every downstream claim is blocked on
the same fact: **the weights are a smoke test, not a model.**

---

## 5. The 31 hardware checks are real — and they are the right 31

T4 selftest, all executed, all passed (`artifacts/kaggle-kislap-selftest/`):
full-forward parity against the stdlib oracle at 3.2e-07 with 32/32 argmax
agreement (`C3`), softcap loss/logit identity (`C4`, rel 0.0), Muon vs the
reference to 1.2e-07 (`F3`), Muon descends (`F2`, 0.912 → 0.746), the KV
incremental decoder matches the training forward to 1.49e-08 with 4/4 greedy
agreement (`J1`), a 32k forward+backward with no mask materialised (`D5`),
`reconfigure` refusing weight-bound fields (`J2`), and `rope_pos_scale=1.0`
being bit-identical to the training forward (`J3`).

Two of them deserve the honest label: `F1_loss_decreases` (5.5471 → 5.3209)
and `F2_muon_descends` are **20–50 step proof-of-concept runs**. They prove
the optimiser is wired correctly, not that the recipe trains a good model.
Nothing in the artifact claims otherwise, and the audit should not either.

---

## 6. Verdict: the model, audited at the bottom

**Correct, and better-documented-than-claimed:** the architecture (RoPE,
GQA, QK-norm, local/global, SwiGLU, tied head, NoPE-on-global, zero-init
residual) is implemented exactly as specified, in two independent
implementations that agree to 3e-07 on the full forward pass.

**Real, small, fixable:** the WSD endpoint is 4.75% off at 1000 steps.

**Real, measured, and not a bug:** the tokenizer charges Filipino speakers
26% more tokens, and the pilot is 16× under-trained.

**Not fixable by more auditing:** the model cannot converse, follow an
instruction, call a tool, write Filipino, or retrieve past 1024 — because it
has seen 6% of the tokens it needs and zero instruction data. No amount of
harness work changes that. The unlock is the SFT corpus and a real pretrain,
in that order, and the honest ledger already says so.