# Can Kislap go to 1M context? — the math, and the honest ladder

Date: 2026-12-05 (supersedes the 2026-12-04 draft, whose 1M FLOPs were
1000× too high) · Question from the owner: *"Pwede bang 1M?"*
Model: Nano blueprint (20×1024, 16Q/4KV, hd 64, 3 local : 1 global, window
2048, θ=1e6, 64k target). T4 = 65 TFLOPS fp16 peak; **25% MFU assumed**.

## 1. The architecture is already the right family — with one caveat

The 3:1 local:global pattern is the long-context design family of Cohere
Command A and Llama 4's iRoPE: **local layers cost O(window) forever**, so
the quadratic price is paid only by the 1-in-4 global layers. Extending
context is therefore *not* an architecture rewrite — it is a budget and
memory question.

**Reach, however, is `n_local × window`, not `window`** (measured on the
stdlib oracle, 2026-12-05; see `audit/12` §1). Information moves through the
**residual stream**, so each local layer extends the effective receptive
field by its window: a 2-layer × window-8 config carried a token-0
perturbation to position 14, against a composition bound of 16. For Nano
that is 15 × 2048 = **30,720 tokens of local-layer reach** (46.9% of a 64k
window), and the 5 global layers carry the rest.

So the caveat is the inverse of the usual one: the local layers are **not**
the long-context mechanism, they are the *cheap* mechanism. Long-range
information travels through the 5 global layers; the 15 local layers give a
wide, cheap, near-field receptive field. At 64k the global layers cover the
whole context, so the honest contract is: *global layers = reach, local
layers = cost*.

## 2. The real costs at 1M (computed, reproducible)

| Length | Attention FLOPs¹ | + weight FLOPs² | Forward on T4 | Global KV³ | Phone? |
|---|---|---|---|---|---|
| 32k (step proven) | 2.2e13 | 1.8e13 | ~2.5 s | 168 MB | ✅ |
| 64k (planned stage) | 8.8e13 | 3.6e13 | ~8 s | 336 MB | ✅ |
| 256k | 1.4e15 | 1.4e14 | ~1.6 min | 1.3 GB | ⚠️ borderline |
| 512k | 5.6e15 | 2.9e14 | ~6 min | 2.7 GB | ❌ |
| **1M** | **2.05e16** | **5.5e14** | **~22 min** | **5.1 GB** | ❌ |

¹ 5 global layers × 16 Q-heads × hd 64, QKᵀ **and** AV: `4 × 5 × 16 × 64 × T²`
= `20480 × T²`. The old draft wrote `10240 × T²` (one matmul) and then
evaluated it at 1M as `1.0e19` — a 1000× arithmetic slip. 1M is `2.05e16`,
not `1.0e19`.
² Forward ≈ 2 × 274M params × T tokens (the MLP + projections).
³ 5 global layers × 4 KV-heads × 64 × 2 (K+V) × fp16 = **5120 bytes/token**;
local layers stay at a constant ~31 MB (window 2048) — the payoff of the
3:1 design. This is an *inference* cache, not a training allocation.

**One 1M prefill is ~22 minutes at 25% MFU, not 7 days.** That correction
does **not** make 1M training affordable:

* a full training step (fwd + bwd + recompute) is ≈3× forward ≈ **1 hour**
  per 1M-token sequence;
* 1B tokens at 1M = 1000 sequences ≈ **44 T4-days**, i.e. ~10 weeks of the
  entire 30 h/week free quota, with nothing left for ablations;
* activations at 1M are ~34 GB fp16 for this 275M model (the probe's own
  conservative estimate), so a 16 GB T4 cannot hold the forward pass at
  all. The 5.1 GB KV cache is a *second*, inference-side wall.

Decode at 1M reads ~5.4 GB of KV per token. At ~20% of the T4's 320 GB/s
that is **~84 ms/token ≈ 12 tok/s** — usable for batch/server work,
unusable as an edge feature. (The old draft printed "1.3 ms/token → 13
tok/s", which is internally inconsistent: 13 tok/s is 77 ms/token.)

## 3. What 1M actually requires (four things, not one)

1. **θ staged with the context**: 1e6 is calibrated for ~64k; 1M wants
   θ≈1e7–1e8 or YaRN-style interpolation — otherwise the low-frequency
   RoPE dims are dead weight.
2. **Long documents**: the corpus has no 1M-token documents; packing short
   docs into 1M windows teaches nothing about long-range retrieval. Need
   books/repos/long transcripts in the mix at the long stages.
3. **Memory**: 34 GB of activations does not fit a T4. A 1M run needs an
   A100/H100-class host (or aggressive offload/sequence parallelism), which
   is a different budget from the free tier.
4. **A cheaper global layer** if 1M becomes a *product* requirement, not a
   demo: global ratio 1:8 (2 of 16 layers), or attention-sinks/sliding
   global hybrid. Each is a ladder-able ablation, not a rewrite.

## 4. The cheap experiment nobody has to pay GPU-weeks for

**Inference-time context extension**: take a trained checkpoint, then probe
lengths beyond its *training* context with RoPE position interpolation (PI,
`rope_pos_scale`). One teacher-forced retrieval + perplexity pass per cell,
minutes on a T4, zero weight updates.

Implemented in `kislap/train/kernels/longctx_probe/`:

* the haystack is **real contiguous val text**, not noise and not a shuffled
  bag of tokens;
* a 6-token key is planted at depth d; the context ends with the key's first
  half as the query, so the model must attend back to copy the second half
  (15 distractors; chance = 1/16);
* each candidate is scored under **its own** prefix at ≤32k, and first-token
  only above 32k (one forward for all candidates);
* held-out perplexity on a separate contiguous window measures the
  "without perplexity collapse" half of the rule;
* every ≥16k cell asserts that all layers really switched to the chunked
  backend with native GQA off (swapping `model.cfg` alone does not
  reconfigure constructed layers);
* cells whose estimated activation memory exceeds the device budget are
  skipped with a recorded reason, so a T4 does not burn quota on a known
  1M OOM.

**Pre-registered decision rule** (restated to be adjudicable): at a given
length, PI *wins* if (a) retrieval accuracy is ≥80% across the three depths
and (b) held-out perplexity is ≤2× the in-distribution baseline. YaRN is
**not implemented**; PI is the first probe. If PI fails, YaRN/θ-staging is
the next ablation, not a silent claim.

**What can be claimed now:** the published pilots were trained at seq
**1024** (the folder names `32k`/`64k` describe the config ceiling, not the
training context). Running the probe on them measures *degradation beyond
1024*, with 4096 as the 4× point. The 64k-trained checkpoint that §4
assumes does not exist yet; the probe is built and CPU-validated, and its
first run is a baseline, not evidence of 1M capability.

## 5. The ladder this project will actually run

| Stage | Training context | Tokens | Then |
|---|---|---|---|
| Nano stage 3 | 32k | step proven on T4 (D5), training not run | — |
| Nano stage 4 | 64k | capped (the 3.4× cost note) | publish bpb + needle eval |
| Extension probe | — 0 training — | PI at 4×/8×/16× the *actual* train length | retrieval + PPL vs length |
| Only if the probe succeeds AND a product case exists | 1M | global 1:8 ablation first at pilot scale | new ADR |

## 6. Bottom line for the owner

* **64k**: yes — already the plan, hardware-proven as a *step* at 32k;
  staged θ and capped tokens are the two discipline points. Training at 64k
  is still unproven.
* **256k–512k**: plausible *for inference* after a real 64k training run;
  the PI probe is the next zero-training experiment. On a 275M model a
  512k forward fits a T4 only with the chunked backend.
* **1M**: the old "7 GPU-days per prefill" number was wrong by ~500×. The
  honest blockers are **memory** (~34 GB activations), **total compute**
  (~44 T4-days for 1B tokens), and the **5.1 GB KV cache** that breaks the
  phone/edge mission. It is a server feature requiring a bigger host and a
  global-ratio ablation — not a switch to flip.
