# Can Kislap go to 1M context? — the math, and the honest ladder

Date: 2026-12-04 · Question from the owner: *"Pwede bang 1M?"*
Model: Nano blueprint (20×1024, 16Q/4KV, hd 64, 3 local : 1 global, window
2048, θ=1e6, 64k target). T4 = 65 TFLOPS fp16 peak; 25% MFU assumed.

## 1. The architecture is already the right family — with one caveat

The 3:1 local:global pattern is exactly the long-context design of Cohere
Command A and Llama 4's iRoPE: **local layers cost O(window) forever**, so
the quadratic price is paid only by the 1-in-4 global layers. Extending
context is therefore *not* an architecture rewrite — it is a budget question.

## 2. The real costs at 1M (measured, not vibes)

| Length | Prefill attention FLOPs¹ | T4 time (25% MFU) | Global KV cache² | Phone? |
|---|---|---|---|---|
| 32k (proven) | 1.1e16 | ~11 min incl. rest | 164 MB | ✅ |
| 64k (planned stage) | 4.2e13 attention-only | seconds | 335 MB | ✅ |
| 256k | 7.1e14 | ~44 s | 1.3 GB | ⚠️ borderline |
| 512k | 2.8e15 | ~3 min | 2.6 GB | ❌ |
| **1M** | **1.0e19** | **≈ 7 days** | **5.1 GB** | ❌ |

¹ 5 global layers × 16 Q-heads × hd 64: `10240 × T²` FLOPs (QKᵀ + AV).
² 5 global layers × 4 KV-heads × 64 × 2 (K+V) × fp16; local layers stay at
a constant ~31 MB (window 2048) — that is the payoff of the 3:1 design.

Decode at 1M is fine (~1.3 ms/token → ~13 tok/s); **prefill is the wall**:
one 1M-token sequence costs about a week of one T4. Training at 1M is
therefore out of reach on free tiers, full stop.

## 3. What 1M actually requires (three things, not one)

1. **θ staged with the context** (already flagged by the research note):
   1e6 is calibrated for ~64k; 1M wants θ≈1e7–1e8 or YaRN-style
   interpolation — otherwise the low-frequency RoPE dims are dead weight.
2. **Long documents**: the corpus has no 1M-token documents; packing short
   docs into 1M windows teaches nothing about long-range retrieval. Need
   books/repos/long transcripts in the mix at the long stages.
3. **A cheaper global layer** if 1M becomes a *product* requirement, not a
   demo: global ratio 1:8 (2 of 16 layers), or attention-sinks/sliding
   global hybrid. Each is a ladder-able ablation, not a rewrite.

## 4. The cheap experiment nobody has to pay GPU-weeks for

**Inference-time context extension**: train 64k properly, then test
256k–512k–1M *inference* with RoPE interpolation/YaRN on the SAME
checkpoint — one needle-in-a-haystack pass per length, minutes on a T4.
This answers "does the model generalize beyond its training context?"
for free, and it is exactly the kind of pre-registered experiment the
ladder already runs (decision rule: needle retrieval >80% at 4× the
trained length without perplexity collapse).

## 5. The ladder this project will actually run

| Stage | Training context | Tokens | Then |
|---|---|---|---|
| Nano stage 3 | 32k | ✅ proven on T4 (D5) | — |
| Nano stage 4 | 64k | capped (the 3.4× cost note) | publish bpb + needle eval |
| Extension probe | — 0 training — | YaRN/interpolation at 256k/512k/1M | needle + perplexity vs length |
| Only if the probe succeeds AND a product case exists | 1M | global 1:8 ablation first at pilot scale | new ADR |

## 6. Bottom line for the owner

* **64k**: yes — already the plan, already hardware-proven at 32k, staged
  θ and capped tokens are the two discipline points.
* **256k–512k**: yes *for inference*, cheaply, after 64k training — the
  YaRN probe is the next zero-training experiment.
* **1M**: physically possible for the architecture, economically
  impossible to *train* on free T4 tiers (≈7 GPU-days per 1M-token
  prefill), and the 5.1 GB KV cache breaks the phone/edge mission. The
  honest route to 1M is the probe (§4) plus a global-ratio ablation — and
  even then it is a server feature, not an edge feature.
