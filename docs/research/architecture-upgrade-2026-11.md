# Architecture & tokenization upgrades — 2026-11

Status: **adopted** (items 1–3), **already in the blueprint** (4–7),
**ablation pending** (8–10), **rejected/deferred** (11–14).
Evidence gathered from DeepWiki (`karpathy/nanochat`, `huggingface/smollm`,
`google-deepmind/gemma`, `KellerJordan/modded-nanogpt`, `QwenLM/Qwen3`) and
Context7 (PyTorch SDPA). Every PyTorch claim is pinned by a
`kaggle-selftest` check, because the phone cannot import torch.

The question this answers: *what actually moves a 275M model's quality per
unit of free-T4 compute?* Not "what is fashionable".

---

## 1. Ranked recommendations

| # | Change | Evidence | Effect | Cost | Status |
|---|---|---|---|---|---|
| 1 | **Zero-init `wo` and `w2`** | modded-nanogpt lists zero-init of projection layers as a significant speedrun win | every block starts as an identity; output projections get a clean gradient before the residual stream is polluted | none | **adopted** (`zero_init_residual`) |
| 2 | **Exclude embeddings from weight decay** | SmolLM3 ablation: decaying the token table destabilises training | rare-token vectors stop being shrunk toward zero | none | **adopted** (`wd_exclude_embeddings`) |
| 3 | **Native SDPA GQA** (`enable_gqa=True`) | PyTorch docs: q heads % kv heads == 0, k heads == v heads; CUDA flash/cuDNN/math backends | removes the `repeat_interleave` materialisation of K/V: less memory, less bandwidth, identical math | none (fallback if a backend rejects it) | **adopted** (`use_gqa_sdpa`) |
| 4 | **NoPE every 4th layer** | SmolLM3: improved long context without hurting short context | 5 of 20 layers carry no positional rotation; the model must use content for those | none | already in (`nope_every=4`) |
| 5 | **QK-norm before RoPE** | Gemma 3 applies separate RMSNorms to q/k *before* rotation | bounds attention logits, stabilises fp16 | 2 × head_dim params/layer | already in (`use_qk_norm`) |
| 6 | **3 local : 1 global, window 2048** | nanochat `SSSL`; Gemma 3 uses 5:1 with window 512 at 270M/1B | O(window) attention for 75% of layers, full context every 4th | none | already in (`layer_pattern`) |
| 7 | **Depth as the size dial** (20×1024, aspect 51) | nanochat: `model_dim = depth × 64`; a thinner, deeper model beat aspect ratio 128 | more layers at fixed params generally wins at small scale | none | already in |
| 8 | **`head_dim` 128 instead of 64** | nanochat defaults to 128; Gemma 3 uses 256 | fewer, wider heads; same kv_dim, so it is a pure granularity test | none | **ablation** (`nano_hd128`) |
| 9 | **Logit soft-cap 30 + embedding scale √dim** | modded-nanogpt: softcap 30→15 gave 7% speedup; Gemma 3 scales embeddings by √dim — but Gemma 3 ships *without* a final soft-cap | bounds logits in fp16, fixes residual-stream magnitude | none | **ablation** (`nano_v2`) |
| 10 | **Untied embeddings** | modded-nanogpt record table attributes 12.0 → 10.8 min to target loss | better loss per step at fixed compute | **+49M params (+17.5%)** — not a fair swap at 275M | **ablation** (`nano_untied`) |
| 11 | Sandwich norms (pre+post) | Gemma 3 sets both post-norm flags | smoother residual stream | +2 RMSNorms/layer (~1.6% params, +compute) | rejected: no evidence at 275M, and it taxes the smallest model most |
| 12 | ReLU² instead of SwiGLU | modded-nanogpt: ReLU² 1–2% over GELU | — | SwiGLU is the stronger LM baseline; the comparison in the repo is against GELU | rejected |
| 13 | Attention sinks, PLE, cross-layer KV | no ablation at ≤300M in the surveyed repos | — | params + complexity | deferred (flags exist, off) |
| 14 | Value embeddings | modded-nanogpt | helps at speedrun scale | +params | deferred |

### Why 1–3 are unconditional

They are *free*: no parameter change, no extra compute, and each has a
numerical invariant we can assert.

- Zero-init: at step 0 the whole stack must equal the 0-layer model
  (`final_norm(embed(x)) @ embed.T`). Selftest `A3` asserts max error `< 1e-6`.
- Weight decay: the audit found that with Muon owning every 2D non-embedding
  weight and embeddings excluded, `--weight-decay 0.1` reached **nothing**.
  Decay now rides on Muon (decoupled), embeddings and norms stay at 0.
  Selftest `F4` asserts `muon.weight_decay == 0.1` and that no AdamW group
  decays.
- GQA: selftest `D3` asserts native GQA equals materialised K/V repeats at
  both the kernel level (`err 0.0`) and the full-model level (`err 0.0`), and
  reports whether the native backend was actually used.

---

## 2. Tokenization: the measured result

Bake-off: identical text, identical model size (53M), identical 1000 steps,
val bits/byte on a held-out slice (vocabulary-invariant, so it is the only
fair cross-tokenizer metric).

| tokenizer | val_bpb | bytes/token | relative bpb |
|---|---:|---:|---:|
| bpe48k | **1.2844** | 4.524 | 1.000 |
| bpe32k | 1.3047 | 4.342 | +1.6% |
| bpe48k_nopretok | 1.3657 | 5.183 | +6.3% |

Two findings that change decisions:

1. **Compression is not quality.** `bpe48k_nopretok` packs 14.6% more bytes
   per token and still loses by 6.3% on bits/byte. The GPT-2-style regex
   pretokenizer is worth more than 3.5k extra merges. Choosing a tokenizer by
   compression alone (the original plan) would have picked the worst model.
2. **The 48k vs 32k gap is provisional.** That run started *before* the
   per-vocabulary fix: the 32k candidate was scored against a 48k head with
   16k never-used rows. The handicap is bounded by
   `ln(48000/32000) = 0.405` nats ≈ **0.135 bpb** at 4.34 bytes/token, and the
   model can push dead logits down over training — but a 0.020 bpb gap is well
   inside that range. A fair re-run is running now.

Decision rule: adopt 48k unless 32k wins by more than 0.5% on the fair re-run.
32k would save 16.4M embedding params (6.0% of the model) and a third of the
LM-head compute, so it needs to be *clearly* worse to lose.

### The vocabulary budget argument (favours 32k)

nanochat uses exactly 32768 = 2^15 tokens and says why: 32k avoids "spending
too much of a small model's parameter budget on embeddings while retaining
compression". It is not a rounding choice. Two supporting details:

- Since `nanochat` unties its embeddings, a 32k vocabulary costs it ~50M
  parameters at width 768 — and its scaling law deliberately counts
  **transformer matrices + `lm_head`, excluding the token embedding table**,
  i.e. the embedding is treated as a tax, not as capability.
- Our tied 48k table is 49.2M parameters = **17.9%** of Nano. At 32k it would
  be 32.8M = 13.4%. The 16.4M difference is 1.45 Nano layers (11.27M each) or
  5.8 pilot layers — real depth, not a rounding error.

So 48k has to win on merit, not by default.

### Number handling (a 5th candidate)

nanochat's tokenizer chunks digit runs **1–2 digits at a time**; it reports
having tested several patterns and found `{1,2}` best, explicitly to avoid
wasting tokens on numbers at a small vocabulary. Our mix is 25% code + 5% math,
and our current pretokenizer uses GPT-2's `\p{N}+` (whole digit runs), so
numbers are encoded as whatever merges the corpus produced — usually several
tokens per long literal.

`kislap/train/kernels/tokenizer_bakeoff/bakeoff.py` now trains a
`bpe48k_digits` variant with the same GPT-2 pattern except ` ?\p{N}{1,2}`,
plus a `KISLAP_TOKENIZER_VARIANTS` selector so a targeted re-run is cheap.
This is **unverified**: the regex pipeline has not been executed (no
`tokenizers` on the phone), so the first Kaggle run of that variant is also a
test of the pretokenizer construction. Run it only after the 32k/48k decision,
since the two compete for the same slot.

---

## 3. The ablation ladder

`scripts/ablation_configs.py` emits single-variable configs, each within 1% of
the blueprint's parameter count (except the deliberately-unfair `untied`), so a
val_bpb delta is attributable to shape rather than capacity.

Nano (the shipping decision):

| variant | params | vs base | what changes |
|---|---:|---:|---|
| `nano_base` | 274,640,384 | — | locked blueprint |
| `nano_deep` | 276,161,472 | +0.55% | 24×960, ffn 2560 (SmolLM2 proportions) |
| `nano_wide` | 274,750,592 | +0.04% | 16×1152, ffn 3072 |
| `nano_hd128` | 274,642,944 | +0.00% | 8 q heads × 128 (kv_dim unchanged) |
| `nano_win512` | 274,640,384 | +0.00% | local window 512 instead of 2048 |
| `nano_all_rope` | 274,640,384 | +0.00% | `nope_every=0` |
| `nano_v2` | 274,640,384 | +0.00% | embed scale √dim + softcap 30 |
| `nano_untied` | 323,792,384 | +17.9% | untied head (not param-parity) |

Pilot proxies (53M, ~1.7 h per 1000-step variant on a T4 — measured: 5,906 s
for 1000 × 65,536 tokens at 11,263 tok/s): `pilot_base`, `pilot_deep`,
`pilot_wide`, `pilot_hd128`, `pilot_win512`, `pilot_all_rope`, `pilot_v2`.
Shape results at pilot scale are **directional only** — the depth:width ratio
is not the Nano ratio.

Run one:

```bash
python3 scripts/kaggle_run.py pilot_train --gpu \
    --kernel-source caasiyatnilab/kislap-pilot-data \
    --ablation pilot_v2 --env KISLAP_STEPS=1000
```

**Decision rule** (fixed before looking at results, to avoid motivated
reading): adopt a change if it improves val_bpb by >0.5% at equal tokens and
costs <5% throughput; on a tie, keep the simpler or faster option. Shape
changes need the pilot result *and* a Nano confirmation run before they touch
the default.

Budget: 7 pilot variants ≈ 12 GPU-hours (1.7 h each at the measured 11.3k
tok/s). Kaggle gives ~30 h/week, so the ladder fits in one week alongside the
tokenizer re-run. The Nano shape runs are only paid for survivors.

---

## 4. What this can and cannot deliver

The request was to make Nano able to "defeat same-level and beyond" models.
Being precise about that:

- **Same level (≤350M open models).** Plausible to be *competitive*, and
  plausibly better on Filipino. None of SmolLM2-360M, Qwen3-0.6B or
  Gemma-3-270M is Filipino-first: their Filipino is a side effect of web data.
  A 48k tokenizer trained with 20% Filipino, a Filipino-held-out eval, and
  Filipino SFT is a real, defensible edge on that slice.
- **Beyond level (>1B).** Not on knowledge or reasoning. No combination of
  zero-init, soft-caps and GQA closes a 4–10× parameter gap; those tricks buy
  single-digit percentages. Anyone claiming otherwise is selling something.
  What *can* beat a bigger model is a narrower contract: tool calling, FIM,
  strict-format output, Filipino grammar, and "say I don't know" behaviour —
  all verifiable, all cheap to train, all measurable.
- **The leverage is not the transformer.** It is (a) the tokenizer/data
  mixture, (b) Verified Mode refusing to claim unverified things, and (c) the
  agent harness. Architecture is table stakes; those three are the product.

So the honest target for Nano is: **best-in-class at 275M on Filipino+English
and tool use, measured on a bench suite we publish, with every number
reproducible from a kernel.** Not "beats GPT-4".

Bench suite to freeze before post-training (so the claim is falsifiable):
Belebele `fil_Latn`, GlobalMMLU `fil`, `tl` Wikipedia perplexity/bpb,
HumanEval + MBPP (code), IFEval (instruction following), and a held-out
Filipino grammar/cloze set. Every score gets a seed and a kernel id.

---

## 5. Open questions

- Does digit-aware pretokenization (`\p{N}{1,2}`) buy anything on code/math at
  48k, or only at 32k where nanochat measured it?

- Does the 48k advantage survive the per-vocab re-run? (running)
- Does `head_dim` 128 help at 275M, or is 64 enough when QK-norm is present?
- Is a 512 window enough at 64k context, or does it starve long-range
  retrieval? Needs a needle-in-a-haystack probe, not just val_bpb.
- Untied embeddings: worth +17.9% params at 275M, or only at speedrun scale?
