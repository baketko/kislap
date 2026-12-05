# Kislap vs. 2026 SOTA — what the comparison says, and what it doesn't

Date: 2026-12-05 · Method: websearch against primary sources (vendor docs,
papers, 2026 benchmarks) as required by locked requirement 13. Context7 MCP
was unreachable (ECONNREFUSED) for the whole session; PyTorch facts were
verified against `docs.pytorch.org` via DeepWiki earlier in Track 11.

Scope of the comparison: a **53M-parameter, 32k-vocab, 1024-context pilot**
trained for 1000 steps on a 200M-token Filipino/English corpus, next to
models that are 10–1000× bigger and trained 10,000× longer. The purpose is
to **place the architecture decisions in the right family** and to rank what
to build next, not to claim parity.

---

## 1. Tokenizer: bpe32k is a *small-model* choice, and the literature agrees

| Source | Finding | What it means for Kislap |
|---|---|---|
| Scaling Laws with Vocabulary (Tao et al., NeurIPS 2024) | optimal vocab size *grows* with compute: Llama2-70B should have used 216k, and 32k→43k raised ARC 29.1→32.0 | the 32k choice is right **at 53M–275M**; a larger model would want a larger vocabulary. bpe32k is a Nano-sized decision, not a universal one |
| Superseded/contemporaneous studies (COLLING 2025 industry, Wegmann 2025, MeLLM 2026) | vocab reduction is task-dependent; BPB correlates weakly with downstream performance on trained models (BLiMP, MBPP, HumanEval, GSM8K) | the project's own bake-off chose bpe32k on **BPB**, and the literature says BPB is the wrong final arbiter — it is the right *first* filter (bytes it never exists without), not a verdict |
| Practical guidance (2026) | 30k–120k is the current sweet spot; Llama 3 uses 128k; Phi-3-mini 64k; edge/mobile 10k–32k | Kislap at 32k sits at the **small end**, which is correct for the target device (a phone) |
| Kislap's own artifact (`tokenizer-loss` v7) | bpe32k 1.2774 / bpe48k 1.2908 / bpe64k 1.2739 bpb at parameter parity | bpe64k actually **won** on BPB (by 0.27%, below the pre-registered 0.5% bar), and bpe32k's win rests on the bar plus carry cost, not on the metric. **Honest reading: the decision stands, but on the decision rule, not on the measurement.** |

Verdict: **the tokenizer decision is defensible and correctly *bounded*.** The
gap to close is not the vocabulary — it is that BPB is a proxy, and the
project has no downstream metric (Belebele at chance is the honest state).

## 2. Architecture: the 3:1 local:global pattern is the right family

The blueprint's 3 local layers per 1 global layer with a 2048 window is the
same design family as Cohere Command A and Llama 4's iRoPE (the project's own
`docs/research/context-1m.md`). The payoff is arithmetic: local layers cost
O(window), so the quadratic price is paid only by 1-in-4 layers. Cross-checked
against 2026 long-context guidance, this is the standard family and not an
exotic choice.

The 16 Q / 4 KV heads (GQA) is likewise standard for 2026 small models; the
project's caution about `enable_gqa` being experimental in PyTorch's SDPA is a
real constraint, not conservatism.

## 3. Long context: the probe's result matches the literature exactly

**This is the most valuable cross-check in the audit.** The 2026-12-05 probe
measured, for the first time, what happens past the trained length:

| Kislap's measurement | 2026 literature |
|---|---|
| retrieval at chance (1/42 cells; chance 1/16) at 1k–16k | "vanilla single-needle NIAH is saturated for frontier models"; a model that fails it "has a real retrieval problem" (Klu, Oct 2026). Kislap fails it — the *floor*, not the ceiling |
| held-out PPL 12–14 across 1k–16k, no collapse | perplexity is not retrieval: models can be fluent and still unable to recall (a distinction the NIAH literature makes explicitly) |
| position interpolation (0.5×/0.25×) makes PPL **worse** | YaRN/NTK-aware guidance: scaling without a short fine-tune at the target length is the failure mode. PI's own paper needed ~1,000 fine-tune steps; YaRN claims 10× fewer tokens **with** fine-tuning. Zero-shot PI on an untrained-for-it model is documented as "poor (by design)" |
| effective context ≪ advertised | "effective context length is typically shorter than advertised limits"; retrieval falls 15–30% from 4K to 128K even for strong models |

So the honest architecture verdict: **the shape is right, the recipe is not
trained.** The ladder to a real long-context model is what the research says
it is — YaRN (not plain PI) plus a short fine-tune at the target length, or
train natively at the target length.

## 4. What "hyper advanced" costs, ranked against 2026 practice

| Feature | What 2026 practice requires | Kislap today | Cost |
|---|---|---|---|
| **Instruction following / chat** | SFT on instruction data | absent (no chat data at all) | ~10 GPU-h + teacher API |
| **Coding / agentic coding** | (a) SFT with tool trajectories, (b) a code eval suite | harness only (P7 scripted gate passes) | SFT + eval build |
| **Tool use** | SFT with tool schemas; the model emits structured calls | wire translation done; weights cannot emit calls | same SFT corpus |
| **Long context** | YaRN + short fine-tune, or native training at length | probe says zero-shot PI hurts | ~5–6 T4-days for the 64k stage |
| **Multimodal** | vision encoder + projector + a caption/VQA corpus; freeze the encoder and train the projector (+ top 2–4 LLM layers) to cut compute ~90% (NanoVLMs: up to 10× smaller VLMs than SOTA small VLMs are coherent) | absent — no image path anywhere in the repo | the largest single jump, and the largest payoff |
| **Sub-agents / memory / RAG / sandbox** | these are *harness* features, and they are genuinely solved in this repo | implemented, tested, scripted | build SFT data that uses them |
| **Terminal use** | non-interactive command runner | implemented (no PTY) | — |

The pattern the comparison exposes: **Kislap has built the whole harness and
none of the model.** Every capability claim in the repo is a harness claim,
and the single unlock is the SFT corpus.

## 5. The honest one-line comparison to SOTA

* **Tokenizer** — 32k, a small-model choice, correct for the device size.
* **Architecture** — the right long-context family (3:1 local:global, GQA,
  window 2048, θ=1e6); nothing exotic, nothing wrong.
* **Training** — 65M tokens at seq 1024. This is ~4 orders of magnitude
  below what any published model that *converses* has seen. No SOTA claim is
  possible or made.
* **Capabilities** — text continuation only. The bench, chat, tool, RAG,
  long-context and multimodal behaviours do not exist in the weights.
* **Harness** — this is where the project is genuinely strong: both wire
  formats, tool-call translation, MCP, subagents, memory, RAG, sandbox tiers,
  compaction that survives restarts, Verified Mode. All of it would work the
  day the weights can drive it.

--- 

### Sources

* "Scaling Laws with Vocabulary" — Chaofan Tao et al., NeurIPS 2024 (vocab vs
  compute; ARC 29.1→32.0 from 32k→43k).
* COLLING 2025 industry, "Efficient Vocabulary Reduction for Small Language
  Models" (vocab reduction task-dependence).
* Wegmann et al., Feb 2025; MeLLM 2026 "Benchmarking BPE Tokenizers …
  with Bits per Byte" (32k/64k task-dependence; BPB↔downstream weak).
* Klu, Oct 2026; NVIDIA RULER (Hsieh et al., 2024); LongBench Pro 2026
  (effective ≪ advertised context; retrieval −15–30% at length).
* RoPE/YaRN surveys 2026 (YaRN = frequency-selective scaling + attention
  temperature; "use vendor's own config"; minimal fine-tune for real gain;
  a static factor can hurt short-text quality).
* LLaVA/NanoVLMs (arXiv 2502.07838) — encoder + projector + frozen-encoder
  training; VLM architecture surveys 2026.
* PyTorch 2.15 docs (AMP multi-optimizer rule; `checkpoint(use_reentrant=False)`;
  SDPA `enable_gqa` experimental; FlashAttention rejects non-null masks).
* Anthropic Messages API docs (streaming event sequence, no `[DONE]`).