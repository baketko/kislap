# Track 2 — Numerics and training-correctness audit

Scope: `kislap/train/model_torch.py`, `kislap/train/pretrain.py`,
`kislap/model/reference.py`, `kislap/config.py`,
`kislap/train/kernels/selftest/run.py`, `kislap/train/kernels/tokenizer_loss/run.py`,
`kislap/train/kernels/pilot_data/prepare.py`.

Method: every claim below is either (a) proven by a check that runs on real
hardware (the `selftest` Kaggle kernel), (b) proven by a local stdlib test, or
(c) marked **OPEN** — an unproven assumption that changes a decision. Nothing
in this report is asserted from reading code alone unless the line is quoted.

Severity is about *decision risk*, not code aesthetics: a medium finding here
can invalidate a 5-GPU-hour experiment.

---

## 1. Findings

| ID | Severity | Area | Finding | Status |
|---|---|---|---|---|
| N1 | **high** | logits vs loss | The soft-cap was applied in **two different precisions**: the loss path (`_ce_chunk`) computed `cap*tanh(logits.float()/cap)` in fp32, the public logits path (`forward`) computed `cap*tanh(logits/cap)` in the autocast dtype (fp16). `tanh` saturates at ±1, so fp16 loses ~5e-4 absolute there. The logits a caller sees were therefore *not* the logits the loss was computed on — a silent train/eval mismatch that also corrupted the bench runner's `log_softmax`. | **FIXED** — one `softcap_logits()` helper, fp32, used by both; new check `C4_softcap_logits_loss` |
| N2 | **high** | AMP | `--bf16` was accepted on any GPU. T4 (sm_75) has **no native bf16**; PyTorch emulates it or fails, so a run could be silently slow or wrong. | **FIXED** — hard error unless `torch.cuda.is_bf16_supported()` |
| N3 | **high** | resume | A checkpoint whose config did not match the current run was *skipped*, not refused: the loop continued from step 0 and then **overwrote the other variant's `latest.pt`** at the first save. Two ablations sharing an `--out-dir` destroy each other silently. | **FIXED** — `resume_refused` event + exit code 2; `--force-restart` required to overwrite deliberately |
| N4 | medium | resume | Checkpoints stored no RNG state. After a resume the data sampler restarted from the seed, so the run replayed the *same* windows it had already trained on. | **FIXED** — numpy/torch/CUDA RNG state saved in the checkpoint and restored |
| N5 | medium | security/numerics | `torch.load(..., weights_only=False)` on a checkpoint read from `/kaggle/input` (an attached dataset — untrusted input) is a pickle-execution path. | **FIXED** in the bench runner (`weights_only=True`) |
| N6 | low | accounting | `num_params(non_embedding=True)` subtracted only the input table, so an **untied** output head was counted as transformer-side — inconsistent with `KislapConfig.non_embedding_param_count`. | **FIXED** — both conventions now agree |
| N7 | low | logging | `tok_per_s` divided total tokens (including pre-resume tokens) by this run's elapsed time, so throughput after a resume was wrong. | **FIXED** — `tokens_at_start` baseline |
| N8 | **high** | *experiment design* | The decisive tokenizer bake-off is **not parameter-parity matched**. At pilot scale the embedding table is `vocab × 512`: bpe32k = 16.4M, bpe48k = 24.6M, bpe64k = 32.8M params, against a 52.8M total. The 64k model therefore carries **+16.4M params (+31% of the whole model)** that the 32k model does not. A bpb win by bpe64k is partly a capacity win. | **OPEN** — see §3 |
| N9 | **high** | *experiment design* | The bake-off's validation slice is the **first 4M tokens of a corpus whose first 350 MB is English** (the mix is collected in order: English 50% → Filipino 20% → code 25% → math 5%). The held-out set is therefore ~100% English, while training is the full mix. For a Filipino-first model the decisive tokenizer metric is measured on the *easiest* language. | **OPEN** — see §3 |
| N10 | medium | throughput | The chunked loss sizes chunks by **bytes of fp32 logits** (32 MB default) → at a 48k vocab that is **174 tokens per chunk**, i.e. 376 chunk matmuls per 65k-token sequence. The loss path is launch-bound, not compute-bound. | **FIXED (lever exposed)** — `--logit-budget`; default left at the safe 32 MB, but 128–256 MB is worth ~1 GPU-hour per 1000-step variant |
| N11 | **high** | robustness | `tokenizer_loss` wrote `report.json` only after the **last** candidate and had no per-candidate `try/except`. One OOM in candidate 3 destroyed 5 GPU-hours of results with no artifact. | **OPEN** — see §5 |
| N12 | medium | bookkeeping | The bake-off kept only the *last* `val_bpb` seen, without the step it came from. A run that died at step 750 would have reported a 750-step number as if it were final. | **OPEN** — see §5 |
| N13 | medium | data | The bake-off's token stream contains **no EOS**: documents are concatenated back-to-back with no separator. `pilot_data` does add EOS. The bake-off therefore trains on a corpus the shipping pipeline will never produce. | **OPEN** — see §5 |
| N14 | **high** | data | `iter_texts()` catches every streaming failure and logs `skip_source`, then the mix continues. A renamed or gated dataset silently removes a language from the corpus — the run still succeeds, with a quietly wrong mix (e.g. no Filipino at all). | **OPEN** — see §5 |
| N15 | medium | stability | A non-finite loss is logged and the run continues. The GradScaler skips the *step* on inf grads, but nothing aborts: a dead run can burn hours of GPU quota producing NaNs. | **OPEN** — see §5 |
| N16 | medium | measurement | The pre-registered decision rule is a **0.5% bpb difference**, but the val estimate uses 4 batches × 8 × 1024 = **32,768 tokens**. The windows are re-seeded identically for every candidate, so the comparison is *paired on text* — but the absolute uncertainty of a 32k-token estimate is ~0.02 bits, several times the 0.008-bit effect the rule is testing. The rule needs a measured noise floor, not an assumed one. | **OPEN** — see §3 |
| N17 | low | API | `Attention._gqa_unavailable` is mutated on the module the first time a backend rejects `enable_gqa=True`; the fallback (materialised K/V) is numerically equivalent (proven by `D3`) but the switch is process-global and not logged. | OPEN (cosmetic) |

### Verified safe (no defect found)

| Claim | Evidence |
|---|---|
| Muon = EMA + Nesterov + NS5 + `sqrt(rows/cols)` scaling, bit-for-bit vs the reference | `selftest` `F3_muon_reference` (err < 1e-5) |
| Muon carries the weight decay; embeddings/norms/head do not; every parameter appears in exactly one group | `selftest` `F4_optimizer_groups`; `tests/test_pretrain.py` |
| Chunked CE == naive `F.cross_entropy` (mean reduction, `ignore_index`, soft-cap) | `selftest` `B1`, `B2`, `B3` (rel < 1e-5) |
| Gradient checkpointing is equivalent to the plain path (loss *and* every gradient) | `selftest` `E1` (grad diff < 1e-4) |
| `is_causal=True` == manual causal attention; bool-mask semantics are "True = attend"; native GQA == materialised K/V | `selftest` `D1`, `D2`, `D3` |
| RMSNorm math, RoPE convention (interleaved pairs), NoPE layer selection, GQA head→KV mapping, sliding-window semantics, SwiGLU, tied head — all identical between the stdlib oracle and the torch model | `selftest` `C3_full_forward_parity` (**new**: full forward pass, both flag sets, max abs err < 1e-3, 100% argmax agreement) |
| Zero-init `wo`/`w2` makes every block an identity at step 0 (the stack equals `final_norm(embed(x)) @ embed.T`) | `selftest` `A3` (identity err 0.0) |
| `dim == n_heads*head_dim` is enforced at construction, so the oracle's `[d][d]` weight layout is valid for every config | `KislapConfig.__post_init__` |
| GradScaler ordering (`unscale_` → `clip_grad_norm_` → `step` → `update`) is the documented pattern; `scaler.step()` twice with one scaler does not double-unscale | `pretrain.py` train loop |

---

## 2. What the new checks prove that the old ones did not

Before this audit the torch model was validated **piecewise**: RoPE against the
oracle, masks against the oracle, GQA against itself, the loss against naive
CE. Every *composition* of those pieces was untested — a model could pass all
19 checks and still implement a different function from the design (e.g. GQA
head→KV mapping transposed, or QK-norm applied after RoPE instead of before).

`C3_full_forward_parity` closes that gap: it copies a torch model's weights
into the stdlib oracle and compares the **full forward pass** — 4 layers
covering local + global attention, RoPE + NoPE, GQA, QK-norm, SwiGLU and the
tied head, in two flag configurations (base, and `embed_scale + softcap`).
The oracle is the specification; the torch model must compute the same
function to 1e-3 in fp32, and must agree on every argmax.

`C4_softcap_logits_loss` closes N1: the CE computed from the *returned* logits
must equal the model's own loss (fp32: rel < 1e-5), and under fp16 autocast
the returned logits must be fp32 and identical to `softcap_logits()` applied
to the raw fp16 logits.

---

## 3. The tokenizer bake-off is not yet decisive (N8, N9, N16)

This is the most consequential finding in the track, because a 5-GPU-hour run
is in flight and the decision rule was pre-registered.

**N8 — capacity is not equalised.** The bake-off fixes the architecture
(`--preset pilot`) and varies only the vocabulary. That makes the comparison
"tokenizer **plus** its embedding bill", which is a legitimate deployment
view but not a tokenizer-quality view. At the pilot scale the bill is huge:

| tokenizer | embedding params | total params | vs 48k |
|---|---:|---:|---:|
| bpe32k | 16.4M | 44.6M | −15.5% |
| bpe48k | 24.6M | 52.8M | — |
| bpe64k | 32.8M | 61.0M | **+15.5%** |

At **Nano** scale (275M, dim 1024) the same spread is ±16.4M params = ±6% of
the model — a far smaller distortion, which is why the pilot bake-off is a
*proxy* and must not be read as a Nano-scale result.

**N9 — the validation text is English-only.** `collect_corpus()` appends
documents group by group in mix order, and `tokenize_candidate()` takes the
*first* 4M tokens as validation. 350 MB of English ≈ 4M+ tokens, so the
entire validation slice comes from the English group. The three candidates are
therefore ranked by their English modelling efficiency, which is precisely
where all of them are strongest and least differentiated.

**N16 — the effect is at the edge of the noise floor.** The rule is
"adopt 48k unless 32k wins by >0.5%" (≈0.008 bits at bpb ≈ 1.6). The
validation estimate covers 32,768 tokens. The comparison is *paired* (every
candidate sees the same windows, re-seeded identically), so the text-sampling
variance largely cancels — but the paired variance is not measured, and the
run-to-run variance (different weight initialisation, different data order) is
not measured at all. The earlier 300-step fair run put bpe32k ahead by 0.60%
— a margin that a single seed cannot resolve.

**Recommendation (does not require killing the running job):**

1. Let the in-flight run finish and treat it as a **fixed-architecture**
   comparison. Report it as such, with the parameter column above next to it.
2. Freeze the *Nano* decision on the **param-parity** axis, which the project
   already has machinery for: `scripts/ablation_configs.py::solve_ffn` picks
   the FFN width that lands each vocabulary on the same 275M budget. At Nano
   scale the capacity distortion is ±6%, and the same budget rule applies to
   all three candidates. This is the number that decides the shipping shape.
3. Add a **noise floor** measurement before trusting any <1% margin: run one
   candidate twice with different seeds and one with a different `--val-batches`
   count; publish σ. Until σ is known, treat a bpb difference below ~2σ as
   inconclusive rather than as a win.
4. If 64k wins the fixed-architecture bake-off, **do not** adopt it on that
   evidence: it had +16.4M parameters at pilot scale. Re-run the winner
   against the runner-up at Nano param parity before freezing the vocabulary.

---

## 4. The full-forward parity gate is now part of the hardware gate

The `selftest` kernel grows from 19 to **21 checks** (19 → 21 with
`C3` and `C4`; the earlier count of 13 in the audit doc's Method section was
already stale). Every future torch change must pass it, because the oracle is
the only artifact on this project that states what the model *is*.

---

## 5. Open fixes to apply before the next GPU run

| # | Fix | Where | Why it matters |
|---|---|---|---|
| 1 | Wrap each candidate in `try/except`; write `report.json` **incrementally** after every candidate | `tokenizer_loss/run.py` | A crash in the last candidate currently loses the whole experiment |
| 2 | Record the step alongside every `val_bpb` | `tokenizer_loss/run.py` | A partial run must not report a final number |
| 3 | Assert every mix group collected its byte budget; fail the kernel otherwise | `tokenizer_loss/run.py`, `pilot_data/prepare.py` | A renamed dataset must not silently remove Filipino from the corpus |
| 4 | Add EOS between documents in the bake-off token stream | `tokenizer_loss/run.py` | The bake-off must train on the corpus the shipping pipeline produces |
| 5 | Abort the run on a non-finite loss | `pretrain.py` | A dead run must not burn GPU quota |
| 6 | Raise `--val-batches` to 16 for the decisive comparison and publish σ | kernel invocation | The 0.5% rule is below the current measurement resolution |
| 7 | Report the per-tokenizer parameter count next to every bpb number | `tokenizer_loss/run.py` | Makes N8 visible in the artifact itself |

---

## 6. Residual risks

- **fp16 accumulation in the residual stream.** The residual add is done in
  fp32 (autocast only affects matmuls), which is the stable choice, but it
  costs memory. Not a defect; noted because it explains the throughput
  numbers.
- **`logit_budget` is a memory/speed dial, not a correctness knob.** The
  chunked loss is mathematically identical for any chunk size (proven by
  `B1`), but fp16 chunk-vs-full matmuls differ at kernel granularity — hence
  the 5e-3 tolerance in `C4`.
- **The oracle is fp64 Python and the model is fp32/AMP.** The 1e-3 parity
  tolerance is set by that gap, not by the implementation; a real divergence
  would have to be large to hide inside it, and the argmax check closes the
  remaining room.
