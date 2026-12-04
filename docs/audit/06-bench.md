# Track 6 — Bench: the measurement protocol (frozen 2026-11-25)

Purpose: make every capability claim **falsifiable** before post-training
starts, so the target cannot be chosen after seeing the results. This is the
requirement behind "100% only via Verified Mode" — a claim with no measurement
behind it is decoration.

Status: protocol frozen. The runner is specified but not yet built. No model
has been trained yet, so nothing here is a result.

> **Status 2026-12-04:** the runner now **exists**
> (`kislap/train/kernels/bench/run.py`) and was fixed in this round
> (deterministic checkpoint selection, correct choice scoring) — but it has
> **never been executed**, so no score exists. The XNLI correction below
> stands; the runner records the NLI slot as `UNAVAILABLE`, and the only
> real NLI option (BATAYAN `SEA-NLI`) is manual-gated.

> **Correction 2026-12-02 (does not unfreeze the protocol's intent):** this
> document names **XNLI-fil** as a task source. That dataset does not exist —
> `facebook/xnli` has no Filipino config — and NewsPH-NLI is a loading-script
> dataset that `datasets>=3` refuses to load. The NLI slot is recorded as
> `UNAVAILABLE` by the runner until the **Batayan NLI** integration fills it
> (BATAYAN, ACL 2025, MIT — the native-speaker-validated Filipino suite this
> protocol's spirit already pointed at). The Belebele tgl/ceb tasks and the
> 13-gram decontamination rule are unchanged, and the runner now reads the
> real Belebele schema (`kernels/bench/run.py::build_belebele`).

---

## 1. Why the first runner is loglikelihood-only

There is no inference server yet — no llama.cpp, no vLLM, no GGUF export, no
generation loop. Generation-based tasks (IFEval, HumanEval, MBPP) therefore
**cannot** run in the first runner: they need sampling, stop conditions and
(exec for code) an execution sandbox.

The first runner scores **teacher-forced multiple choice**: for each item it
computes the summed log-probability of each candidate continuation under the
model and picks the argmax. This needs no generation, no serving stack and no
stopping logic — just a forward pass. It measures exactly what pretraining
optimises, which is what we want to compare across tokenizer/shape variants.

Generation-based tasks move to M7, behind the serving architecture in §4.

## 2. Protocol

Every task: **0-shot**, greedy-equivalent (no sampling), fixed prompt template,
fixed item count, one published JSON artifact per checkpoint.

| Task | Dataset id | Config / split | Items | Metric | Decoding | Est. runtime (T4) | Access |
|---|---|---|---:|---|---|---|---|
| Filipino reading comprehension | `facebook/belebele` | `tgl_Latn`, `test` | 112 (all) | accuracy (argmax loglikelihood over 4 options) | teacher-forced | ~4 min | ungated |
| Cebuano negative control | `facebook/belebele` | `ceb_Latn`, `test` | 112 | accuracy | teacher-forced | ~4 min | ungated — **must stay low**; Cebuano is a different language from Filipino |
| Filipino NLI | `facebook/xnli` | `fil`, `test` | 5010 (subsample 1000, fixed seed) | accuracy | teacher-forced | ~8 min | ungated |
| Filipino knowledge | `CohereLabs/Global-MMLU-Lite` | the Filipino/`fil` split — **config name to be confirmed by listing repo files** | 100 | accuracy | teacher-forced | ~3 min | ungated |
| Filipino cloze (own holdout) | our own `val/val_00000.bin` | held-out slice, never trained on | 2000 | bits/byte + accuracy of top-1 continuation | teacher-forced | ~5 min | internal |
| English control | our own `val/val_00000.bin` (English share) | same | 2000 | bits/byte | teacher-forced | ~2 min | internal |
| Instruction following | `google/IFEval` | test | 541 | strict/loose instruction-match | **needs generation → M7** | — | ungated |
| Code generation | `openai/openai_humaneval`, `google-research-datasets/mbpp` (`sanitized`) | test / test | 164 / 257 | pass@1 | **needs generation + exec → M7** | — | ungated |
| Taglish input robustness | our own held-out Taglish probes (from `docs/research/`) | — | 100 | input-understood rate, **output must not be Taglish** | generation → M7 | — | internal |

Notes that are part of the protocol, not optional:

- **`tgl_Latn`, not `fil_Latn`.** Belebele has 122 configs; the Filipino one is
  `tgl_Latn` (`ceb_Latn` is Cebuano). Verified against the HF dataset card.
- **The Cebuano row is a trap detector.** If a model scores as well on
  `ceb_Latn` as on `tgl_Latn`, it has learned "some Philippine language" rather
  than Filipino — which is exactly the failure mode to avoid for a
  Filipino-first product.
- **Taglish is input-only.** The Taglish row checks that the model *understands*
  Taglish input and that the *output* is Filipino or English, never Taglish.
  That check needs generation, so it lives in M7, but the rule is frozen now.
- **bits/byte is the primary metric** for model comparison (vocabulary-invariant);
  accuracy is primary for task comparison.

### Decontamination (mandatory)

The pretraining mix includes Filipino web text (`uonlp/CulturaX` `fil`,
`HuggingFaceFW/fineweb-2` `fil_Latn`, `MaAIos/HLPT2.0-filipino-subset`,
`MaAIos/c4-filipino-subset`). Belebele `tgl_Latn` and XNLI `fil` are Filipino
web-derived text, so **overlap is likely**. Every eval item is checked against
the training shards with 13-gram shingle hashes; any item with a matching
shingle is dropped and the drop count is published with the score. A score
without a published decontamination count is not a result.

## 3. Minimal runner spec

```
kislap/train/kernels/bench/
    run.py          # the only file the Kaggle runner pushes
```

Flow:

1. **Inputs.** Checkpoint from `/kaggle/input` (a Kaggle dataset of the run's
   `latest.pt`) or from HF; the tokenizer from
   `https://huggingface.co/Caasiyatnilab/kislap-tokenizers/resolve/main/<tok>.json`;
   datasets from the HF Hub (internet is enabled on the kernel).
2. **Model.** `KislapConfig` from the checkpoint's saved `config` (the
   pretrain loop already stores `asdict(cfg)` in the checkpoint), then
   `KislapTorch(cfg)` and `load_state_dict(state["model"])`.
3. **Scoring.** For each item: build `context + candidate` as one token
   sequence, run one forward pass, take the log-probabilities of the candidate
   tokens only, sum them, and also record the length-normalised value. The
   argmax over candidates is the prediction. Batched, `torch.no_grad()`,
   fp16/bf16 autocast, fixed seed.
4. **Artifact.** `bench.json` + `bench.md` in `/kaggle/working`, one row per
   task with: `task`, `dataset`, `config`, `n_items`, `n_dropped_decontam`,
   `metric`, `value`, `checkpoint_sha256`, `tokenizer_id`, `vocab_size`,
   `config_sha256`, `git_commit`, `seed`.

Artifact schema (fixed):

```json
{
  "model": {"checkpoint_sha256": "...", "git_commit": "...", "config": {...},
            "tokenizer_id": "bpe32k", "vocab_size": 32000},
  "seed": 1337,
  "tasks": [
    {"task": "belebele_tgl", "dataset": "facebook/belebele", "config": "tgl_Latn",
     "n_items": 112, "n_dropped_decontam": 0, "metric": "accuracy", "value": 0.0}
  ],
  "created_utc": "2026-11-25T00:00:00Z"
}
```

Invocation:

```bash
python3 scripts/kaggle_run.py bench --gpu \
    --bundle kislap/config.py,kislap/model/reference.py,kislap/train/model_torch.py \
    --kernel-source caasiyatnilab/kislap-nano-ckpt --no-download
```

`--no-download` for the first pass; the full artifact is fetched once the
pipeline is proven.

### Anti-gaming rules (frozen before any training)

1. Eval splits are frozen by **content hash** (sha256 of the sorted item
   ids), not by a version tag that can be re-cut.
2. A **private holdout** (25% of each task) is kept outside the repository and
   outside the Kaggle account's public datasets; only its aggregate score is
   ever published. It is run at most twice per model version.
3. The decontamination count is published with every score.
4. The prompt template lives in the kernel source and is hashed into the
   artifact.
5. Post-training may not change eval data, templates, item counts or
   decontamination rules. Changing them means a new benchmark version and
   re-running **every** model, including the baselines.
6. Baselines are re-run in the same kernel and same session as Kislap, so
   prompt formatting differences cannot favour us.

## 4. Serving architecture for M7 (de-risking only — not built here)

The requirement is that Nano runs inside **OpenCode, Cline, Kilo, Claude Code,
DeepSeek Harness and Codex**, and survives context compaction. Researched
2026-11-25 against current docs:

| Harness | API it speaks | How to point it at Kislap | Source |
|---|---|---|---|
| **OpenCode (V2)** | OpenAI-compatible | custom provider, `package: "@opencode/ai/providers/openai-compatible"`, `baseURL: http://127.0.0.1:PORT/v1` | opencode.ai/docs/providers |
| **Claude Code** | **Anthropic Messages** (`/v1/messages`) | `ANTHROPIC_BASE_URL` — and it does **not** translate, so the endpoint must speak Anthropic Messages. Base URL must **not** include `/v1` (Claude Code appends `/v1/messages`). Sends `thinking` blocks, `anthropic-beta` headers and tools | code.claude.com/docs/en/llm-gateway-protocol |
| **Cline / Kilo** | OpenAI-compatible (and Anthropic-compatible) | base URL field | product docs |
| **Codex** | OpenAI-compatible base URL | provider `base_url` config | product docs |
| **DeepSeek Harness** | OpenAI-compatible (to be verified) | base URL | — |

Serving options:

- **vLLM** can load **HuggingFace safetensors directly — no GGUF conversion** —
  and serves an OpenAI-compatible `/v1/chat/completions` + `/v1/models`, with
  **tool calling** via OpenAI-style `tools` (JSON Schema `parameters`) and
  `--enable-auto-tool-choice --tool-call-parser <model>`. Its 230M reference
  model needs ~0.5 GB BF16 and ~1 GB VRAM, so Nano is far inside its
  envelope. (Source: DeepWiki `vllm-project/vllm`, LFM2.5-230M recipe.)
- **llama.cpp** is the GGUF/CPU/edge route. Its repo is not indexed on
  DeepWiki, so nothing is asserted here beyond the well-known shape: it
  consumes GGUF, not safetensors. **Not needed for harness compatibility.**

**Recommendation — one process, two API surfaces.** Build **Kislap Serve**: a
single small stdlib-compatible HTTP server that (a) speaks OpenAI-compatible
chat completions for OpenCode/Cline/Kilo/Codex/DeepSeek Harness, and (b)
exposes an Anthropic Messages route for Claude Code that translates to the
same core. One model, one inference stack, one port, no third-party runtime
dependency (consistent with "Ollama is recon only"). vLLM/llama.cpp are
reference implementations for the protocol, not dependencies.

Hard requirement this creates: the model must emit **tool calls as JSON** that
survives the OpenAI schema, and Claude Code additionally requires streaming,
`thinking` blocks and the `anthropic-beta` headers to be tolerated. That is a
post-training data-format requirement (M6), not just a serving detail — it has
to be in the SFT mix from day one.

## 5. Build order

| # | Item | Needs | Milestone |
|---|---|---|---|
| 1 | Decontamination utility (13-gram shingle check vs training shards) | training shards | M4 |
| 2 | `bench` kernel: cloze (own holdout) + Belebele `tgl_Latn` + `ceb_Latn` | a checkpoint | M4 |
| 3 | XNLI `fil` + Global-MMLU Filipino split | #2 | M4 |
| 4 | Baseline runs in the same kernel (Llama-3.2-1B-class and SmolLM2-360M-class, teacher-forced) | #2 | M4 |
| 5 | Kislap Serve: OpenAI-compatible + Anthropic Messages routes | #2 | M7 |
| 6 | Generation tasks: IFEval, HumanEval, MBPP, Taglish output check | #5 | M7 |
| 7 | Six-harness smoke tests (one prompt + one tool call through each client) | #5 | M7 |

Item 4 matters as much as the others: "beats same-level models" is a
*comparison*, so the comparison models must be scored by the identical code
path, with the identical prompt, in the identical kernel.

## 6. Sources

- `facebook/belebele` dataset card — 122 configs, `tgl_Latn` and `ceb_Latn`
  confirmed by the HF datasets API, 2026-11-25.
- `CohereLabs/Global-MMLU-Lite` — ungated; Filipino config name still to be
  confirmed by listing repo files.
- `facebook/xnli`, `google/IFEval`, `openai/openai_humaneval`,
  `google-research-datasets/mbpp` — all ungated, verified 2026-11-25.
- vLLM: DeepWiki `vllm-project/vllm` (LFM2.5-230M recipe; `vllm serve`;
  OpenAI-compatible endpoints; `--enable-auto-tool-choice`), 2026-11-25.
- OpenCode V2: opencode.ai/docs/providers (custom provider with
  `@opencode/ai/providers/openai-compatible` + `baseURL`), 2026-11-25.
- Claude Code: code.claude.com/docs/en/llm-gateway-protocol and
  /env-vars (`ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`), 2026-11-25.
