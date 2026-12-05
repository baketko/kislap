# Agent notes — kislap/

Navigation pointers for agents working in this repo. Keep it short.

## Run the checks (always before claiming "done")

```bash
bash scripts/check.sh          # unit tests + end-to-end smoke; must be green
```

## GPU quota is the scarcest resource — CPU-validate first

The weekly Kaggle GPU budget (30 h) is the binding constraint. **Never
push a changed kernel straight to GPU.** The selftest suite runs on
Kaggle's **free CPU tier** (`make selftest-cpu`): it self-skips the
intrinsically-GPU checks and executes all the logic. Workflow for any
kernel/check change:

```bash
make selftest-cpu   # free; catches logic/shape/dtype bugs for 0 GPU minutes.
                    # DDP and the 32k step are separate GPU-only checks (D5);
                    # the CPU run reports them as skipped, not passed.
make selftest       # only after the CPU run is green
```

## Golden rules

- **On-device code is stdlib-only.** The phone's Python has no numpy/torch. Do not add
  third-party imports to `kislap/` modules that local tests import. GPU/heavy code lives
  in `kislap/train/` (PyTorch) and runs on Kaggle/Colab, where it gets its own tests.
- **Tests are part of the definition of done.** New module → new test in `tests/`.
  Anything touching torch/datasets/tokenizers must also be proven by
  `make selftest` (Kaggle GPU), because the phone cannot import them.
- **Secrets never enter git or chat.** The vault (`~/.kislap/vault.json`, 0600) and
  opencode's own credential store are the only homes for keys. NIM key can be read
  read-only via `kislap.nim.key_from_opencode_db()`.
- **Docs live in `docs/`** — research intel in `docs/research/`, decisions in `docs/decisions/`.

## Layout

- `kislap/config.py` — architecture blueprint + param counts (see tests for exact numbers)
- `kislap/model/reference.py` — stdlib forward pass; the correctness oracle
- `kislap/data/bpe.py` — smoke BPE; `kislap/data/audit.py` — corpus audit
- `kislap/data/tokenizer.py` — stdlib `tokenizer.json` loader (byte-level BPE,
  GPT-2 split, specials, ByteLevel decode); parity-tested against HF `tokenizers`
  on Kaggle (`tests/fixtures/tokenizer_parity.json`)
- `kislap/sandbox/t0.py` — rlimit subprocess sandbox (T0)
- `kislap/nim.py` — NVIDIA NIM client (teachers / Boosted mode)
- `kislap/console/` — vault + local web console
- `kislap/train/kaggle_api.py` — stdlib Kaggle REST client (push/status/output)
- `kislap/train/jobs.py` — kernel metadata + **auto-bundler** (`bundle_sources`)
- `kislap/train/hf_hub.py` — stdlib HF Hub helper (create repo / upload)
- `kislap/train/model_torch.py` — PyTorch model (+Muon); `pretrain.py` — training loop
- `kislap/train/kernels/<name>/` — Kaggle kernel sources (one .py each);
  `selftest/` is the hardware verification gate for all PyTorch claims
- `scripts/kaggle_run.py` — push/poll/download any kernel (`--bundle`, `--kernel-source`)
- `scripts/check.sh` (`make check`), `scripts/smoke.py` — the green gate
- `docs/AUDIT.md` — audit findings + open risks; `ROADMAP.md`, `CHANGELOG.md`
- `Makefile` — `check`, `test`, `lint`, `selftest`, `tokenizers`
