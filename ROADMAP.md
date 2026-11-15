# Roadmap

Status legend: **done** · **active** · planned

| # | Milestone | Exit criteria | Status |
|---|---|---|---|
| M0 | Foundation | Repo, config blueprint, stdlib reference model, smoke BPE, T0 sandbox, NIM client, Console vault/server, tests | **done** |
| M1 | Kaggle loop + data audit | Push → run → fetch proven; corpus sizes audited; tokenizer bake-off published | **done** |
| M2 | Pilot pipeline | PyTorch model parity, pretrain loop, auto-bundler, pilot data/train kernels, first GPU run | **active** |
| M3 | Tokenizer decision + pilot data | Loss bake-off picks the tokenizer; ~1B-token uint16 shards on Kaggle | active |
| M4 | Pilot ablations | 53M pilot: architecture/mix/LR ablations; winners frozen into Nano | planned |
| M5 | Nano pretrain | 275M model, staged context 4k→8k→32k→64k, ~20B tokens on free T4 tiers | planned |
| M6 | Post-training | SFT on Filipino/English + reasoning traces (distilled from licensed teachers), tool-call format | planned |
| M7 | Kislap Core | Agent harness: tools, MCP, RAG, memory, sandbox tiers, subagents, self-correction | planned |
| M8 | Forge + Bench + Console | Builder workflows, eval suite (incl. Verified Mode), credentials console polish | planned |

## M2 exit criteria (current focus)

- [x] Torch model matches the blueprint exactly (52,768,512 params) — verified on T4
- [x] RoPE / mask parity with the stdlib oracle — verified (err 0.0)
- [x] Gradient checkpointing is numerically equivalent — verified (grad diff 0.0)
- [x] fp16 + GradScaler + Muon reduce loss on a T4
- [x] Self-test kernel: 19/19 on Tesla T4 (zero-init identity, GQA equivalence,
      optimizer groups, soft-cap loss)
- [x] Architecture upgrades adopted (ADR 0004) + ablation ladder generator
- [ ] Tokenizer loss bake-off result, vocabulary-fair (32k vs 48k re-run running)
- [ ] Pilot data kernel: ≥1B tokens of uint16 shards
- [ ] Pilot train kernel: stable 1k-step run, resumable checkpoint
- [ ] Ablation ladder: 7 pilot variants at ≥1 token/param, winners frozen into Nano

## Non-goals (for now)

- Training from scratch on-device.
- Depending on Ollama or any local runtime at inference time (recon only).
- Llama-family teacher outputs (license gate forbids them).
