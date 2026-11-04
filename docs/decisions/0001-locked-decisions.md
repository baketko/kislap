# 0001 — Locked project decisions (M0)

Status: accepted · Date: 2026-11 · Owner: project session

## Identity

- Model family: **Kislap** (Filipino: *spark / gleam*). First model **Kislap 1 Nano**.
  Later: Kislap 1 Mini (~600M). Modes: Fast, **Think (default)**, Boost (online, optional).
- Output languages: **Filipino + English**. Taglish *inputs* are understood; outputs stay clean.

## Architecture (Kislap 1 Nano)

- ~275M params: dim 1024 × 20 layers, 16 q-heads / 4 kv-heads, head_dim 64, SwiGLU 2816.
- RMSNorm, QK-norm, RoPE (θ=1e6) + NoPE every 4th layer, 3 local (w=2048) : 1 global attention.
- Tied embeddings, 48k vocab (BPE vs SuperBPE bake-off in M1), 64k max context
  (staged training 4k → 8k → 32k → 64k).
- Optimizer: Muon + AdamW hybrid (pilot-validated). fp16 on T4.

## Training

- Compute: free T4 tiers (Kaggle primary, Colab secondary); ~20B tokens for Nano.
- Pilot first: 50M model + ablation ladder (attention/masking variants, cross-layer KV sharing,
  PLE, ReLU²/SwiGLU, bigram hash, optimizer variants). Winners ship in Nano.
- Teachers: NVIDIA NIM (key in opencode's credential store) for data-level distillation;
  permissive-license open models for logit KD. License gate before any generation.
- Post-training: SFT (Think-default; coding/agentic ≈ 40% of SFT) → DPO (Nemotron reward) → RLVR.

## Product

- Harness **Kislap Core** (tools, sandbox tiers, memory, RAG, MCP, subagents), builder **Forge**,
  console **Console**, bench **Bench**.
- **Verified Mode**: deliverables are verified or flagged. "100%" only where verification is
  closed-loop (tests, answer checks, retrieval grounding) — never claimed for open-ended tasks.
- Compatibility: OpenAI/Anthropic-style API server so Kislap runs inside OpenCode, Cline, Kilo,
  Claude Code, DeepSeek Harness, Codex; compaction-resilient training is a first-class eval.
- Security: secrets live only in `~/.kislap/vault.json` (0600) or opencode's store — never in git.

## Rejected / deferred

- No Ollama *dependency* (recon only — architectures/features studied, nothing plugged in).
- No MoE for v1 (v1.5 experiment). No multimodal in v1 (Phase 2 adapters).
