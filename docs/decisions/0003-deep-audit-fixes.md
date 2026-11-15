# 0003 — Deep audit fixes (M2 hardening)

Status: accepted · Date: 2026-11-15

Context: a full audit of every module/kernel/script (see `docs/AUDIT.md`) found the
T4 out-of-memory failure was not a hyper-parameter problem but a **loss-computation**
problem, plus several silent-correctness and security issues.

## Decisions

### Loss: chunked, checkpointed cross-entropy

`F.cross_entropy` over `(B·T, vocab)` costs `B·T·vocab·4` bytes in fp32 (~1.5 GB at
8×1024×48k) and requires the full fp16 logits tensor first (~0.8 GB). We instead:

- compute logits per token-chunk sized to a ~32 MB fp32 budget,
- recompute each chunk in backward with `checkpoint(use_reentrant=False)`,
- return `None` logits when `targets` are supplied (callers only need the loss).

Verified numerically identical to the naive path (rel. error 6e-8) on T4.

### Attention: `is_causal` for global layers

A boolean `attn_mask` forces SDPA onto the math/mem-efficient kernels. Global layers
are plain causal, so they pass `is_causal=True` and keep the flash backend; local
layers keep the explicit sliding-window bool mask. Semantics verified against the
stdlib oracle and against SDPA's own causal path (max err 2.2e-16).

### RoPE dtype

cos/sin are cached fp32 for accuracy but cast to the activation dtype at use. Without
this, `x1 * cos` promotes the whole attention path to fp32 under autocast.

### Console security

Loopback binding alone is not access control: any web page can POST to
`127.0.0.1` (CSRF) and DNS rebinding defeats origin checks. The server now rejects
requests whose `Host` is not the loopback server, cross-site `Origin`s, and bodies
that are not `application/json`. Three regression tests pin this.

### Lint is part of the gate

`scripts/check.sh` runs `compileall` and `pyflakes` (when installed) before the unit
tests. This caught a real `NameError` regression in a Kaggle kernel that syntax
checks alone would have missed.

## Consequences

- The pilot trainer can run 8×1024 with checkpointing on a 14.5 GB T4.
- Loss curves are comparable across runs and tokenizers (deterministic val windows,
  un-scaled train loss).
- Checkpoints/datasets > 24 MB still need the LFS preupload flow (open item).
