"""Kislap model in PyTorch — for Kaggle/Colab GPUs (fp16 on T4).

Mirrors ``kislap/model/reference.py`` exactly: RMSNorm, RoPE + NoPE layers,
GQA, QK-norm, sliding-window local / global attention, SwiGLU, tied
embeddings. Also includes a minimal **Muon** optimizer for 2D hidden weights
(the standard small-model speed lever; AdamW handles embeddings/norms).

On this phone torch is unavailable; the module imports anyway (guarded) so it
can be syntax-checked locally and exercised on Kaggle.
"""
from __future__ import annotations

import sys
from typing import Optional

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as _grad_checkpoint
except ImportError:  # on-device: no torch. Module still imports for checks.
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _grad_checkpoint = None  # type: ignore[assignment]

from kislap.config import KislapConfig

# ---------------------------------------------------------------------------
# Phase D: large-context local attention (config.attn_backend)
# ---------------------------------------------------------------------------
# FlexAttention is optional even where torch exists (2.5+): guard it so the
# module still imports on older torches and the backend falls back loudly.
try:  # pragma: no cover - exercised on Kaggle only
    from torch.nn.attention.flex_attention import (
        create_block_mask as _create_block_mask,
        flex_attention as _flex_attention,
    )
    _FLEX_AVAILABLE = True
except ImportError:  # on-device or torch < 2.5
    _create_block_mask = None  # type: ignore[assignment]
    _flex_attention = None  # type: ignore[assignment]
    _FLEX_AVAILABLE = False

# Block masks are pure functions of (T, W, device); chunk masks of
# (W, q_len, kv_len, d, device). Both are process-global caches with the same
# clear-on-overflow policy as the model's RoPE cache.
_BLOCK_MASK_CACHE: dict = {}
_BANDED_MASK_CACHE: dict = {}


def _flex_local_attention(q, k, v, window: int):
    """FlexAttention sliding window for q (B, Hq, T, D), k/v (B, Hkv, T, D).

    No (T, T) materialisation anywhere: the block mask is a pure function of
    the index geometry, and is cached per (T, window, device).
    """
    T = q.size(2)
    device = q.device
    key = (T, window, str(device))
    block_mask = _BLOCK_MASK_CACHE.get(key)
    if block_mask is None:
        def _mask_mod(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & (q_idx - kv_idx < window)

        block_mask = _create_block_mask(_mask_mod, None, None, T, T, device=device)
        if len(_BLOCK_MASK_CACHE) >= 8:
            _BLOCK_MASK_CACHE.clear()
        _BLOCK_MASK_CACHE[key] = block_mask
    return _flex_attention(q, k, v, block_mask=block_mask, enable_gqa=True)


def _chunk_mask(window: int, q_len: int, kv_len: int, d: int, device):
    """Bool (q_len, kv_len): query row i (global c+i) attends slice column j
    (global kv_lo + j) iff kv_lo + j is in [c + i - window + 1, c + i], with
    d = c - kv_lo. Interior chunks (d = window - 1, q_len = window,
    kv_len = 2*window - 1) share one cached entry; the head and tail chunks
    add one each."""
    key = (window, q_len, kv_len, d, str(device))
    cached = _BANDED_MASK_CACHE.get(key)
    if cached is None:
        i = torch.arange(q_len, device=device).view(-1, 1)
        j = torch.arange(kv_len, device=device).view(1, -1)
        cached = (j <= i + d) & (j >= i + d - window + 1)
        if len(_BANDED_MASK_CACHE) >= 8:
            _BANDED_MASK_CACHE.clear()
        _BANDED_MASK_CACHE[key] = cached
    return cached


def _chunked_local_attention(q, k, v, window: int, use_gqa: bool):
    """Sliding-window causal attention in query chunks of ``window`` rows.

    Query chunk [c, c+W) attends its kv slice [max(0, c-W+1), c+W) through
    the cached banded mask — no (T, T) tensor is ever built, which is the
    whole point at the 32k/64k context stages. Pure PyTorch: no Triton, so
    it works wherever SDPA works.

    The chunks are joined with torch.cat, NOT written in-place into a
    pre-allocated tensor: in-place slice writes break activation
    checkpointing (the recomputed forward saves a different autograd set —
    the T4 selftest caught exactly that at 32k).

    GQA is resolved by repeat_interleave BEFORE chunking (the N17 fallback
    pattern D3 proves identical): the T4 selftest measured a 0.70 max-logit
    divergence when enable_gqa=True met a bool attn_mask inside the chunks —
    the geometry is right (pure-python mirror, 0.0 delta) but the sm75 SDPA
    kernel mis-broadcasts the 2D mask across the GQA head mapping.
    """
    # Head expansion is UNCONDITIONAL in the chunked path: the per-chunk
    # SDPA calls carry no enable_gqa (the T4 selftest showed that pairing
    # mis-broadcasts the 2D mask across the GQA head mapping on sm75), so
    # k/v must match q's head count exactly — whatever use_gqa_sdpa says.
    rep = q.size(1) // k.size(1) if k.size(1) else 1
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    T = q.size(2)
    device = q.device
    chunks = []
    for c in range(0, T, window):
        q_len = min(window, T - c)
        kv_lo = max(0, c - window + 1)
        kv_hi = min(T, c + q_len)
        q_c = q[:, :, c:c + q_len]
        k_s = k[:, :, kv_lo:kv_hi]
        v_s = v[:, :, kv_lo:kv_hi]
        d = c - kv_lo
        mask = _chunk_mask(window, q_len, kv_hi - kv_lo, d, device)
        chunks.append(F.scaled_dot_product_attention(
            q_c, k_s, v_s, attn_mask=mask
        ))
    return torch.cat(chunks, dim=2)


# ---------------------------------------------------------------------------
# Pure helpers (also used by tests, no torch needed)
# ---------------------------------------------------------------------------


def rope_tables_torch(seq_len: int, head_dim: int, theta: float, device,
                      pos_scale: float = 1.0):
    """RoPE cos/sin tables. ``pos_scale`` is inference-time position
    interpolation (docs/research/context-1m.md §4): positions are multiplied
    by the scale before the angle, so a checkpoint trained at length L can
    be probed at f×L with scale 1/f — no weights change. 1.0 is the training
    value and is bit-identical to the old call."""
    half = head_dim // 2
    pos = torch.arange(seq_len, device=device, dtype=torch.float32) * pos_scale
    idx = torch.arange(half, device=device, dtype=torch.float32)
    angles = pos[:, None] / (theta ** (2.0 * idx / head_dim))[None, :]
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """x: (B, T, H, D); cos/sin: (T, D/2).

    cos/sin are cached in fp32 for accuracy, but must be cast to ``x.dtype``:
    otherwise the product promotes the whole attention path to fp32 under
    autocast (2x memory, no tensor-core matmuls).
    """
    T = x.size(1)
    cos = cos[:T].view(1, T, 1, -1).to(x.dtype)
    sin = sin[:T].view(1, T, 1, -1).to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos
    return torch.stack((o1, o2), dim=-1).flatten(-2)


def build_attention_mask(seq_len: int, kind: str, window: int, device, dtype=None):
    """Boolean mask (T, T) where True = attend. Causal + optional local window."""
    i = torch.arange(seq_len, device=device).view(-1, 1)
    j = torch.arange(seq_len, device=device).view(1, -1)
    allowed = j <= i
    if kind == "local":
        allowed = allowed & (j >= i - window + 1)
    return allowed


def softcap_logits(logits, cap: float):
    """Logit soft-cap — **one** definition, used by both the loss and the API.

    The math is always done in fp32. Doing it in the autocast dtype (fp16)
    makes the logits a caller sees differ from the logits the loss was
    computed on: ``tanh`` saturates near +-1, so fp16 loses ~5e-4 absolute
    there, and the two paths then disagree about the same model.
    """
    if not cap:
        return logits
    return cap * torch.tanh(logits.float() / cap)


def zeropower_via_newtonschulz5(g, steps: int = 5, eps: float = 1e-7):
    """Newton–Schulz orthogonalization used by Muon.

    Runs in fp32 regardless of the gradient dtype: the iteration multiplies
    matrices repeatedly, and fp16 overflows/underflows here (the reference
    implementation deliberately uses a wide dtype too).
    """
    assert g.ndim == 2
    dtype = g.dtype
    g = g.float()
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.norm() + eps)
    transposed = g.size(0) > g.size(1)
    if transposed:
        x = x.T
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * a_mat @ a_mat
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(dtype)


if torch is not None:

    def _ce_chunk(hidden_chunk, weight, targets_chunk, ignore_index, softcap=0.0):
        logits = F.linear(hidden_chunk, weight)
        if softcap:
            # Gemma / modded-nanogpt soft-cap: bounds the logits, which keeps
            # fp16 cross-entropy away from overflow and speeds up convergence.
            # Same helper as the public logits path -> the two cannot drift.
            logits = softcap_logits(logits, softcap)
        return F.cross_entropy(
            logits.float(), targets_chunk, ignore_index=ignore_index, reduction="sum"
        )

    def chunked_lm_loss(
        hidden,
        weight,
        targets,
        ignore_index: int = -1,
        logit_budget: int = 32 * 1024 * 1024,
        softcap: float = 0.0,
    ):
        """Token-mean cross-entropy without materialising (B*T, vocab) logits.

        A naive ``F.cross_entropy`` on the flattened logits costs
        ``B*T*vocab*4`` bytes (~1.5 GB for 8x1024x48k) — that alone OOMs a T4.
        We slice the token axis into chunks sized to ``logit_budget`` bytes and
        recompute each chunk's logits in backward via checkpointing.
        """
        vocab = weight.size(0)
        chunk = max(64, logit_budget // max(1, vocab * 4))
        flat_h = hidden.reshape(-1, hidden.shape[-1])
        flat_t = targets.reshape(-1)
        total = None
        count = 0
        for start in range(0, flat_h.size(0), chunk):
            h = flat_h[start : start + chunk]
            t = flat_t[start : start + chunk]
            valid = int((t != ignore_index).sum())
            if valid == 0:
                continue
            if hidden.requires_grad and _grad_checkpoint is not None:
                part = _grad_checkpoint(
                    _ce_chunk, h, weight, t, ignore_index, softcap, use_reentrant=False
                )
            else:
                part = _ce_chunk(h, weight, t, ignore_index, softcap)
            total = part if total is None else total + part
            count += valid
        if total is None:
            return hidden.sum() * 0.0
        return total / count

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x):
            dtype = x.dtype
            var = x.float().pow(2).mean(-1, keepdim=True)
            x = x.float() * torch.rsqrt(var + self.eps)
            return (x * self.weight.float()).to(dtype)

    class Attention(nn.Module):
        # Process-wide: the backend either accepts native GQA or it does not.
        # Set once so the diagnostic is printed once, not once per layer/turn.
        _gqa_fallback_logged = False
        _flex_fallback_logged = False

        def __init__(self, cfg: KislapConfig, kind: str, nope: bool):
            super().__init__()
            self.n_heads = cfg.n_heads
            self.n_kv = cfg.n_kv_heads
            self.head_dim = cfg.head_dim
            self.kind = kind
            self.nope = nope
            self.use_gqa = bool(cfg.use_gqa_sdpa) and cfg.n_heads != cfg.n_kv_heads
            self._gqa_unavailable = False
            self.wq = nn.Linear(cfg.dim, cfg.n_heads * cfg.head_dim, bias=False)
            self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
            self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
            self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.dim, bias=False)
            self.use_qk_norm = cfg.use_qk_norm
            self.window = cfg.local_window  # the local backends read it here;
            # Attention does NOT keep the whole cfg (phase-D lesson: the T4
            # selftest caught 'Attention has no attribute cfg')
            self.attn_backend = cfg.attn_backend
            if self.use_qk_norm:
                self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
                self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)

        def forward(self, x, cos, sin, mask):
            B, T, _ = x.shape
            q = self.wq(x).view(B, T, self.n_heads, self.head_dim)
            k = self.wk(x).view(B, T, self.n_kv, self.head_dim)
            v = self.wv(x).view(B, T, self.n_kv, self.head_dim)
            if self.use_qk_norm:
                q = self.q_norm(q)
                k = self.k_norm(k)
            if not self.nope:
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)
            q = q.transpose(1, 2)  # (B, H, T, D)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            # Phase D: a local layer with a large-context backend never sees
            # the (T, T) mask (KislapTorch._masks still builds it for the
            # sdpa backend and for global layers' parity checks).
            if self.kind == "local" and self.attn_backend != "sdpa":
                if self.attn_backend == "flex" and _FLEX_AVAILABLE:
                    y = _flex_local_attention(q, k, v, self.window)
                    return self.wo(y.transpose(1, 2).contiguous().view(B, T, -1))
                if self.attn_backend == "flex":
                    # Requested but unavailable on this torch: fall back loudly
                    # once (same discipline as the GQA fallback, audit N17).
                    if not Attention._flex_fallback_logged:
                        Attention._flex_fallback_logged = True
                        print(
                            "[kislap] attn_backend=flex but FlexAttention is "
                            "unavailable (torch < 2.5?); falling back to the "
                            "chunked windowed path (same math, no Triton)",
                            file=sys.stderr,
                            flush=True,
                        )
                y = _chunked_local_attention(
                    q, k, v, self.window,
                    use_gqa=self.use_gqa and not self._gqa_unavailable,
                )  # use_gqa is advisory here: heads are expanded unconditionally
                return self.wo(y.transpose(1, 2).contiguous().view(B, T, -1))
            kwargs = {"is_causal": True} if self.kind == "global" else {"attn_mask": mask}
            rep = self.n_heads // self.n_kv
            # Native GQA avoids materialising K/V repeats (memory + bandwidth).
            # Falls back to repeat_interleave on backends that reject it.
            # TypeError is in the list because `enable_gqa` only exists from
            # torch 2.5: on an older wheel the kwarg itself is rejected, and
            # an uncaught TypeError would crash on the first forward instead
            # of taking the documented fallback (audit R2).
            if self.use_gqa and not self._gqa_unavailable:
                try:
                    y = F.scaled_dot_product_attention(q, k, v, enable_gqa=True, **kwargs)
                except (RuntimeError, NotImplementedError, TypeError) as exc:
                    # The fallback is numerically identical (selftest D3), but
                    # the switch is process-global and permanent, so it must be
                    # visible: a silent fallback reads as "GQA is on" when it
                    # is not, and the memory profile changes underneath you
                    # (audit N17).
                    self._gqa_unavailable = True
                    if not Attention._gqa_fallback_logged:
                        Attention._gqa_fallback_logged = True
                        print(
                            "[kislap] native GQA rejected by this backend "
                            f"({type(exc).__name__}: {exc}); falling back to "
                            "repeat_interleave (same math, more memory)",
                            file=sys.stderr,
                            flush=True,
                        )
                    y = None
                if y is None:
                    k = k.repeat_interleave(rep, dim=1)
                    v = v.repeat_interleave(rep, dim=1)
                    y = F.scaled_dot_product_attention(q, k, v, **kwargs)
            else:
                if rep > 1:
                    k = k.repeat_interleave(rep, dim=1)
                    v = v.repeat_interleave(rep, dim=1)
                y = F.scaled_dot_product_attention(q, k, v, **kwargs)
            y = y.transpose(1, 2).contiguous().view(B, T, -1)
            return self.wo(y)

    class SwiGLU(nn.Module):
        def __init__(self, cfg: KislapConfig):
            super().__init__()
            self.w1 = nn.Linear(cfg.dim, cfg.ffn_hidden, bias=False)  # gate
            self.w3 = nn.Linear(cfg.dim, cfg.ffn_hidden, bias=False)  # up
            self.w2 = nn.Linear(cfg.ffn_hidden, cfg.dim, bias=False)  # down

        def forward(self, x):
            return self.w2(F.silu(self.w1(x)) * self.w3(x))

    class Block(nn.Module):
        def __init__(self, cfg: KislapConfig, layer_idx: int):
            super().__init__()
            kinds = cfg.layer_types()
            self.attn_norm = RMSNorm(cfg.dim, cfg.rms_norm_eps)
            self.attn = Attention(cfg, kind=kinds[layer_idx], nope=cfg.is_nope_layer(layer_idx))
            self.mlp_norm = RMSNorm(cfg.dim, cfg.rms_norm_eps)
            self.mlp = SwiGLU(cfg)

        def forward(self, x, cos, sin, mask):
            x = x + self.attn(self.attn_norm(x), cos, sin, mask)
            x = x + self.mlp(self.mlp_norm(x))
            return x

    class KislapTorch(nn.Module):
        """The Kislap architecture in PyTorch (config-driven)."""

        def __init__(self, cfg: KislapConfig, grad_checkpointing: bool = False,
                     logit_budget: int = 32 * 1024 * 1024):
            super().__init__()
            self.cfg = cfg
            self.grad_checkpointing = grad_checkpointing
            # Bytes of fp32 logits allowed per chunk in the loss. Larger
            # chunks = fewer, bigger matmuls (faster); smaller = less peak
            # memory. 32 MB is the safe default for a 16 GB T4.
            self.logit_budget = int(logit_budget)
            self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
            self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
            self.norm = RMSNorm(cfg.dim, cfg.rms_norm_eps)
            self.tie_embeddings = cfg.tie_embeddings
            if not cfg.tie_embeddings:
                self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
            self._rope_cache: dict = {}
            self._mask_cache: dict = {}
            self.apply(self._init_weights)
            if cfg.zero_init_residual:
                # Start every block as an identity map. The residual stream is
                # exactly zero at init, so the first loss equals ln(vocab) and
                # the output projections receive a clean gradient signal.
                for block in self.blocks:
                    nn.init.zeros_(block.attn.wo.weight)
                    nn.init.zeros_(block.mlp.w2.weight)

        @staticmethod
        def _init_weights(module):
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        # Only these config fields may change after construction: they are
        # runtime policy, not weight geometry. Everything else is bound to
        # the parameter shapes or the layer pattern and would silently mean
        # "a different model".
        _RUNTIME_FIELDS = frozenset({
            "max_seq_len", "rope_theta", "rope_pos_scale",
            "attn_backend", "use_gqa_sdpa", "local_window",
            "logit_softcap", "embed_scale",
        })

        def reconfigure(self, cfg: KislapConfig) -> None:
            """Apply a runtime-policy config without rebuilding the weights.

            ``Attention`` freezes ``attn_backend``/``use_gqa``/``window`` at
            construction (Phase D kept the config out of the hot path). A
            caller that only swaps ``model.cfg`` therefore changes what
            ``_masks`` believes but not what the layers execute — at >=16k
            that meant local layers receiving ``attn_mask=None`` and running
            full non-causal attention. This method is the one seam that
            pushes the policy into every layer and invalidates the tables.

            Weight-bound fields (shape, vocab, layer pattern) are refused: a
            policy change must not silently become an architecture change.
            """
            from dataclasses import fields

            for field in fields(cfg):
                if field.name in self._RUNTIME_FIELDS:
                    continue
                if getattr(cfg, field.name) != getattr(self.cfg, field.name):
                    raise ValueError(
                        f"reconfigure cannot change {field.name!r}: it is "
                        "bound to the model's weights"
                    )
            self.cfg = cfg
            for block in self.blocks:
                block.attn.attn_backend = cfg.attn_backend
                block.attn.use_gqa = (
                    bool(cfg.use_gqa_sdpa)
                    and cfg.n_heads != cfg.n_kv_heads
                )
                block.attn.window = cfg.local_window
                # A new backend may accept native GQA even if the previous
                # one rejected it; the per-module fallback must be re-tried.
                block.attn._gqa_unavailable = False
            self._rope_cache.clear()
            self._mask_cache.clear()

        def _rope(self, seq_len: int, device):
            # theta and pos_scale are part of the key: a staged-theta run or
            # a position-interpolation probe that mutates the config must not
            # reuse tables from the previous geometry.
            key = (seq_len, device, self.cfg.rope_theta,
                   getattr(self.cfg, "rope_pos_scale", 1.0))
            if key not in self._rope_cache:
                if len(self._rope_cache) >= 16:
                    # Bound the cache: varied sequence lengths (staged context
                    # extension, eval windows) would otherwise grow it without
                    # limit. 16 covers any realistic working set.
                    self._rope_cache.clear()
                self._rope_cache[key] = rope_tables_torch(
                    seq_len, self.cfg.head_dim, self.cfg.rope_theta, device,
                    pos_scale=getattr(self.cfg, "rope_pos_scale", 1.0),
                )
            return self._rope_cache[key]

        def _masks(self, seq_len: int, device):
            # Bounded cache: `_masks` runs on every forward call, and a fresh
            # (T, T) bool per kind per step is pure allocation waste (8 MB per
            # step at T=2048; unbounded at the 32k/64k context stages). Same
            # pattern as the RoPE cache.
            #
            # Only the "sdpa" local backend consumes a materialised mask:
            # global layers are is_causal, and the flex/chunked local backends
            # build their own index geometry — so a non-sdpa backend returns
            # an empty dict and NO (T, T) tensor is ever allocated (that is
            # the entire point of Phase D at 32k/64k).
            if self.cfg.attn_backend != "sdpa":
                return {}
            key = (seq_len, device)
            cached = self._mask_cache.get(key)
            if cached is None:
                needed = {}
                for kind in self.cfg.layer_types():
                    if kind not in needed:
                        needed[kind] = build_attention_mask(
                            seq_len, kind, self.cfg.local_window, device
                        )
                if len(self._mask_cache) >= 8:
                    self._mask_cache.clear()
                self._mask_cache[key] = needed
                cached = needed
            return cached

        def forward(self, idx, targets: Optional[object] = None,
                    return_logits: bool = False, logits_at=None):
            cfg = self.cfg
            B, T = idx.shape
            if T > cfg.max_seq_len:
                raise ValueError(f"seq {T} exceeds max_seq_len {cfg.max_seq_len}")
            x = self.embed(idx)
            if cfg.embed_scale:
                # Gemma-3 style: keep the residual stream at a fixed magnitude
                # instead of letting it grow with the embedding table.
                x = x * cfg.embed_scale
            cos, sin = self._rope(T, idx.device)
            masks = self._masks(T, idx.device)
            for block in self.blocks:
                mask = masks.get(block.attn.kind)
                if self.grad_checkpointing and self.training and _grad_checkpoint is not None:
                    x = _grad_checkpoint(
                        block, x, cos, sin, mask, use_reentrant=False
                    )
                else:
                    x = block(x, cos, sin, mask)
            x = self.norm(x)
            out_weight = self.embed.weight if self.tie_embeddings else self.lm_head.weight
            want_logits = return_logits or targets is None
            if not want_logits:
                logits = None
            elif logits_at is None:
                logits = F.linear(x, out_weight)
            else:
                # Retrieval probes need a handful of positions, not a
                # (T, vocab) tensor: at 256k x 32k that tensor is 33 GB.
                # The hidden states are already computed; only the head is
                # restricted to the requested positions.
                positions = [int(p) for p in logits_at]
                logits = F.linear(x[:, positions, :], out_weight)
            if logits is not None and cfg.logit_softcap:
                logits = softcap_logits(logits, cfg.logit_softcap)
            loss = None
            if targets is not None:
                loss = chunked_lm_loss(
                    x, out_weight, targets, ignore_index=-1,
                    softcap=cfg.logit_softcap, logit_budget=self.logit_budget,
                )
            return logits, loss

        # ---- helpers -----------------------------------------------------

        def num_params(self, non_embedding: bool = False) -> int:
            total = sum(p.numel() for p in self.parameters())
            if non_embedding:
                # Same convention as KislapConfig.non_embedding_param_count:
                # the tied table is counted once, and an untied output head
                # counts as embedding-side, not transformer-side.
                total -= self.embed.weight.numel()
                if not self.tie_embeddings and hasattr(self, "lm_head"):
                    total -= self.lm_head.weight.numel()
            return total

        def _split_params(self):
            """(muon matrices, adamw-with-decay, adamw-no-decay) name/param pairs."""
            matrix, decay, no_decay = [], [], []
            for name, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                is_embed = "embed" in name or "lm_head" in name
                if p.ndim == 2 and not is_embed:
                    matrix.append((name, p))
                elif p.ndim < 2 or (self.cfg.wd_exclude_embeddings and is_embed):
                    no_decay.append((name, p))
                else:
                    decay.append((name, p))
            return matrix, decay, no_decay

        def optimizer_groups(self) -> dict:
            """Names per optimizer group — asserted by the selftest."""
            matrix, decay, no_decay = self._split_params()
            return {
                "muon": [n for n, _ in matrix],
                "adamw_decay": [n for n, _ in decay],
                "adamw_no_decay": [n for n, _ in no_decay],
            }

        def configure_optimizers(self, lr_matrix: float, lr_other: float, weight_decay: float):
            """Muon for 2D hidden weights, AdamW for embeddings/norms/scalars.

            Weight decay rides on **Muon** for the block matrices (decoupled,
            the reference's hook) and is zero for embeddings and norms: decaying
            the token table shrinks rare-token vectors toward zero and was
            measured to destabilise training (SmolLM3 ablation).
            """
            matrix, decay, no_decay = self._split_params()
            muon = Muon(
                [p for _, p in matrix], lr=lr_matrix, momentum=0.95,
                weight_decay=weight_decay,
            )
            groups = []
            if decay:
                groups.append({"params": [p for _, p in decay], "weight_decay": weight_decay})
            if no_decay:
                groups.append({"params": [p for _, p in no_decay], "weight_decay": 0.0})
            adamw = torch.optim.AdamW(groups, lr=lr_other, betas=(0.9, 0.95))
            return muon, adamw

    class Muon(torch.optim.Optimizer):
        """Muon: momentum + Newton–Schulz orthogonalization for 2D weights.

        Matches the reference implementation (KellerJordan/modded-nanogpt):
        EMA momentum ``buf.lerp_(g, 1 - mu)``, optional Nesterov,
        orthogonalized update scaled by ``max(1, rows/cols) ** 0.5``,
        optional decoupled weight decay.
        """

        def __init__(
            self,
            params,
            lr: float = 0.02,
            momentum: float = 0.95,
            ns_steps: int = 5,
            nesterov: bool = True,
            weight_decay: float = 0.0,
        ):
            super().__init__(
                params,
                dict(
                    lr=lr,
                    momentum=momentum,
                    ns_steps=ns_steps,
                    nesterov=nesterov,
                    weight_decay=weight_decay,
                ),
            )

        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                lr = group["lr"]
                momentum = group["momentum"]
                ns_steps = group["ns_steps"]
                nesterov = group["nesterov"]
                weight_decay = group["weight_decay"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.ndim != 2:
                        raise ValueError(f"Muon expects 2D params, got shape {tuple(g.shape)}")
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.lerp_(g, 1 - momentum)
                    update = torch.lerp(g, buf, momentum) if nesterov else buf
                    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
                    update = update * max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if weight_decay:
                        p.mul_(1 - lr * weight_decay)
                    p.add_(update.to(p.dtype), alpha=-lr)
            return loss
