"""A KV-cached incremental decoder for the **PyTorch** model.

Why
---
:mod:`kislap.infer.cache` is the KV-cache for the stdlib *reference* model —
correct, auditable, and unusable at 53M+ parameters in pure Python. This
module is the same contract for :class:`kislap.train.model_torch.KislapTorch`,
which is what actually gets trained. Without it the published checkpoints
cannot answer anything: the serve layer has transport but no decoder
(`docs/audit/08` F6).

The contract is the same one the stdlib decoder proves against its oracle::

    TorchIncrementalKislap(model).advance(ids)[p]
        == KislapTorch.forward([[ids]])[0][p]      # same values, same order

…proven on hardware by selftest ``J1_torch_kv_parity`` (prefill parity, step
parity across cache growth, and parity across local-window trims).

What it mirrors from :mod:`kislap.infer.cache`
----------------------------------------------
* one cache per layer; local layers trim their front to ``local_window``
  and remember the absolute position of entry 0 (``_offset``), so RoPE rows
  and window tests stay in **absolute** positions;
* prefill and step are the same code path (``advance``);
* the three flags the training forward ignores (``use_cross_layer_kv``,
  ``use_ple``, ``use_attention_sinks``) are **refused**: a cache that
  silently ignored them would emit logits from a different model.

What is deliberately different
------------------------------
* **No `is_causal` on the cached path.** With a KV cache the query chunk is
  the *tail* of the sequence, and PyTorch's causal alignment for
  ``q_len != kv_len`` has a version-dependent history (top-left vs
  bottom-right). The mask is therefore built explicitly from absolute
  positions, which is also exactly the ``attention_allowed`` geometry the
  stdlib oracle uses.
* **GQA heads are expanded unconditionally before SDPA-with-mask.** This is
  the D4/D5 sm75 finding restated: ``enable_gqa=True`` meeting a boolean
  mask mis-broadcasts on sm75, so the chunked backend already expands
  before masking. The decoder does the same.
* **Prefill runs in chunks** (``chunk_tokens``), so a long prompt never
  materialises a ``(prompt, kv)`` mask bigger than
  ``chunk_tokens × kv_len`` — the decoder keeps the Phase D promise that no
  ``(T, T)``-class tensor is required at the 32k/64k stages.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from kislap.config import KislapConfig

try:  # on-device: no torch. The module still imports for static checks.
    import torch
    import torch.nn.functional as F
    # model_torch defines its classes only when torch exists, so even the
    # NAME import fails without it — same guard, same reason.
    from kislap.train.model_torch import (  # noqa: F401  (type + re-export)
        KislapTorch,
        apply_rope,
        rope_tables_torch,
        softcap_logits,
    )
except ImportError:  # pragma: no cover - exercised on Kaggle only
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    KislapTorch = None  # type: ignore[assignment]
    apply_rope = None  # type: ignore[assignment]
    rope_tables_torch = None  # type: ignore[assignment]
    softcap_logits = None  # type: ignore[assignment]

# Flags the training forward ignores today — same list, same reasoning as
# kislap/infer/cache.py.
_UNSUPPORTED_FLAGS = (
    "use_cross_layer_kv",
    "use_ple",
    "use_attention_sinks",
)

_DEFAULT_CHUNK_TOKENS = 512


class UnsupportedConfigError(ValueError):
    """The config uses a feature the decoder does not implement."""


class ContextLengthError(ValueError):
    """The sequence would exceed the decoder's window."""


class TorchIncrementalKislap:
    """One sequence, one cache — the torch counterpart of
    :class:`kislap.infer.cache.IncrementalKislap`."""

    def __init__(self, model: "KislapTorch", *,
                 max_seq_len: Optional[int] = None,
                 chunk_tokens: int = _DEFAULT_CHUNK_TOKENS) -> None:
        if torch is None:
            raise RuntimeError("torch is required for the torch KV decoder")
        cfg = model.cfg
        unsupported = [name for name in _UNSUPPORTED_FLAGS if getattr(cfg, name)]
        if unsupported:
            raise UnsupportedConfigError(
                "the torch KV decoder does not implement "
                + ", ".join(unsupported)
                + "; the training forward ignores these flags too, so the "
                "logits would not belong to the configured model"
            )
        self.model = model.eval()
        self.cfg: KislapConfig = cfg
        limit = cfg.max_seq_len if max_seq_len is None else int(max_seq_len)
        if limit <= 0:
            raise ValueError("max_seq_len must be positive")
        if limit > cfg.max_seq_len:
            raise ValueError(
                f"max_seq_len {limit} exceeds the model's {cfg.max_seq_len}"
            )
        self.max_seq_len = limit
        self.chunk_tokens = max(1, int(chunk_tokens))
        self._kinds = cfg.layer_types()
        self.reset()

    # -- state -----------------------------------------------------------

    def reset(self) -> None:
        """Drop the cache. The model's weights and the RoPE table are kept."""
        self._keys: List[Optional["torch.Tensor"]] = [None] * self.cfg.n_layers
        self._values: List[Optional["torch.Tensor"]] = [None] * self.cfg.n_layers
        # Absolute position of cache entry 0, per layer. Local layers trim
        # their front, so entry 0 is not necessarily position 0.
        self._offset: List[int] = [0] * self.cfg.n_layers
        self._length = 0
        self._cos = None
        self._sin = None
        self._rope_key = None

    @property
    def length(self) -> int:
        """Tokens consumed so far (the position of the next token)."""
        return self._length

    @property
    def room(self) -> int:
        """How many more tokens fit before ``max_seq_len``."""
        return self.max_seq_len - self._length

    def cache_entries(self) -> List[int]:
        """Cached positions per layer (local layers are bounded)."""
        return [0 if k is None else int(k.size(2)) for k in self._keys]

    def cache_bytes(self, dtype_bytes: int = 4) -> int:
        """Approximate size of the K/V cache at ``dtype_bytes`` per value."""
        per_value = self.cfg.n_kv_heads * self.cfg.head_dim
        entries = sum(self.cache_entries())
        return entries * per_value * 2 * dtype_bytes

    # -- rope --------------------------------------------------------------

    def _rope_rows(self, start: int, count: int, device):
        end = start + count
        key = (self.cfg.rope_theta,
               getattr(self.cfg, "rope_pos_scale", 1.0))
        if self._cos is None or self._rope_key != key or end > len(self._cos):
            want = min(self.max_seq_len,
                       max(end, (0 if self._cos is None else len(self._cos)) + 256))
            self._cos, self._sin = rope_tables_torch(
                want, self.cfg.head_dim, self.cfg.rope_theta, device,
                # Inference-time interpolation must apply here too: a
                # probe that sets cfg.rope_pos_scale would otherwise be
                # silently ignored by the cached path (positions would be
                # the unscaled ones — a different model than scored).
                pos_scale=getattr(self.cfg, "rope_pos_scale", 1.0),
            )
            self._rope_key = key
        return self._cos[start:end], self._sin[start:end]

    # -- the decode step ---------------------------------------------------

    def prefill(self, token_ids: Sequence[int]) -> List[List[float]]:
        """Run the prompt through the model, filling the cache."""
        return self.advance(token_ids)

    def step(self, token_id: int) -> List[float]:
        """Run exactly one token; returns its logits row."""
        return self.advance([token_id])[0]

    def advance(self, token_ids: Sequence[int]) -> List[List[float]]:
        """One or more tokens in, one logits row per token out.

        Long inputs are processed in ``chunk_tokens``-sized chunks, so the
        per-layer attention mask never exceeds
        ``chunk_tokens × kv_len``.
        """
        ids = [int(t) for t in token_ids]
        if not ids:
            raise ValueError("advance() needs at least one token")
        if self._length + len(ids) > self.max_seq_len:
            raise ContextLengthError(
                f"positions {self._length}..{self._length + len(ids) - 1} "
                f"exceed max_seq_len {self.max_seq_len}"
            )
        if any(not 0 <= t < self.cfg.vocab_size for t in ids):
            raise ValueError("token id out of range")
        rows: List[List[float]] = []
        with torch.no_grad():
            for c in range(0, len(ids), self.chunk_tokens):
                chunk = ids[c:c + self.chunk_tokens]
                rows.extend(self._advance_chunk(chunk))
        return rows

    def _advance_chunk(self, ids: List[int]) -> List[List[float]]:
        cfg = self.cfg
        start = self._length
        n = len(ids)
        device = self.model.embed.weight.device
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        x = self.model.embed(idx)
        if cfg.embed_scale:
            x = x * cfg.embed_scale
        cos, sin = self._rope_rows(start, n, device)

        for li, block in enumerate(self.model.blocks):
            attn = block.attn
            # --- attention block ---
            xn = block.attn_norm(x)                       # (1, n, d)
            q = attn.wq(xn).view(1, n, attn.n_heads, attn.head_dim)
            k = attn.wk(xn).view(1, n, attn.n_kv, attn.head_dim)
            v = attn.wv(xn).view(1, n, attn.n_kv, attn.head_dim)
            if attn.use_qk_norm:
                q = attn.q_norm(q)
                k = attn.k_norm(k)
            if not attn.nope:
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)
            q = q.transpose(1, 2)                         # (1, H, n, hd)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            keys = k if self._keys[li] is None else torch.cat(
                [self._keys[li], k], dim=2)
            values = v if self._values[li] is None else torch.cat(
                [self._values[li], v], dim=2)
            self._keys[li] = keys
            self._values[li] = values
            kv_len = int(keys.size(2))

            rep = attn.n_heads // attn.n_kv
            q_abs = torch.arange(start, start + n, device=device).view(-1, 1)
            k_abs = torch.arange(self._offset[li], self._offset[li] + kv_len,
                                 device=device).view(1, -1)
            # Explicit mask from absolute positions — the exact
            # attention_allowed geometry, and no is_causal alignment
            # ambiguity when q_len != kv_len.
            mask = (k_abs <= q_abs)
            if attn.kind == "local":
                mask = mask & (k_abs > q_abs - attn.window)
            if rep > 1:
                # Unconditional head expansion before a masked SDPA (the D4
                # sm75 finding: enable_gqa=True + a bool mask mis-broadcasts).
                keys = keys.repeat_interleave(rep, dim=1)
                values = values.repeat_interleave(rep, dim=1)
            y = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
            y = y.transpose(1, 2).contiguous().view(1, n, -1)
            x = x + attn.wo(y)

            # --- MLP block (SwiGLU) ---
            x = x + block.mlp(block.mlp_norm(x))

            if attn.kind != "global":
                # Trim AFTER this chunk's attention: an early query in a
                # long prompt still needs the keys its window covers.
                excess = kv_len - attn.window
                if excess > 0:
                    self._keys[li] = self._keys[li][:, :, excess:]
                    self._values[li] = self._values[li][:, :, excess:]
                    self._offset[li] += excess

        xn = self.model.norm(x)
        out_weight = (self.model.embed.weight if self.model.tie_embeddings
                      else self.model.lm_head.weight)
        logits = F.linear(xn, out_weight)                 # (1, n, vocab)
        if cfg.logit_softcap:
            logits = softcap_logits(logits, cfg.logit_softcap)
        rows = logits[0].float().tolist()
        self._length += n
        return rows


# ---------------------------------------------------------------------------
# checkpoint → ChatModel (the missing loader, audit F6)
# ---------------------------------------------------------------------------


def load_checkpoint(ckpt_path: str, device: str = "cpu"):
    """Load a ``pretrain.py`` checkpoint into an eval-mode :class:`KislapTorch`.

    ``weights_only=True``: the checkpoint is read from wherever the user
    points this — untrusted input is a pickle-execution path otherwise
    (the same rule the bench runner already applies). The config comes
    from the checkpoint itself, so the model is the one that was trained.
    """
    if torch is None:
        raise RuntimeError("torch is required to load a checkpoint")
    from kislap.train.model_torch import KislapTorch

    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg_dict = state.get("config")
    if not isinstance(cfg_dict, dict):
        raise ValueError("checkpoint has no saved config — cannot rebuild the model")
    cfg = KislapConfig(**cfg_dict)
    # Reuse the trained chunk budget when the run recorded one (audit R8):
    # the loss mean is identical either way, but a checkpoint trained at a
    # small budget served at the 32 MB default can allocate more logits than
    # the GPU that trained it could spare.
    run = state.get("run") if isinstance(state.get("run"), dict) else {}
    budget = run.get("logit_budget")
    if isinstance(budget, int) and budget > 0:
        model = KislapTorch(cfg, logit_budget=budget)
    else:
        model = KislapTorch(cfg)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), cfg, state


def chat_model_from_checkpoint(ckpt_path: str, tokenizer_path: str,
                               device: str = "cpu", *,
                               max_seq_len: Optional[int] = None,
                               **chat_kwargs):
    """A ready :class:`kislap.infer.chat.ChatModel` from a trained checkpoint.

    This is the loader the serve layer was missing::

        python -m kislap.serve --backend \\
            "kislap.train.kv_cache:chat_model_from_checkpoint(...)"
        # or, in code:
        chat = chat_model_from_checkpoint("latest.pt", "bpe32k.json")

    The tokenizer is the **pinned** one the corpus was built with — passing
    a different vocabulary than the checkpoint's would decode a different
    model, so the vocabularies are checked and a mismatch is fatal.
    """
    from kislap.data.tokenizer import Tokenizer
    from kislap.infer.chat import ChatModel

    model, cfg, _state = load_checkpoint(ckpt_path, device)
    tok = Tokenizer.from_file(tokenizer_path)
    if tok.vocab_size != cfg.vocab_size:
        raise ValueError(
            f"tokenizer vocabulary {tok.vocab_size} != checkpoint vocabulary "
            f"{cfg.vocab_size} — the checkpoint would be decoded with the "
            "wrong model"
        )

    def factory():
        return TorchIncrementalKislap(model, max_seq_len=max_seq_len)

    return ChatModel(factory, tok, **chat_kwargs)
