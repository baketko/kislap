"""A KV-cached incremental decoder for the stdlib reference model.

Why a second forward path
-------------------------
:meth:`ReferenceKislap.forward` is the correctness oracle: one expression of
the architecture, easy to audit, no state. It recomputes every position from
scratch, which is right for a 32-dimension test model and impossible for
generation, where each new token would cost a pass over the whole context.

This module adds the cache. The risk of a second path is drift, so the
contract is exact, not "close enough":

    ``IncrementalKislap.advance(ids)[p]`` equals
    ``ReferenceKislap.forward([ids])[0][p]`` — same values, same order.

That is achievable because the computation is unchanged: the same
``rms_norm``, ``apply_rope``, ``softmax`` and ``attention_allowed`` helpers,
the same accumulation order (positions ascending, heads in order). The only
difference is *where* K and V come from — a list that survives between calls
instead of a local variable.

Local attention layers never look further back than ``local_window``, so
their cache is trimmed after every chunk: a long conversation costs
O(window) there, not O(context). Global layers keep everything, which is the
architecture's trade-off, not this module's.

What it refuses
---------------
The config carries three ablation flags that the reference forward does not
implement (``use_cross_layer_kv``, ``use_ple``, ``use_attention_sinks``).
A cache that silently ignored them would emit logits from a different model
than the one that was trained, so the constructor raises instead.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

from kislap.config import KislapConfig
from kislap.model.reference import (
    ReferenceKislap,
    Vector,
    apply_rope,
    attention_allowed,
    rms_norm,
    rope_tables,
    silu,
    softmax,
)

# Flags the reference forward ignores today. Refusing them is the difference
# between "this model cannot be decoded" and "the logits look fine but are
# from a different architecture".
_UNSUPPORTED_FLAGS = (
    "use_cross_layer_kv",
    "use_ple",
    "use_attention_sinks",
)


class UnsupportedConfigError(ValueError):
    """The config uses a feature this decoder does not implement."""


class ContextLengthError(ValueError):
    """The sequence would exceed the decoder's window.

    A distinct type so a server can answer 400/413 ("the conversation is too
    long") without string-matching, and without confusing it with a bad token.
    """


class IncrementalKislap:
    """One sequence, one cache.

    Usage::

        decoder = IncrementalKislap(model)
        rows = decoder.prefill(prompt_ids)   # one row of logits per prompt token
        logits = rows[-1]
        ...
        logits = decoder.step(next_id)       # O(context) work, not O(context²)
        decoder.reset()                      # start a new conversation
    """

    def __init__(self, model: ReferenceKislap, *,
                 max_seq_len: Optional[int] = None) -> None:
        cfg = model.cfg
        unsupported = [name for name in _UNSUPPORTED_FLAGS if getattr(cfg, name)]
        if unsupported:
            raise UnsupportedConfigError(
                "the cached decoder does not implement "
                + ", ".join(unsupported)
                + "; the reference forward ignores these flags too, so the "
                "logits would not belong to the configured model"
            )
        self.model = model
        self.cfg: KislapConfig = cfg
        limit = cfg.max_seq_len if max_seq_len is None else int(max_seq_len)
        if limit <= 0:
            raise ValueError("max_seq_len must be positive")
        if limit > cfg.max_seq_len:
            raise ValueError(
                f"max_seq_len {limit} exceeds the model's {cfg.max_seq_len}"
            )
        self.max_seq_len = limit
        self._kinds = cfg.layer_types()
        self.reset()

    # -- state -----------------------------------------------------------

    def reset(self) -> None:
        """Drop the cache. The model's weights and rope table are kept."""
        layers = self.cfg.n_layers
        # keys[layer][position] = [kv_head][head_dim]
        self._keys: List[List[List[Vector]]] = [[] for _ in range(layers)]
        self._values: List[List[List[Vector]]] = [[] for _ in range(layers)]
        # The absolute position of cache entry 0, per layer. Local layers trim
        # their front, so entry i is not necessarily position i.
        self._offset: List[int] = [0] * layers
        self._length = 0
        if not hasattr(self, "_cos"):
            self._cos: List[Vector] = []
            self._sin: List[Vector] = []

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
        return [len(keys) for keys in self._keys]

    def truncate(self, position: int) -> int:
        """Drop every cache entry at or after ``position``; return the count.

        The primitive speculative decoding needs: after verifying N draft
        tokens in one pass and accepting only k of them, the cache must be
        rolled back to ``length - (N - k)`` — otherwise the rejected tokens
        stay in the context and the next pass attends to tokens the model
        never actually committed.

        **It cannot roll back past the retained window.** Local layers trim
        their front as ``advance`` goes, so a layer whose ``offset`` is 4 has
        already *discarded* positions 0-3: emptying it would give the next
        pass a *shorter context* than a straight advance to the same length
        would have, and the logits would silently disagree with the
        non-speculative path. Rather than allow that divergence,
        :class:`ContextLengthError` names the earliest position this cache can
        still return to. Callers must keep the lookahead inside it (for Nano,
        2048 — a speculative window of 4-8 is nowhere near it).
        """
        position = int(position)
        if position < 0:
            raise ValueError("truncate() needs a non-negative position")
        if position >= self._length:
            return 0
        earliest = min(self._offset) if self.cfg.n_layers else 0
        if position < earliest:
            raise ContextLengthError(
                f"cannot truncate to {position}: this cache retains positions "
                f"{earliest}..{self._length - 1} (local layers already trimmed "
                f"their front). Rolling back further would silently shorten the "
                f"context and diverge from the non-speculative path."
            )
        dropped = 0
        for layer_idx in range(self.cfg.n_layers):
            keys = self._keys[layer_idx]
            values = self._values[layer_idx]
            keep = position - self._offset[layer_idx]
            if keep <= 0:
                # Nothing survived: this layer's window starts at ``position``.
                dropped += len(keys)
                del keys[:]
                del values[:]
                self._offset[layer_idx] = position
                continue
            if keep < len(keys):
                dropped += len(keys) - keep
                del keys[keep:]
                del values[keep:]
        self._length = position
        return dropped

    def cache_bytes(self, dtype_bytes: int = 2) -> int:
        """Approximate size of the K/V cache at ``dtype_bytes`` per value.

        The default is fp16 — the format a phone would actually hold. This is
        the number C5 has to budget against, so it is measured, not guessed.
        """
        per_value = self.cfg.n_kv_heads * self.cfg.head_dim
        entries = sum(self.cache_entries())
        return entries * per_value * 2 * dtype_bytes

    # -- rope ------------------------------------------------------------

    def _rope_rows(self, start: int, count: int):
        """Rows ``start .. start+count-1`` of the RoPE table.

        The table grows in blocks; recomputing a whole block is cheaper than
        one table per token, and the formula is the oracle's own
        (``rope_tables``), so the rows are identical to those ``forward``
        would use for the same position.
        """
        end = start + count
        if end > len(self._cos):
            want = min(self.max_seq_len, max(end, len(self._cos) + 256))
            self._cos, self._sin = rope_tables(
                want, self.cfg.head_dim, self.cfg.rope_theta
            )
        return self._cos[start:end], self._sin[start:end]

    # -- the decode step -------------------------------------------------

    def prefill(self, token_ids: Sequence[int]) -> List[Vector]:
        """Run the prompt through the model, filling the cache."""
        return self.advance(token_ids)

    def step(self, token_id: int) -> Vector:
        """Run exactly one token; returns its logits row."""
        return self.advance([token_id])[0]

    def advance(self, token_ids: Sequence[int]) -> List[Vector]:
        """Run one or more tokens; returns one logits row per token.

        This is the only implementation of the cached path, so prefill and
        step cannot disagree with each other.
        """
        ids = list(token_ids)
        if not ids:
            raise ValueError("advance() needs at least one token")
        start = self._length
        n = len(ids)
        if start + n > self.max_seq_len:
            raise ContextLengthError(
                f"positions {start}..{start + n - 1} exceed "
                f"max_seq_len {self.max_seq_len}"
            )
        cfg = self.cfg
        if any(not 0 <= int(t) < cfg.vocab_size for t in ids):
            raise ValueError("token id out of range")
        ids = [int(t) for t in ids]

        d, heads, kv_heads, hd = cfg.dim, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        q_per_kv = heads // kv_heads
        inv_scale = 1.0 / math.sqrt(hd)
        window = cfg.local_window
        cos_rows, sin_rows = self._rope_rows(start, n)

        x = [list(self.model.embedding[t]) for t in ids]
        if cfg.embed_scale:
            x = [[v * cfg.embed_scale for v in vec] for vec in x]

        for layer_idx in range(cfg.n_layers):
            layer = self.model.layers[layer_idx]
            keys = self._keys[layer_idx]
            values = self._values[layer_idx]

            # --- attention block ---
            xn = [rms_norm(v, cfg.rms_norm_eps, layer["attn_norm"]) for v in x]
            q = [self.model._linear(v, layer["q"]) for v in xn]
            k = [self.model._linear(v, layer["k"]) for v in xn]
            vv = [self.model._linear(v, layer["v"]) for v in xn]
            qh = [[q[p][h * hd:(h + 1) * hd] for h in range(heads)] for p in range(n)]
            kh = [[k[p][h * hd:(h + 1) * hd] for h in range(kv_heads)] for p in range(n)]
            vh = [[vv[p][h * hd:(h + 1) * hd] for h in range(kv_heads)] for p in range(n)]
            use_rope = not cfg.is_nope_layer(layer_idx)
            for p in range(n):
                for h in range(heads):
                    if layer["q_norm"] is not None:
                        qh[p][h] = rms_norm(qh[p][h], cfg.rms_norm_eps, layer["q_norm"])
                    if use_rope:
                        qh[p][h] = apply_rope(qh[p][h], cos_rows[p], sin_rows[p])
                for h in range(kv_heads):
                    if layer["k_norm"] is not None:
                        kh[p][h] = rms_norm(kh[p][h], cfg.rms_norm_eps, layer["k_norm"])
                    if use_rope:
                        kh[p][h] = apply_rope(kh[p][h], cos_rows[p], sin_rows[p])

            for p in range(n):
                keys.append([list(head) for head in kh[p]])
                values.append([list(head) for head in vh[p]])

            offset = self._offset[layer_idx]
            kind = self._kinds[layer_idx]
            ctx = [[0.0] * d for _ in range(n)]
            for p in range(n):
                p_abs = start + p
                for h in range(heads):
                    kvh = h // q_per_kv
                    idx: List[int] = []
                    scores: List[float] = []
                    for t in range(len(keys)):
                        t_abs = offset + t
                        if not attention_allowed(p_abs, t_abs, kind, window):
                            continue
                        s = sum(
                            qh[p][h][j] * keys[t][kvh][j] for j in range(hd)
                        ) * inv_scale
                        idx.append(t)
                        scores.append(s)
                    probs = softmax(scores)
                    base = h * hd
                    for i, t in enumerate(idx):
                        pr = probs[i]
                        vt = values[t][kvh]
                        for j in range(hd):
                            ctx[p][base + j] += pr * vt[j]
            for p in range(n):
                y = self.model._linear(ctx[p], layer["o"])
                x[p] = [x[p][j] + y[j] for j in range(d)]

            # --- MLP block (SwiGLU) ---
            xn = [rms_norm(v, cfg.rms_norm_eps, layer["mlp_norm"]) for v in x]
            for p in range(n):
                gate = self.model._linear(xn[p], layer["w1"])
                up = self.model._linear(xn[p], layer["w3"])
                hid = [silu(gate[j]) * up[j] for j in range(cfg.ffn_hidden)]
                y = self.model._linear(hid, layer["w2"])
                x[p] = [x[p][j] + y[j] for j in range(d)]

            if kind != "global":
                # Trim *after* this chunk's attention: an early query in a
                # long prompt still needs the keys the window covers.
                excess = len(keys) - window
                if excess > 0:
                    del keys[:excess]
                    del values[:excess]
                    self._offset[layer_idx] += excess

        logits_rows: List[Vector] = []
        for p in range(n):
            xn = rms_norm(x[p], cfg.rms_norm_eps, self.model.final_norm)
            row = self.model._linear(xn, self.model.embedding)
            if cfg.logit_softcap:
                cap = cfg.logit_softcap
                row = [cap * math.tanh(v / cap) for v in row]
            logits_rows.append(row)

        self._length = start + n
        return logits_rows
