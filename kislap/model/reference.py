"""Pure-Python reference implementation of the Kislap architecture.

Why this exists
---------------
The PyTorch trainer cannot run on this phone (no torch for aarch64/Python here).
This reference implements the *same math* with stdlib only, so the pipeline is
end-to-end testable locally: configs, parameter counts, RoPE, RMSNorm, GQA
attention, causal/local masking, SwiGLU, tied head.

It is a correctness oracle, not a performance implementation: micro configs
only. The PyTorch model is validated against these invariants on Kaggle.
"""
from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence, Tuple

from kislap.config import KislapConfig

Vector = List[float]
Matrix = List[List[float]]  # [out][in]


def silu(x: float) -> float:
    if x >= 0.0:
        return x / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return x * ex / (1.0 + ex)


def rms_norm(v: Sequence[float], eps: float, weight: Optional[Sequence[float]] = None) -> Vector:
    ms = sum(x * x for x in v) / len(v)
    inv = 1.0 / math.sqrt(ms + eps)
    if weight is None:
        return [x * inv for x in v]
    return [x * inv * w for x, w in zip(v, weight)]


def softmax(scores: Sequence[float]) -> Vector:
    if not scores:
        return []
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def apply_rope(v: Sequence[float], cos_row: Sequence[float], sin_row: Sequence[float]) -> Vector:
    out = [0.0] * len(v)
    half = len(v) // 2
    for k in range(half):
        x1, x2 = v[2 * k], v[2 * k + 1]
        c, s = cos_row[k], sin_row[k]
        out[2 * k] = x1 * c - x2 * s
        out[2 * k + 1] = x1 * s + x2 * c
    return out


def rope_tables(seq_len: int, head_dim: int, theta: float) -> Tuple[List[Vector], List[Vector]]:
    half = head_dim // 2
    cos = [[0.0] * half for _ in range(seq_len)]
    sin = [[0.0] * half for _ in range(seq_len)]
    for p in range(seq_len):
        for k in range(half):
            angle = p / (theta ** (2.0 * k / head_dim))
            cos[p][k] = math.cos(angle)
            sin[p][k] = math.sin(angle)
    return cos, sin


def attention_allowed(q_pos: int, k_pos: int, kind: str, window: int) -> bool:
    """Causal + optional sliding-window mask.

    Local layers attend to ``[q_pos - window + 1, q_pos]``; global layers are
    plain causal.
    """
    if k_pos > q_pos:
        return False
    if kind == "global":
        return True
    return k_pos >= q_pos - window + 1


class ReferenceKislap:
    """Stdlib-only forward pass over the Kislap architecture."""

    def __init__(self, config: KislapConfig, seed: int = 0):
        self.cfg = config
        rng = random.Random(seed)
        d = config.dim
        kv_dim = config.n_kv_heads * config.head_dim
        ff = config.ffn_hidden
        scale = 0.02

        def mat(rows: int, cols: int) -> Matrix:
            return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]

        self.embedding: Matrix = mat(config.vocab_size, d)
        self.layers: List[dict] = []
        for _ in range(config.n_layers):
            self.layers.append(
                {
                    "attn_norm": [1.0] * d,
                    "q": mat(d, d),
                    "k": mat(kv_dim, d),
                    "v": mat(kv_dim, d),
                    "o": mat(d, d),
                    "q_norm": [1.0] * config.head_dim if config.use_qk_norm else None,
                    "k_norm": [1.0] * config.head_dim if config.use_qk_norm else None,
                    "mlp_norm": [1.0] * d,
                    "w1": mat(ff, d),  # gate
                    "w3": mat(ff, d),  # up
                    "w2": mat(d, ff),  # down
                }
            )
        self.final_norm: Vector = [1.0] * d
        self._rope_cache: dict = {}

    # ---- helpers ---------------------------------------------------------

    def _tables(self, seq_len: int):
        key = (seq_len, self.cfg.head_dim, self.cfg.rope_theta)
        if key not in self._rope_cache:
            if len(self._rope_cache) >= 8:
                # Bound the cache: varied sequence lengths would otherwise
                # grow it without limit on a memory-tight phone.
                self._rope_cache.clear()
            self._rope_cache[key] = rope_tables(seq_len, self.cfg.head_dim, self.cfg.rope_theta)
        return self._rope_cache[key]

    @staticmethod
    def _linear(x: Sequence[float], w: Matrix) -> Vector:
        return [sum(w_row[j] * x[j] for j in range(len(x))) for w_row in w]

    # ---- forward ---------------------------------------------------------

    def forward(self, token_ids: Sequence[Sequence[int]]) -> List[List[Vector]]:
        cfg = self.cfg
        if not token_ids or not token_ids[0]:
            raise ValueError("empty input")
        seq = len(token_ids[0])
        if any(len(row) != seq for row in token_ids):
            raise ValueError("all sequences must have equal length")
        if seq > cfg.max_seq_len:
            raise ValueError(f"seq {seq} exceeds max_seq_len {cfg.max_seq_len}")

        d, H, KV, hd = cfg.dim, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        cos, sin = self._tables(seq)
        kinds = cfg.layer_types()
        q_per_kv = H // KV
        inv_scale = 1.0 / math.sqrt(hd)

        out: List[List[Vector]] = []
        for row in token_ids:
            if any(not (0 <= t < cfg.vocab_size) for t in row):
                raise ValueError("token id out of range")
            x = [list(self.embedding[t]) for t in row]
            if cfg.embed_scale:
                x = [[v * cfg.embed_scale for v in vec] for vec in x]
            for li in range(cfg.n_layers):
                layer = self.layers[li]
                # --- attention block ---
                xn = [rms_norm(v, cfg.rms_norm_eps, layer["attn_norm"]) for v in x]
                q = [self._linear(v, layer["q"]) for v in xn]   # [seq][d]
                k = [self._linear(v, layer["k"]) for v in xn]   # [seq][kv_dim]
                vv = [self._linear(v, layer["v"]) for v in xn]
                # per-head views
                qh = [[q[p][h * hd:(h + 1) * hd] for h in range(H)] for p in range(seq)]
                kh = [[k[p][h * hd:(h + 1) * hd] for h in range(KV)] for p in range(seq)]
                vh = [[vv[p][h * hd:(h + 1) * hd] for h in range(KV)] for p in range(seq)]
                use_rope = not cfg.is_nope_layer(li)
                for p in range(seq):
                    for h in range(H):
                        if layer["q_norm"] is not None:
                            qh[p][h] = rms_norm(qh[p][h], cfg.rms_norm_eps, layer["q_norm"])
                        if use_rope:
                            qh[p][h] = apply_rope(qh[p][h], cos[p], sin[p])
                    for h in range(KV):
                        if layer["k_norm"] is not None:
                            kh[p][h] = rms_norm(kh[p][h], cfg.rms_norm_eps, layer["k_norm"])
                        if use_rope:
                            kh[p][h] = apply_rope(kh[p][h], cos[p], sin[p])

                ctx = [[0.0] * d for _ in range(seq)]
                for p in range(seq):
                    for h in range(H):
                        kvh = h // q_per_kv
                        idx: List[int] = []
                        scores: List[float] = []
                        for t in range(seq):
                            if not attention_allowed(p, t, kinds[li], cfg.local_window):
                                continue
                            s = sum(qh[p][h][j] * kh[t][kvh][j] for j in range(hd)) * inv_scale
                            idx.append(t)
                            scores.append(s)
                        probs = softmax(scores)
                        base = h * hd
                        for i, t in enumerate(idx):
                            pr = probs[i]
                            vt = vh[t][kvh]
                            for j in range(hd):
                                ctx[p][base + j] += pr * vt[j]
                for p in range(seq):
                    y = self._linear(ctx[p], layer["o"])
                    x[p] = [x[p][j] + y[j] for j in range(d)]
                # --- MLP block (SwiGLU) ---
                xn = [rms_norm(v, cfg.rms_norm_eps, layer["mlp_norm"]) for v in x]
                for p in range(seq):
                    gate = self._linear(xn[p], layer["w1"])
                    up = self._linear(xn[p], layer["w3"])
                    hid = [silu(gate[j]) * up[j] for j in range(cfg.ffn_hidden)]
                    y = self._linear(hid, layer["w2"])
                    x[p] = [x[p][j] + y[j] for j in range(d)]
            # final norm + tied LM head
            logits_rows: List[Vector] = []
            for p in range(seq):
                xn = rms_norm(x[p], cfg.rms_norm_eps, self.final_norm)
                row_logits = self._linear(xn, self.embedding)
                if cfg.logit_softcap:
                    cap = cfg.logit_softcap
                    row_logits = [cap * math.tanh(v / cap) for v in row_logits]
                logits_rows.append(row_logits)
            out.append(logits_rows)
        return out
