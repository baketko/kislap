"""Kislap model in PyTorch — for Kaggle/Colab GPUs (fp16 on T4).

Mirrors ``kislap/model/reference.py`` exactly: RMSNorm, RoPE + NoPE layers,
GQA, QK-norm, sliding-window local / global attention, SwiGLU, tied
embeddings. Also includes a minimal **Muon** optimizer for 2D hidden weights
(the standard small-model speed lever; AdamW handles embeddings/norms).

On this phone torch is unavailable; the module imports anyway (guarded) so it
can be syntax-checked locally and exercised on Kaggle.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # on-device: no torch. Module still imports for checks.
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from kislap.config import KislapConfig


# ---------------------------------------------------------------------------
# Pure helpers (also used by tests, no torch needed)
# ---------------------------------------------------------------------------


def rope_tables_torch(seq_len: int, head_dim: int, theta: float, device):
    half = head_dim // 2
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    idx = torch.arange(half, device=device, dtype=torch.float32)
    angles = pos[:, None] / (theta ** (2.0 * idx / head_dim))[None, :]
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """x: (B, T, H, D); cos/sin: (T, D/2)."""
    T = x.size(1)
    cos = cos[:T].view(1, T, 1, -1)
    sin = sin[:T].view(1, T, 1, -1)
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


def zeropower_via_newtonschulz5(g, steps: int = 5, eps: float = 1e-7):
    """Newton–Schulz orthogonalization used by Muon."""
    assert g.ndim == 2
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
    return x


if torch is not None:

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
        def __init__(self, cfg: KislapConfig, kind: str, nope: bool):
            super().__init__()
            self.n_heads = cfg.n_heads
            self.n_kv = cfg.n_kv_heads
            self.head_dim = cfg.head_dim
            self.kind = kind
            self.nope = nope
            self.wq = nn.Linear(cfg.dim, cfg.n_heads * cfg.head_dim, bias=False)
            self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
            self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
            self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.dim, bias=False)
            self.use_qk_norm = cfg.use_qk_norm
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
            rep = self.n_heads // self.n_kv
            if rep > 1:
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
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

        def __init__(self, cfg: KislapConfig, rope_on_cpu_cache: bool = True):
            super().__init__()
            self.cfg = cfg
            self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
            self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
            self.norm = RMSNorm(cfg.dim, cfg.rms_norm_eps)
            self.tie_embeddings = cfg.tie_embeddings
            if not cfg.tie_embeddings:
                self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
            self._rope_cache: dict = {}
            self.apply(self._init_weights)

        @staticmethod
        def _init_weights(module):
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        def _rope(self, seq_len: int, device):
            key = (seq_len, device)
            if key not in self._rope_cache:
                self._rope_cache[key] = rope_tables_torch(
                    seq_len, self.cfg.head_dim, self.cfg.rope_theta, device
                )
            return self._rope_cache[key]

        def _masks(self, seq_len: int, device):
            needed = {}
            for kind in self.cfg.layer_types():
                if kind not in needed:
                    needed[kind] = build_attention_mask(
                        seq_len, kind, self.cfg.local_window, device
                    )
            return needed

        def forward(self, idx, targets: Optional[object] = None):
            cfg = self.cfg
            B, T = idx.shape
            if T > cfg.max_seq_len:
                raise ValueError(f"seq {T} exceeds max_seq_len {cfg.max_seq_len}")
            x = self.embed(idx)
            cos, sin = self._rope(T, idx.device)
            masks = self._masks(T, idx.device)
            for block in self.blocks:
                x = block(x, cos, sin, masks[block.attn.kind])
            x = self.norm(x)
            if self.tie_embeddings:
                logits = F.linear(x, self.embed.weight)
            else:
                logits = self.lm_head(x)
            loss = None
            if targets is not None:
                loss = F.cross_entropy(
                    logits.view(-1, cfg.vocab_size),
                    targets.view(-1),
                    ignore_index=-1,
                )
            return logits, loss

        # ---- helpers -----------------------------------------------------

        def num_params(self, non_embedding: bool = False) -> int:
            total = sum(p.numel() for p in self.parameters())
            if non_embedding:
                total -= self.embed.weight.numel()
            return total

        def configure_optimizers(self, lr_matrix: float, lr_other: float, weight_decay: float):
            """Muon for 2D hidden weights, AdamW for embeddings/norms/scalars."""
            matrix_params = []
            other_params = []
            for name, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim == 2 and "embed" not in name and "lm_head" not in name:
                    matrix_params.append(p)
                else:
                    other_params.append(p)
            muon = Muon(matrix_params, lr=lr_matrix, momentum=0.95)
            adamw = torch.optim.AdamW(
                other_params, lr=lr_other, betas=(0.9, 0.95), weight_decay=weight_decay
            )
            return muon, adamw

    class Muon(torch.optim.Optimizer):
        """Minimal Muon: momentum + Newton–Schulz orthogonalization for 2D weights."""

        def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, ns_steps: int = 5):
            super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps))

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
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    update = zeropower_via_newtonschulz5(buf, steps=ns_steps)
                    update *= max(1.0, p.size(0) / p.size(1)) ** 0.5
                    p.add_(update, alpha=-lr)
            return loss
