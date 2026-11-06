"""Kislap model configuration — the single source of truth for architecture.

Defaults describe **Kislap 1 Nano** as locked in the project decisions.
`KislapConfig.micro()` returns a tiny config used by pure-python tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

LayerKind = "str"

SPECIAL_TOKENS = {
    "pad": "<|pad|>",
    "bos": "<|bos|>",
    "eos": "<|eos|>",
    "unk": "<|unk|>",
    "system": "<|system|>",
    "user": "<|user|>",
    "assistant": "<|assistant|>",
    "think": "<|think|>",
    "/think": "</|think|>",
    "tool_call": "<|tool_call|>",
    "tool_result": "<|tool_result|>",
    "fim_prefix": "<|fim_prefix|>",
    "fim_middle": "<|fim_middle|>",
    "fim_suffix": "<|fim_suffix|>",
}


@dataclass(frozen=True)
class KislapConfig:
    """Architecture blueprint. Defaults = Kislap 1 Nano (locked)."""

    name: str = "kislap-1-nano"
    vocab_size: int = 48_000
    dim: int = 1024
    n_layers: int = 20
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 64
    ffn_hidden: int = 2816
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    local_window: int = 2048
    max_seq_len: int = 65_536
    tie_embeddings: bool = True
    use_qk_norm: bool = True
    nope_every: int = 4  # every Nth layer skips RoPE (SmolLM3-style)
    layer_pattern: Tuple[str, ...] = ("local", "local", "local", "global")
    # Experiment flags — stay off until the pilot ablation ladder (M2) says otherwise:
    use_cross_layer_kv: bool = False
    use_ple: bool = False
    use_attention_sinks: bool = False

    def __post_init__(self) -> None:
        if self.dim != self.n_heads * self.head_dim:
            raise ValueError(
                f"dim ({self.dim}) must equal n_heads*head_dim "
                f"({self.n_heads * self.head_dim})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.n_layers <= 0:
            raise ValueError("n_layers must be positive")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if not self.layer_pattern:
            raise ValueError("layer_pattern must not be empty")

    # ---- derived helpers -------------------------------------------------

    def layer_types(self) -> list[str]:
        """Per-layer attention kind, repeating ``layer_pattern``."""
        pat = list(self.layer_pattern)
        return [pat[i % len(pat)] for i in range(self.n_layers)]

    def is_nope_layer(self, layer_idx: int) -> bool:
        """NoPE layers skip RoPE (every ``nope_every``-th layer, 1-indexed)."""
        return self.nope_every > 0 and (layer_idx + 1) % self.nope_every == 0

    def param_count(self) -> int:
        """Total parameters, counting tied embeddings once."""
        d = self.dim
        kv_dim = self.n_kv_heads * self.head_dim
        attn = d * d + d * kv_dim + d * kv_dim + d * d  # q, k, v, o
        mlp = 3 * d * self.ffn_hidden
        norms = 2 * d
        qk_norm = 2 * self.head_dim if self.use_qk_norm else 0
        per_layer = attn + mlp + norms + qk_norm
        emb = d * self.vocab_size  # counted once (tied or not)
        final_norm = d
        return per_layer * self.n_layers + emb + final_norm

    @property
    def non_embedding_param_count(self) -> int:
        return self.param_count() - self.dim * self.vocab_size

    # ---- named presets ---------------------------------------------------

    @classmethod
    def pilot(cls) -> "KislapConfig":
        """~53M model for the M2 ablation ladder (52,768,512 params)."""
        return cls(
            name="kislap-pilot-53m",
            vocab_size=48_000,
            dim=512,
            n_layers=10,
            n_heads=8,
            n_kv_heads=2,
            head_dim=64,
            ffn_hidden=1408,
            local_window=512,
            max_seq_len=8192,
        )

    @classmethod
    def micro(cls) -> "KislapConfig":
        """Tiny config for pure-python correctness tests."""
        return cls(
            name="micro",
            vocab_size=256,
            dim=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            ffn_hidden=88,
            max_seq_len=64,
            local_window=8,
        )
