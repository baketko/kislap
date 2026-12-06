"""Kislap model configuration — the single source of truth for architecture.

Defaults describe **Buntuan 1 Nano** — the first model of the successor family
whose reference implementation is this repo (see ``docs/MASTER_LOOP.md`` for
the naming convention: Kislap is the family/code, Buntuan the model
generation).
`KislapConfig.micro()` returns a tiny config used by pure-python tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

#: The sha256 of the **shipped** tokenizer artifact
#: (``bpe32k.json``, ADR 0006 / ADR 0007). It is pinned in three places
#: that must never disagree: the tokenizer-parity kernel, the pilot-data
#: kernel, and the parity fixture the local test reads.
TOKENIZER_SHA256 = "5e8267ac007fd2d42e502a2e719bea2e9c0019d50dbcdfa3b919689e2da7bdf2"

#: The special tokens baked into the shipped tokenizer, **in id order**
#: (0–14). This dict is the single source of truth: the tokenizer bake-off
#: kernel imports it, so re-baking reproduces the published artifact instead
#: of drifting away from it (audit 14, "Tokenizer desync").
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
    # The memory marker is in the *shipped* tokenizer (ids 0-14, see
    # artifacts/kaggle-kislap-tokenizer-bakeoff/output/bpe32k.json and the
    # parity fixture's sha256). It was missing here, which meant this dict
    # and the artifact disagreed — the exact desync the audit forbids
    # ("every number points at an artifact", MASTER_LOOP §1 golden rules).
    "memory": "<|memory|>",
}

#: Dialect markers the **harness** understands but the **vocabulary** does
#: not carry yet:
#:
#:     <plan>  — the decomposition step. A long task is not one answer; it
#:               is a list of atomic steps, and a model that must *express*
#:               the list can be trained to make one.
#:     <patch> — a surgical edit, in the dialect ``apply_patch`` consumes,
#:               so a diff is a first-class object in the prompt rather
#:               than prose the harness has to re-parse.
#:
#: They are **not** in :data:`SPECIAL_TOKENS` on purpose, and that is a
#: decision, not an oversight (ADR 0010). Adding four ids to the
#: vocabulary changes the embedding table, which invalidates every
#: checkpoint trained against the current 15-token set — including the
#: 200M-token pilot that is the baseline everything else is measured
#: against. Until the vocabulary bump is taken deliberately (and the
#: tokenizer re-baked, re-parity-checked and re-published), these markers
#: are ordinary text to the tokenizer: the harness understands them, the
#: tokenizer does not.
DIALECT_MARKERS = {
    "plan": "<|plan|>",
    "/plan": "</|plan|>",
    "patch": "<|patch|>",
    "/patch": "</|patch|>",
}


@dataclass(frozen=True)
class KislapConfig:
    """Architecture blueprint. Defaults = Buntuan 1 Nano.

    Vocabulary: **32k**, chosen by the parameter-parity val bits/byte
    bake-off (ADR 0006, superseding the provisional 64k choice in ADR 0005).
    The FFN width is re-solved so the *total* stays at the ~275M budget:
    a bigger vocabulary buys a bigger embedding table, and that budget must
    come from somewhere. At 32k the freed embedding parameters buy a
    **wider FFN** — 241.2M non-embedding params vs 208.8M at 64k — which is
    where the per-parameter quality comes from.

    ``KislapConfig.nano_64k()`` keeps the superseded shape so the pilot
    checkpoint trained against it stays reproducible.
    """

    name: str = "buntuan-1-nano"
    vocab_size: int = 32_000
    dim: int = 1024
    n_layers: int = 20
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 64
    ffn_hidden: int = 3072
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    local_window: int = 2048
    max_seq_len: int = 65_536
    tie_embeddings: bool = True
    use_qk_norm: bool = True
    nope_every: int = 4  # every Nth layer skips RoPE (SmolLM3-style)
    layer_pattern: Tuple[str, ...] = ("local", "local", "local", "global")
    # ---- reserved, not implemented ---------------------------------------
    # Three architecture flags that the model card and the research note
    # discuss, and that **no forward pass reads**:
    #
    #   use_cross_layer_kv  — share K/V across layers
    #   use_ple             — per-layer embeddings (PLE)
    #   use_attention_sinks — keep a few attended sink positions
    #
    # They exist as fields so the ablation JSON and the config surface do not
    # have to change when the features land, and so a config that asks for
    # one fails *loudly* at the cache layer instead of silently training
    # something else: every KV cache constructor refuses all three
    # (kislap/train/kv_cache.py, kislap/infer/cache.py).
    # tests/test_kv_cache.py pins that the two decoders refuse the *same*
    # three names, and tests/test_infer_engine.py pins the refusal itself.
    #
    # "Off" is therefore not a tuning choice; it is the only value the
    # forward pass honours. docs/research/architecture-upgrade-2026-11.md §13
    # is why they are deferred rather than half-built: each one changes the
    # KV layout, so each one needs its own cache, its own numerical
    # equivalence test and its own ablation against the pilot — a package,
    # not a flag flip.
    use_cross_layer_kv: bool = False
    use_ple: bool = False
    use_attention_sinks: bool = False

    # ---- evidence-backed upgrades ----------------------------------------
    # Each of these is justified in docs/research/architecture-upgrade-2026-11.md
    # and pinned by a kaggle-selftest check. Defaults are the *safe* settings:
    # free wins on, distribution-changing knobs off until the ablation says so.
    zero_init_residual: bool = True   # zero-init wo/w2 (modded-nanogpt: large win)
    wd_exclude_embeddings: bool = True  # SmolLM3 ablation: stabilises training
    use_gqa_sdpa: bool = True         # native SDPA GQA (no K/V repeat materialisation)
    embed_scale: float = 0.0          # 0 = off; sqrt(dim) is the Gemma-3 setting
    logit_softcap: float = 0.0        # 0 = off; 30.0 is the modded-nanogpt setting
    # How LOCAL attention layers materialise their window (Phase D): "sdpa"
    # builds the (T, T) bool mask — exact, cached, fine to ~8k; "flex" uses
    # torch's FlexAttention block mask (no materialised mask, for 32k/64k
    # stages; Triton-based, must be proven on the target GPU by the selftest);
    # "chunked" runs windowed SDPA over query chunks with a cached banded
    # mask — pure PyTorch, no Triton. GLOBAL layers are is_causal SDPA in
    # every backend.
    attn_backend: str = "sdpa"
    # Inference-time context extension (docs/research/context-1m.md §4):
    # position interpolation — every RoPE position is multiplied by this
    # scale, so a model trained at 8k can be *probed* at 4x the positions
    # with scale 0.25 without any training. 1.0 = off (bit-identical to the
    # training forward; pinned by a test).
    rope_pos_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.rope_pos_scale <= 0:
            raise ValueError("rope_pos_scale must be positive")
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
        if self.attn_backend not in ("sdpa", "flex", "chunked"):
            raise ValueError(
                f"attn_backend must be sdpa|flex|chunked, got {self.attn_backend!r}"
            )

    # ---- derived helpers -------------------------------------------------

    def layer_types(self) -> list[str]:
        """Per-layer attention kind, repeating ``layer_pattern``."""
        pat = list(self.layer_pattern)
        return [pat[i % len(pat)] for i in range(self.n_layers)]

    def is_nope_layer(self, layer_idx: int) -> bool:
        """NoPE layers skip RoPE (every ``nope_every``-th layer, 1-indexed)."""
        return self.nope_every > 0 and (layer_idx + 1) % self.nope_every == 0

    def param_count(self) -> int:
        """Total parameters; a tied embedding table is counted once."""
        d = self.dim
        kv_dim = self.n_kv_heads * self.head_dim
        attn = d * d + d * kv_dim + d * kv_dim + d * d  # q, k, v, o
        mlp = 3 * d * self.ffn_hidden
        norms = 2 * d
        qk_norm = 2 * self.head_dim if self.use_qk_norm else 0
        per_layer = attn + mlp + norms + qk_norm
        emb = d * self.vocab_size
        head = 0 if self.tie_embeddings else d * self.vocab_size
        final_norm = d
        return per_layer * self.n_layers + emb + head + final_norm

    @property
    def non_embedding_param_count(self) -> int:
        emb = self.dim * self.vocab_size * (1 if self.tie_embeddings else 2)
        return self.param_count() - emb

    # ---- named presets ---------------------------------------------------

    @classmethod
    def nano_64k(cls) -> "KislapConfig":
        """The **superseded** 64k shape (ADR 0005), kept for reproducibility.

        The pilot checkpoint ``artifacts/kislap-pilot-train`` was trained with
        this vocabulary; the resolver refuses to load 32k tokens into it, so
        the shape has to stay expressible. It is not the shipping default.
        """
        from dataclasses import replace

        return replace(cls(), name="buntuan-1-nano-64k", vocab_size=64_000,
                       ffn_hidden=2544)

    @classmethod
    def pilot(cls) -> "KislapConfig":
        """~53M model for the M2 ablation ladder (52,932,352 params).

        Same vocabulary as the shipping model (32k) and the same ~53M
        parameter budget: the FFN width is re-solved for the embedding table,
        so a pilot bpb delta is attributable to the change under test and not
        to a size change. This is exactly the shape the winning bpe32k
        bake-off run trained (``artifacts/kislap-tokenizer-loss/report.json``).
        """
        return cls(
            name="buntuan-pilot-53m",
            vocab_size=32_000,
            dim=512,
            n_layers=10,
            n_heads=8,
            n_kv_heads=2,
            head_dim=64,
            ffn_hidden=1952,
            local_window=512,
            max_seq_len=8192,
        )

    @classmethod
    def pilot_64k(cls) -> "KislapConfig":
        """The pilot shape that trained the 64k checkpoint (52,850,432 params)."""
        from dataclasses import replace

        return replace(cls.pilot(), name="buntuan-pilot-53m-64k",
                       vocab_size=64_000, ffn_hidden=880)

    @classmethod
    def nano_deep_64k(cls) -> "KislapConfig":
        """Nano at 64k with **22 layers** instead of 20 (same ~275M budget).

        The alternative way to spend the budget a 64k vocabulary frees:
        depth instead of FFN width. nanochat's "depth is the dial" claim says
        this should win; the ablation ladder, not this doc, decides.
        """
        from dataclasses import replace

        return replace(
            cls.nano_64k(),
            name="buntuan-1-nano-deep-64k",
            n_layers=22,
            ffn_hidden=2240,
        )

    @classmethod
    def nano_v2(cls) -> "KislapConfig":
        """Nano with the two distribution-changing upgrades switched on.

        Identical parameter count to ``KislapConfig()``; only the embedding
        scale and the logit soft-cap differ. This is the candidate that the
        M2 ablation ladder must beat before it replaces the default.
        """
        import math
        from dataclasses import replace

        base = cls()
        return replace(base, embed_scale=math.sqrt(base.dim), logit_softcap=30.0)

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
