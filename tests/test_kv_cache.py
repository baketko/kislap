"""Static checks for the torch KV decoder (must import without torch).

The decoder itself runs on Kaggle (selftest ``J1_torch_kv_parity``); the
phone can only verify structure. These tests pin the invariants the parity
run depends on, in the same style as ``tests/test_model_torch.py``.
"""
import importlib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = (ROOT / "kislap" / "train" / "kv_cache.py").read_text(encoding="utf-8")
CACHE_SOURCE = (ROOT / "kislap" / "infer" / "cache.py").read_text(encoding="utf-8")


class TestKVCacheStatic(unittest.TestCase):
    def test_module_compiles(self):
        compile(SOURCE, "kv_cache.py", "exec")

    def test_imports_without_torch(self):
        module = importlib.import_module("kislap.train.kv_cache")
        self.assertTrue(hasattr(module, "TorchIncrementalKislap"))
        self.assertTrue(hasattr(module, "chat_model_from_checkpoint"))
        self.assertTrue(hasattr(module, "load_checkpoint"))

    def test_refuses_the_same_flags_as_the_stdlib_decoder(self):
        # The two decoders must refuse the same unsupported flags: a cache
        # that silently ignored one would emit logits from a different model.
        for flag in ("use_cross_layer_kv", "use_ple", "use_attention_sinks"):
            self.assertIn(f'"{flag}"', SOURCE)
            self.assertIn(flag, CACHE_SOURCE)

    def test_no_is_causal_on_the_cached_path(self):
        # With a KV cache the query chunk is the tail of the sequence, and
        # PyTorch's causal alignment for q_len != kv_len is version-dependent
        # (top-left vs bottom-right). The mask must come from absolute
        # positions instead. (The docstring explains this and may name the
        # flag; no SDPA call may pass it.)
        self.assertNotIn("is_causal=True", SOURCE)
        self.assertNotIn('"is_causal"', SOURCE)

    def test_gqa_heads_expanded_before_masked_sdpa(self):
        # The D4 sm75 finding: enable_gqa=True meeting a bool mask
        # mis-broadcasts. The decoder must expand before masking, like the
        # chunked backend does.
        self.assertIn("repeat_interleave", SOURCE)
        self.assertIn("attn_mask=mask", SOURCE)

    def test_checkpoint_load_is_weights_only(self):
        # A checkpoint is untrusted input wherever the user points this
        # (the bench runner's rule).
        self.assertIn("weights_only=True", SOURCE)

    def test_prefill_is_chunked(self):
        # No (prompt, kv)-sized mask is ever built: advance() must split the
        # input so the per-layer mask stays chunk_tokens x kv_len.
        self.assertIn("chunk_tokens", SOURCE)
        self.assertIn("for c in range(0, len(ids), self.chunk_tokens)", SOURCE)

    def test_tokenizer_vocab_must_match_checkpoint_vocab(self):
        # Decoding a checkpoint with a different vocabulary is decoding a
        # different model (the A32 failure class).
        self.assertIn("tok.vocab_size != cfg.vocab_size", SOURCE)

    def test_context_error_is_shared_by_name(self):
        module = importlib.import_module("kislap.train.kv_cache")
        self.assertTrue(hasattr(module, "ContextLengthError"))

    def test_pos_scale_reaches_the_cached_path(self):
        # Inference-time interpolation must apply to the KV decoder too:
        # a probe that sets cfg.rope_pos_scale would otherwise be silently
        # ignored by the cached path (positions unscaled = another model).
        self.assertIn("pos_scale=getattr(self.cfg, \"rope_pos_scale\", 1.0)",
                      SOURCE)


if __name__ == "__main__":
    unittest.main()
