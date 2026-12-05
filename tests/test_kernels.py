"""Static + pure checks for Kaggle kernel scripts (compile + layout + rules).

The kernels themselves run on Kaggle (torch/datasets/tokenizers), so the local
guarantee is: they at least compile, each kernel folder has exactly one code
file that the runner can find, and the pure decision logic (rank/ties) is
tested without torch. The behavioural proof lives in the selftest kernel and
in the probe's own scorer self-check.
"""
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNELS = ROOT / "kislap" / "train" / "kernels"


def _load_probe():
    path = KERNELS / "longctx_probe" / "run.py"
    spec = importlib.util.spec_from_file_location("longctx_probe_run", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestLongCtxProbeStatic(unittest.TestCase):
    """The probe must respect the project's provenance + long-context rules."""

    def setUp(self):
        self.src = (KERNELS / "longctx_probe" / "run.py").read_text(
            encoding="utf-8")

    def test_module_compiles(self):
        compile(self.src, "longctx_probe.py", "exec")

    def test_checkpoint_load_is_weights_only(self):
        self.assertIn("weights_only=True", self.src)

    def test_sha_pin_required(self):
        self.assertIn("KISLAP_CKPT_SHA256", self.src)
        self.assertIn("mismatch", self.src)

    def test_policy_is_applied_not_just_assigned(self):
        # Swapping model.cfg alone leaves Attention's frozen backend in
        # place; at >=16k that meant local layers with attn_mask=None.
        self.assertIn("model.reconfigure(probe_cfg)", self.src)
        self.assertNotIn("model.cfg = probe_cfg", self.src)
        self.assertIn('assert backends == ["chunked"]', self.src)
        self.assertIn("assert not gqa", self.src)

    def test_filler_is_contiguous_text(self):
        # A permutation of the stream is a bag of tokens, not text.
        self.assertNotIn("permutation(filler)", self.src)
        self.assertIn("hay_pool[start:start + n_hay]", self.src)
        self.assertIn("fromfile", self.src)
        self.assertIn("uint16", self.src)

    def test_retrieval_key_is_planted_and_query_is_appended(self):
        # The first version cut the context at n_filler+3, which left the
        # whole planted key inside the context and the target leaked. The
        # context must END with the query so the model has to look back.
        self.assertIn("retrieval_case", self.src)
        self.assertIn("planted + list(key[:half])", self.src)

    def test_retrieval_case_shape_and_no_target_leak_at_query(self):
        probe = _load_probe()
        hay = list(range(100, 200))
        key = [7, 8, 9, 10, 11, 12]
        ctx, target = probe.retrieval_case(hay, key, depth=0.5)
        self.assertEqual(target, [10, 11, 12])
        self.assertEqual(ctx[-3:], [7, 8, 9])
        self.assertEqual(len(ctx), len(hay) + 9)  # key + query
        self.assertEqual(ctx[50:56], key)
        # The only occurrence of the target is inside the planted key:
        # that is the retrieval task, not the query's continuation.
        self.assertEqual(ctx.index(target[0]), 53)

    def test_candidates_scored_under_own_prefix(self):
        # The first version scored every distractor under the TRUE prefix.
        self.assertIn("score_continuation", self.src)
        self.assertIn("ctx + list(cand)", self.src)
        self.assertIn("scorer_self_check", self.src)

    def test_train_seq_len_is_separate_from_arch_max(self):
        # 1024 trained vs 8192/32768 configured is the difference between
        # an in-distribution baseline and a silent extrapolation claim.
        self.assertIn("KISLAP_TRAIN_SEQ_LEN", self.src)
        self.assertIn('"train_seq_len"', self.src)
        self.assertIn("arch_max_seq_len", self.src)

    def test_grid_anchors_the_baseline_and_reaches_1m(self):
        self.assertIn("DEFAULT_LENGTHS = (1024,", self.src)
        self.assertIn("1000000", self.src)

    def test_memory_gate_prevents_known_oom_cells(self):
        # A 1M cell needs ~34 GB of fp16 activations; a T4 has 16 GB. The
        # grid keeps 1M so a bigger host can run it, but the probe must
        # skip it with a recorded reason instead of burning quota.
        self.assertIn("estimate_activation_bytes", self.src)
        self.assertIn("skipped_memory", self.src)
        self.assertIn("KISLAP_PROBE_FORCE_MEMORY", self.src)

    def test_activation_estimate_is_conservative(self):
        probe = _load_probe()

        class Cfg:
            dim = 1024
            n_kv_heads = 4
            head_dim = 64
            ffn_hidden = 3072

        per_token = probe.estimate_activation_bytes(Cfg, 1)
        self.assertGreaterEqual(per_token, 30_000)  # >= 30 KB/token fp16
        self.assertEqual(probe.estimate_activation_bytes(Cfg, 1000), 1000 * per_token)

    def test_perplexity_is_measured(self):
        self.assertIn("measure_ppl", self.src)
        self.assertIn("ppl_nll", self.src)

    def test_rank_ties_are_not_wins(self):
        probe = _load_probe()
        self.assertEqual(probe.rank_of_true(0.0, [-1.0, 0.0, 1.0]), 3)
        self.assertEqual(probe.rank_of_true(2.0, [1.0, 0.0]), 1)
        self.assertEqual(probe.rank_of_true(0.0, [0.0, 0.0]), 3)


class TestKernels(unittest.TestCase):
    def test_kernels_compile(self):
        files = sorted(KERNELS.glob("*/*.py"))
        self.assertTrue(files, "no kernel scripts found")
        for f in files:
            source = f.read_text(encoding="utf-8")
            compile(source, str(f), "exec")  # raises SyntaxError if broken

    def test_single_code_file_per_kernel(self):
        dirs = sorted(p for p in KERNELS.iterdir() if p.is_dir())
        self.assertTrue(dirs, "no kernel folders found")
        for d in dirs:
            py = sorted(d.glob("*.py"))
            self.assertEqual(len(py), 1, f"{d.name} must contain exactly one .py")

    def test_runner_targets_exist(self):
        # imports and pure helpers must be constructible without network
        spec = importlib.util.spec_from_file_location(
            "kaggle_run", ROOT / "scripts" / "kaggle_run.py"
        )
        module = importlib.util.module_from_spec(spec)
        # Only load the module (imports kislap.*) — do not run main().
        assert spec.loader is not None
        spec.loader.exec_module(module)
        self.assertTrue(hasattr(module, "main"))


if __name__ == "__main__":
    unittest.main()
