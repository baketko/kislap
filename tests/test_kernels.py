"""Static + pure checks for Kaggle kernel scripts (compile + layout + rules).

The kernels themselves run on Kaggle (torch/datasets/tokenizers), so the local
guarantee is: they at least compile, each kernel folder has exactly one code
file that the runner can find, and the pure decision logic (rank/ties) is
tested without torch. The behavioural proof lives in the selftest kernel and
in the probe's own scorer self-check.
"""
import importlib.util
import json
import os
import struct
import sys
import unittest
from pathlib import Path
from unittest import mock

from kislap.testkit import clean_tmp, make_tmp

ROOT = Path(__file__).resolve().parent.parent
KERNELS = ROOT / "kislap" / "train" / "kernels"


def _load_probe():
    path = KERNELS / "longctx_probe" / "run.py"
    spec = importlib.util.spec_from_file_location("longctx_probe_run", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_sft():
    path = KERNELS / "sft" / "run.py"
    spec = importlib.util.spec_from_file_location("sft_run", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _AsciiTokenizer:
    """One id per character, so the written token stream stays checkable."""

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]


class _FakeShardArray:
    def __init__(self, values):
        self.values = list(values)

    @property
    def size(self):
        return len(self.values)

    def tofile(self, path):
        with open(path, "wb") as handle:
            for value in self.values:
                handle.write(struct.pack("<H", value))


class _FakeNumpy:
    """The device has no numpy; the shard writer only needs array()."""

    uint16 = "uint16"

    @staticmethod
    def array(values, dtype=None):
        return _FakeShardArray(values)


def _write_corpus(tmp, documents):
    path = os.path.join(tmp, "corpus.txt")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n\n".join(documents) + "\n\n")
    return path


class TestSftSeedKernel(unittest.TestCase):
    """The authored-seed path must build data and measure it, not just train."""

    def setUp(self):
        self.module = _load_sft()
        self.tmp = make_tmp()
        self.module.WORK = self.tmp

    def tearDown(self):
        clean_tmp(self.tmp)

    def test_module_compiles(self):
        compile((KERNELS / "sft" / "run.py").read_text(encoding="utf-8"),
                "sft.py", "exec")

    def test_the_corpus_is_written_with_a_real_digest(self):
        records, held = self.module.build_cot_corpus(30, 20261209, 6)
        path = os.path.join(self.tmp, "cot_seed.jsonl")
        self.assertTrue(os.path.exists(path))
        self.assertEqual(len(records), 30)
        self.assertEqual(len(held), 6)
        # One JSON object per line, each carrying the rendered text.
        lines = [json.loads(line) for line in open(path, encoding="utf-8")]
        self.assertEqual(len(lines), 30)
        self.assertTrue(all(line.get("text") for line in lines))
        self.assertEqual(len(self.module._sha256(path)), 64)

    def test_the_holdout_is_disjoint_from_the_corpus(self):
        records, held = self.module.build_cot_corpus(30, 20261209, 6)
        tasks = {r["task"] for r in records}
        self.assertFalse(tasks & {h["task"] for h in held})

    def test_short_documents_are_packed_into_a_trainable_shard(self):
        # R18: one shard per document cannot be trained when every document is
        # shorter than the window — the loader drops them all and the run dies
        # with "all shards too small". That is what v5 did, after the argv fix
        # let it reach the trainer at all.
        docs = [f"doc{i:02d}:" + "x" * 20 for i in range(60)]
        path = _write_corpus(self.tmp, docs)
        with mock.patch.dict(sys.modules, {"numpy": _FakeNumpy()}):
            sizes = self.module.tokenize_file(
                path, _AsciiTokenizer(), os.path.join(self.tmp, "shards"))
        self.assertEqual(len(sizes), 1)
        self.assertEqual(sizes[0], sum(len(doc) for doc in docs))
        self.assertFalse(self.module.windows_fit([len(d) for d in docs], 1024))
        self.assertTrue(self.module.windows_fit(sizes, 1024))

    def test_packing_keeps_the_token_stream_in_order(self):
        docs = [f"d{i}:" + "y" * (10 + i) for i in range(9)]
        path = _write_corpus(self.tmp, docs)
        out = os.path.join(self.tmp, "shards")
        with mock.patch.dict(sys.modules, {"numpy": _FakeNumpy()}):
            sizes = self.module.tokenize_file(
                path, _AsciiTokenizer(), out, shard_tokens=60)
        self.assertEqual(sum(sizes), sum(len(doc) for doc in docs))
        self.assertEqual(sizes[:-1], [60] * (len(sizes) - 1))
        got = []
        for name in sorted(os.listdir(out)):
            raw = open(os.path.join(out, name), "rb").read()
            got.extend(struct.unpack("<%dH" % (len(raw) // 2), raw))
        self.assertEqual(got, [ord(ch) for doc in docs for ch in doc])

    def test_a_document_too_short_to_encode_is_skipped(self):
        docs = ["short", "long enough document here"]
        path = _write_corpus(self.tmp, docs)
        with mock.patch.dict(sys.modules, {"numpy": _FakeNumpy()}):
            sizes = self.module.tokenize_file(
                path, _AsciiTokenizer(), os.path.join(self.tmp, "shards"))
        self.assertEqual(sizes, [len("long enough document here")])

    def test_a_corpus_that_cannot_fill_one_window_is_named(self):
        src = (KERNELS / "sft" / "run.py").read_text(encoding="utf-8")
        self.assertLess(src.index("if not windows_fit(sizes, seq_len)"),
                        src.index("code = pretrain.main(argv)"))
        self.assertIn('event="shards_too_small"', src)

    def test_the_command_line_pairs_every_flag_with_its_value(self):
        # The fourth attempt died in argparse, before training a step:
        # ["--config-json", "--seq-len", "1024", ...] because a filter dropped
        # the empty value but kept the flag. The artifact's own argv row is
        # the evidence, so the guard is on the builder, not on that run.
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KISLAP_CONFIG_JSON", None)
            argv = self.module.train_argv("/shards", "/run", 400)
        self.assertNotIn("--config-json", argv)
        self.assertEqual(len(argv) % 2, 0)
        flags = argv[0::2]
        values = argv[1::2]
        self.assertTrue(all(f.startswith("--") for f in flags))
        self.assertFalse([v for v in values if v.startswith("--")])

    def test_a_config_json_is_kept_when_one_is_given(self):
        with mock.patch.dict(os.environ, {"KISLAP_CONFIG_JSON": '{"top_k": 1}'}):
            argv = self.module.train_argv("/shards", "/run", 10)
        at = argv.index("--config-json")
        self.assertEqual(argv[at + 1], '{"top_k": 1}')
        self.assertEqual(len(argv) % 2, 0)

    def test_an_empty_ckpt_adds_no_init_flag(self):
        argv = self.module.train_argv("/shards", "/run", 10, "")
        self.assertNotIn("--init-from", argv)
        argv = self.module.train_argv("/shards", "/run", 10, "/w/init.pt")
        at = argv.index("--init-from")
        self.assertEqual(argv[at + 1], "/w/init.pt")
        self.assertEqual(len(argv) % 2, 0)

    def test_the_measurement_runs_after_training(self):
        src = (KERNELS / "sft" / "run.py").read_text(encoding="utf-8")
        self.assertLess(src.index("code = pretrain.main(argv)"),
                        src.index("eval_reason(held, latest"))
        self.assertIn("KISLAP_EPOCHS", src)

    def test_a_tiny_init_download_is_refused(self):
        # A 404 that serves an HTML page "succeeds" as a download; loading it
        # later fails with a torch error that names the wrong problem.
        source = os.path.join(self.tmp, "tiny.pt")
        with open(source, "wb") as fh:
            fh.write(b"<html>404</html>")
        with self.assertRaises(SystemExit):
            self.module.download_init("file://" + source,
                                      os.path.join(self.tmp, "init.pt"))

    def test_a_corrupt_checkpoint_is_refused_before_torch(self):
        # The v2 run's artifact held 531,840,488 bytes where the Hub publishes
        # 489,149,579, and the zip was unreadable: that must fail at download.
        blob = b"PK\x03\x04" + b"\x00" * (2 * 1024 * 1024)
        bad = os.path.join(self.tmp, "bad.pt")
        with open(bad, "wb") as fh:
            fh.write(blob)
        with self.assertRaises(SystemExit) as ctx:
            self.module.check_checkpoint(bad)
        self.assertIn("not a readable torch file", str(ctx.exception))

    def test_a_readable_archive_passes(self):
        import zipfile

        good = os.path.join(self.tmp, "good.pt")
        with zipfile.ZipFile(good, "w") as z:
            z.writestr("latest.pt/data.pkl", b"pickle")
        self.module.check_checkpoint(good)

    def test_the_published_init_digest_is_pinned(self):
        url = ("https://huggingface.co/Caasiyatnilab/kislap-pilot/resolve/main/"
               "pilot-base-200m/latest.pt")
        self.assertIn(url, self.module.PINNED_INIT)
        size, digest = self.module.PINNED_INIT[url]
        self.assertEqual(size, 489149579)
        self.assertEqual(len(digest), 64)
        # The Makefile's default must be the pinned URL, or the pin is inert.
        with open(ROOT / "Makefile", encoding="utf-8") as fh:
            makefile = fh.read()
        self.assertIn(url, makefile.replace("\n", ""))

    def test_an_empty_env_int_falls_back_to_the_default(self):
        os.environ["KISLAP_TEST_EMPTY"] = ""
        try:
            self.assertEqual(self.module._int_env("KISLAP_TEST_EMPTY", 7), 7)
        finally:
            del os.environ["KISLAP_TEST_EMPTY"]


class TestSftEvalStep(unittest.TestCase):
    """``eval_reason`` end to end with a stub model.

    The kernel's measurement is the only place a *model* meets the grader, so
    it is tested here with torch and kv_cache stubbed out: what matters is that
    the JSON artifact carries the rows and the summary, and that a cut-off
    answer lands in ``no_answer`` rather than being scored as a wrong answer.
    """

    def setUp(self):
        self.module = _load_sft()
        self.tmp = make_tmp()
        self.module.WORK = self.tmp
        self.ckpt = os.path.join(self.tmp, "latest.pt")
        with open(self.ckpt, "wb") as fh:
            fh.write(b"x" * 2048)
        self.saved = {k: sys.modules.get(k) for k in
                      ("torch", "kislap.train.kv_cache")}

    def tearDown(self):
        for key, value in self.saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
        clean_tmp(self.tmp)

    def _stub(self, reply):
        import types

        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        sys.modules["torch"] = torch

        def chat_model_from_checkpoint(ckpt, tokenizer, device, **kwargs):
            assert ckpt == self.ckpt and device == "cpu"
            return lambda messages: reply

        kv = types.ModuleType("kislap.train.kv_cache")
        kv.chat_model_from_checkpoint = chat_model_from_checkpoint
        sys.modules["kislap.train.kv_cache"] = kv

    def test_the_artifact_carries_the_rows_and_the_summary(self):
        from kislap.train import cot_seed

        cases = cot_seed.holdout(2, seed=7)
        self._stub("<|think|>working<|/think|> " + str(cases[0]["answer"]))
        summary = self.module.eval_reason(cases, self.ckpt, "tok.json", 256)
        self.assertIn("accuracy", summary)
        with open(os.path.join(self.tmp, "reason_eval.json"), encoding="utf-8") as fh:
            art = json.load(fh)
        self.assertEqual(len(art["rows"]), 2)
        self.assertEqual(art["checkpoint_bytes"], 2048)
        self.assertEqual(len(art["system_sha256"]), 64)
        self.assertEqual(art["summary"], summary)

    def test_a_cut_off_thinking_block_is_not_a_wrong_answer(self):
        from kislap.train import cot_seed

        cases = [c for c in cot_seed.holdout(3, seed=7)
                 if c["kind"] == "arith"][:1]
        self._stub("<|think|>step 1: 3 * 4 =")
        summary = self.module.eval_reason(cases, self.ckpt, "tok.json", 256)
        self.assertEqual(summary["statuses"].get("no_answer"), 1)
        self.assertEqual(summary["statuses"].get("wrong", 0), 0)

    def test_a_missing_checkpoint_is_a_skip_not_a_crash(self):
        self.assertIsNone(self.module.eval_reason([], os.path.join(self.tmp, "nope.pt"),
                                                  "tok.json", 256))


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
