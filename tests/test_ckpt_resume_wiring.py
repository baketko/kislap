"""Static pins for the parts of the resume path the phone cannot execute.

``pretrain.py`` imports torch and ``pilot_train`` imports pretrain, so the
wiring between them is unreachable from this device. Deleting one env var or
one argv entry would undo the ability to train across Kaggle sessions, and it
would fail **silently** (a run that starts at step 0 every time still looks
healthy). These tests read the sources instead of importing them.
"""
import ast
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRETRAIN = os.path.join(ROOT, "kislap", "train", "pretrain.py")
KERNEL = os.path.join(ROOT, "kislap", "train", "kernels", "pilot_train",
                      "train_pilot.py")
MAKEFILE = os.path.join(ROOT, "Makefile")


def _source(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


class TestPretrainBudget(unittest.TestCase):
    def test_the_wall_clock_budget_argument_exists(self):
        tree = ast.parse(_source(PRETRAIN))
        flags = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if getattr(node.func, "attr", "") != "add_argument":
                continue
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    flags.add(arg.value)
        self.assertIn("--max-minutes", flags)
        self.assertIn("--steps", flags)

    def test_the_loop_stops_and_saves_when_the_budget_is_spent(self):
        source = _source(PRETRAIN)
        # The break must be guarded by the budget, must save first, and must
        # be all-reduced so no rank leaves the collective early.
        start = source.index('"event": "budget_reached"')
        window = source[start - 700:start + 200]
        self.assertIn("save(step)", window)
        self.assertIn("break", window)
        self.assertIn("all_reduce", window)
        self.assertIn("args.max_minutes", window)


class TestPilotKernelWiring(unittest.TestCase):
    def setUp(self):
        self.source = _source(KERNEL)

    def test_it_restores_and_publishes_a_checkpoint(self):
        self.assertIn("KISLAP_CKPT_REPO", self.source)
        self.assertIn("restore(hub, ckpt_repo, out_dir)", self.source)
        self.assertIn("upload(hub, ckpt_repo, out_dir", self.source)
        self.assertIn("NoCheckpoint", self.source)

    def test_the_session_budget_reaches_pretrain(self):
        self.assertIn("KISLAP_MAX_MINUTES", self.source)
        self.assertIn('"--max-minutes"', self.source)

    def test_the_out_dir_is_the_one_the_checkpoint_is_read_from(self):
        # A mismatch here restores into a directory the trainer never reads.
        self.assertIn('out_dir = os.environ.get("KISLAP_OUT_DIR"', self.source)
        self.assertIn('"--out-dir", out_dir', self.source)

    def test_a_token_can_come_from_a_kaggle_secret(self):
        self.assertIn("kaggle_secrets", self.source)
        self.assertIn("get_secret", self.source)


class TestMakefileBundlesTheHubModules(unittest.TestCase):
    def test_the_pilot_target_bundles_every_hub_module(self):
        source = _source(MAKEFILE)
        start = source.index("pilot:")
        window = source[start:start + 900]
        for module in ("hf_hub.py", "hf_corpus.py", "ckpt_hub.py"):
            self.assertIn(module, window)


if __name__ == "__main__":
    unittest.main()
