"""Static checks for the PyTorch model module (must import without torch)."""
import importlib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestModelTorchStatic(unittest.TestCase):
    def test_module_compiles(self):
        source = (ROOT / "kislap" / "train" / "model_torch.py").read_text(encoding="utf-8")
        compile(source, "model_torch.py", "exec")

    def test_imports_without_torch(self):
        module = importlib.import_module("kislap.train.model_torch")
        for name in (
            "apply_rope",
            "build_attention_mask",
            "rope_tables_torch",
            "zeropower_via_newtonschulz5",
        ):
            self.assertTrue(hasattr(module, name), name)

    def test_torch_guard_is_honest(self):
        module = importlib.import_module("kislap.train.model_torch")
        if module.torch is None:
            # On-device: torch classes must not exist.
            self.assertFalse(hasattr(module, "KislapTorch"))
        else:
            self.assertTrue(hasattr(module, "KislapTorch"))


if __name__ == "__main__":
    unittest.main()
