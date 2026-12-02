"""AST attribute audit: catches self.X reads that no code path assigns.

Why this exists: on this phone torch cannot run, so the Kaggle-only classes
in kislap/train/ are verified by compile + pyflakes alone — and neither one
catches `self.cfg` read in a class that never assigns it. That exact bug
slipped through to a T4 selftest (D4/D5, 2026-12-02) and burned GPU quota.
This audit walks every class with the AST and flags:

- `self.X` READ where X is never assigned in the class (any method), is not
  a method/property of the class, and is not a known inherited name
  (nn.Module and the stdlib classes used here).

Judgement-free by design: any hit is either a real bug or an attribute that
deserves an explicit assignment/comment. Assign it or justify it.
"""
import ast
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Names provided by base classes / the runtime, never assigned in-class.
INHERITED = {
    # nn.Module and friends (kislap/train/model_torch.py)
    "training", "forward", "parameters", "named_parameters", "state_dict",
    "load_state_dict", "to", "eval", "train", "apply", "cuda", "cpu",
    "zero_grad", "no_sync", "device_ids", "register_buffer",
    # torch.optim.Optimizer (Muon subclasses it)
    "param_groups", "state", "defaults", "add_param_group", "step", "load_state_dict",
    # BaseHTTPRequestHandler (console/serve handlers)
    "headers", "path", "wfile", "rfile", "send_response", "send_header",
    "end_headers", "server", "client_address", "request_version", "command",
    "log_message", "address_string", "rfile_read",
    # unittest / argparse namespaces
    "id", "shortDescription", "addCleanup", "setUp", "tearDown",
}


def _classes_of(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            yield node


def _is_dataclass(cls) -> bool:
    for dec in cls.decorator_list:
        name = dec.func.id if isinstance(dec, ast.Call) else getattr(dec, "id", None)
        if name == "dataclass":
            return True
    return False


def _self_targets(node):
    """Yield attribute names assigned to self (self.X = ...) recursively."""
    for child in ast.walk(node):
        if isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name):
            if child.value.id == "self" and isinstance(child.ctx, ast.Store):
                yield child.attr


def _self_reads(node):
    for child in ast.walk(node):
        if isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name):
            if child.value.id == "self" and isinstance(child.ctx, ast.Load):
                yield child.attr


def _uses_setattr_self(cls) -> bool:
    """Classes that build attributes via setattr(self, ...) are dynamic —
    a static audit cannot judge them; skip (documented limitation)."""
    for child in ast.walk(cls):
        if isinstance(child, ast.Call):
            func = child.func
            if isinstance(func, ast.Name) and func.id == "setattr" and child.args:
                arg0 = child.args[0]
                if isinstance(arg0, ast.Name) and arg0.id == "self":
                    return True
    return False


def class_report(source: str):
    tree = ast.parse(source)
    problems = []
    for cls in _classes_of(tree):
        if _uses_setattr_self(cls):
            continue
        assigned = set()
        methods = set()
        for item in cls.body:
            # class-level attributes (defaults, dataclass fields) are readable
            # through self — both plain Assign and annotated AnnAssign
            if isinstance(item, ast.Assign):
                for t in item.targets:
                    if isinstance(t, ast.Name):
                        assigned.add(t.id)
            elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                assigned.add(item.target.id)
            elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                methods.add(item.name)
                assigned.update(_self_targets(item))
        # assignments anywhere in the class body (callbacks defined in
        # methods that close over self, e.g. handlers inside create_server)
        assigned.update(_self_targets(cls))
        if _is_dataclass(cls):
            # dataclass fields live as class-level annotated assignments —
            # already collected above; keep the flag for clarity
            pass
        for read in _self_reads(cls):
            if read in assigned or read in methods or read in INHERITED:
                continue
            if read.startswith("__") and read.endswith("__"):
                continue
            problems.append((cls.name, read))
    return problems


class TestSelfAttributeAudit(unittest.TestCase):
    """Every self.X read in kislap/ must be assigned or defined in-class."""

    def test_no_unassigned_self_attributes(self):
        bad = []
        for dirpath, _dirs, files in os.walk(os.path.join(ROOT, "kislap")):
            for fn in sorted(files):
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(dirpath, fn)
                with open(path, encoding="utf-8") as fh:
                    source = fh.read()
                for cls_name, attr in class_report(source):
                    rel = os.path.relpath(path, ROOT)
                    bad.append(f"{rel}:{cls_name}.{attr}")
        self.assertEqual(
            bad, [],
            "self.X reads with no in-class assignment (real bug or an "
            "attribute that needs explicit assignment): " + "; ".join(bad)
        )

    def test_scripts_and_kernels_too(self):
        bad = []
        for sub in ("scripts", os.path.join("kislap", "train", "kernels")):
            base = os.path.join(ROOT, sub)
            for dirpath, _dirs, files in os.walk(base):
                for fn in sorted(files):
                    if not fn.endswith(".py"):
                        continue
                    path = os.path.join(dirpath, fn)
                    with open(path, encoding="utf-8") as fh:
                        source = fh.read()
                    for cls_name, attr in class_report(source):
                        rel = os.path.relpath(path, ROOT)
                        bad.append(f"{rel}:{cls_name}.{attr}")
        self.assertEqual(bad, [], "; ".join(bad))


if __name__ == "__main__":
    unittest.main()
