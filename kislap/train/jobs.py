"""Kaggle job tooling: build kernel folders and drive the Kaggle CLI.

Auth model (Kaggle CLI v2, confirmed from source):
- A ``KGAT_`` access token goes to ``~/.kaggle/access_token`` (raw token, 0600)
  or the ``KAGGLE_API_TOKEN`` environment variable.
- ``kaggle.json`` is for legacy 32-hex keys only; KGAT tokens are rejected there.
- The CLI is invoked as ``python3 -m kaggle`` (pip --user scripts are not on
  PATH on this device).
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .secrets import secret_source_reason

TOKEN_RE = re.compile(r"^KGAT_[0-9a-fA-F]{32}$")
ACCESS_TOKEN_PATH = os.path.join(os.path.expanduser("~"), ".kaggle", "access_token")

Runner = Callable[..., Any]
DEFAULT_TIMEOUT = 120.0

# Bumped whenever the bundling format changes, so a checkpoint can be traced
# to the builder semantics that produced it.
BUNDLE_VERSION = "1"

MANIFEST_START = "# --- kislap bundle manifest ---\n"
MANIFEST_END = "# --- end manifest ---\n"


class KaggleJobError(Exception):
    pass


# ---- auth ----------------------------------------------------------------


def validate_token(token: str) -> str:
    if not TOKEN_RE.match(token or ""):
        raise KaggleJobError("kaggle token must match KGAT_ + 32 hex chars")
    return token


def install_access_token(token: str, path: str = ACCESS_TOKEN_PATH) -> str:
    """Write the raw KGAT token where the CLI v2 expects it (0600)."""
    token = token.strip()
    validate_token(token)
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    try:
        os.chmod(d, 0o700)
    except OSError as e:
        warnings.warn(f"{d!r}: chmod 0700 failed ({e}); permissions best-effort",
                      stacklevel=2)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(token + "\n")
    try:
        os.chmod(tmp, 0o600)
    except OSError as e:
        warnings.warn(f"{tmp}: chmod 0600 failed ({e}); permissions best-effort",
                      stacklevel=2)
    os.replace(tmp, path)
    return path


def resolve_owner(vault: Optional[Any] = None, env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Find the Kaggle username: env KISLAP_KAGGLE_USER first, then the vault."""
    env = env if env is not None else os.environ  # type: ignore[assignment]
    owner = env.get("KISLAP_KAGGLE_USER")
    if owner and owner.strip():
        return owner.strip()
    if vault is not None:
        value = vault.get("kaggle_username")
        if value and value.strip():
            return value.strip()
    return None


# ---- job folders ---------------------------------------------------------


def build_metadata(
    owner: str,
    slug: str,
    code_file: str,
    title: str,
    *,
    language: str = "python",
    kernel_type: str = "script",
    is_private: bool = True,
    enable_gpu: bool = False,
    enable_tpu: bool = False,
    enable_internet: bool = True,
    dataset_sources: Optional[Sequence[str]] = None,
    kernel_sources: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    if not owner or not slug:
        raise KaggleJobError("owner and slug are required")
    if not code_file:
        raise KaggleJobError("code_file is required")
    if not title or len(title) < 5:
        raise KaggleJobError("title must be at least five characters")
    if enable_gpu and enable_tpu:
        # Kaggle's accelerator switch is one radio button. Asking a kernel to
        # be both is not a valid request, and the backend would silently pick
        # one of them.
        raise KaggleJobError("a kernel runs on GPU or TPU, not both")
    return {
        "id": f"{owner}/{slug}",
        "title": title,
        "code_file": code_file,
        "language": language,
        "kernel_type": kernel_type,
        "is_private": bool(is_private),
        "enable_gpu": bool(enable_gpu),
        "enable_tpu": bool(enable_tpu),
        "enable_internet": bool(enable_internet),
        "dataset_sources": list(dataset_sources or []),
        "kernel_sources": list(kernel_sources or []),
        "competition_sources": [],
        "model_sources": [],
    }


def write_job_folder(folder: str, code: str, metadata: Dict[str, Any]) -> str:
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    with open(os.path.join(folder, metadata["code_file"]), "w", encoding="utf-8") as f:
        f.write(code)
    return folder


# ---- CLI driver ----------------------------------------------------------


def _default_runner(cmd: Sequence[str], **kwargs: Any):
    return subprocess.run(list(cmd), **kwargs)


def run_cli(
    args: Sequence[str],
    *,
    runner: Runner = _default_runner,
    timeout: float = DEFAULT_TIMEOUT,
    cwd: Optional[str] = None,
) -> str:
    """Run ``python3 -m kaggle <args>``; raise KaggleJobError on failure."""
    cmd = [sys.executable, "-m", "kaggle", *args]
    try:
        proc = runner(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as e:
        raise KaggleJobError("kaggle CLI not installed (pip install kaggle)") from e
    except subprocess.TimeoutExpired as e:
        raise KaggleJobError(f"kaggle CLI timed out after {timeout}s") from e
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise KaggleJobError(
            f"kaggle {' '.join(args)} failed ({proc.returncode}): {err[:500]}"
        )
    return (proc.stdout or "").strip()


# ---- kernel bundling -------------------------------------------------------

_PKG_MODULES = (
    "kislap",
    "kislap.train",
    "kislap.data",
    "kislap.console",
    "kislap.sandbox",
    "kislap.model",
)

_BUNDLE_HEADER = """# --- kislap auto-bundle ---
import os as _os; _os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys as _sys, types as _types


def _kislap_install(_mods):
    _names = [_name for _name, _src in _mods]

    def _attach(_name, _mod):
        # A real import binds each child on its parent (``kislap.train`` is
        # reachable after ``import kislap.train.hf_corpus``). Without it,
        # main code that touches the parent attribute raises AttributeError.
        _parent_name, _, _leaf = _name.rpartition(".")
        _parent = _sys.modules.get(_parent_name) if _parent_name else None
        if _parent is not None:
            setattr(_parent, _leaf, _mod)

    # Every dotted parent must exist as a package before any module runs,
    # or ``from .sibling import x`` cannot resolve (audit P13/P14). The
    # explicit list covers packages that supply no module of their own.
    _pkgs = list({pkgs!r})
    for _name in _names:
        _parts = _name.split(".")
        for _i in range(1, len(_parts)):
            _parent = ".".join(_parts[:_i])
            if _parent not in _pkgs and _parent not in _names:
                _pkgs.append(_parent)
    for _name in _pkgs:
        if _name not in _sys.modules:
            _m = _types.ModuleType(_name)
            _m.__path__ = []
            _m.__package__ = _name
            _sys.modules[_name] = _m
            _attach(_name, _m)
    for _name, _src in _mods:
        if _name in _sys.modules:
            continue
        _m = _types.ModuleType(_name)
        # A bundled module is not automatically a package. Without this,
        # ``from .sibling import x`` resolves against the module itself
        # (``kislap.train.hf_corpus.hf_hub``) and fails (audit P13).
        _is_pkg = any(_other.startswith(_name + ".") for _other in _names)
        _m.__package__ = _name if _is_pkg else _name.rpartition(".")[0]
        if _is_pkg:
            _m.__path__ = []
        _m.__file__ = "<bundle:%s>" % _name
        _sys.modules[_name] = _m
        _attach(_name, _m)
        exec(compile(_src, "<bundle:%s>" % _name, "exec"), _m.__dict__)


_kislap_MODULES = [
"""


def manifest_block(sha: str, module_count: int, version: str = BUNDLE_VERSION) -> str:
    """The provenance header prepended to every bundled kernel.

    It carries the digest of the payload that follows, the bundler version and
    the module count, and exports the digest to the child process so the
    trainer can write it into the checkpoint (audit P11: nothing tied a
    published checkpoint to the code that produced it).
    """
    return (
        "# --- kislap bundle manifest ---\n"
        f"# sha256={sha} version={version} modules={module_count}\n"
        "import os as _kislap_os\n"
        f"_kislap_os.environ.setdefault('KISLAP_BUNDLE_SHA', {sha!r})\n"
        f"_kislap_os.environ.setdefault('KISLAP_BUNDLE_VERSION', {version!r})\n"
        f"{MANIFEST_END}"
    )


def bundle_sha(code: str) -> str:
    """Read the digest recorded in a bundle's manifest."""
    for line in code.splitlines()[:6]:
        m = re.search(r"sha256=([0-9a-fA-F]{64})", line)
        if m:
            return m.group(1).lower()
    raise ValueError("no kislap bundle manifest in this source")


def verify_bundle(code: str) -> bool:
    """True if the bundled body still hashes to its manifest digest.

    The digest covers everything **after** ``MANIFEST_END``, so the manifest
    itself is not part of what it protects (a self-referential hash cannot
    verify). A modified module or main body breaks this.
    """
    try:
        recorded = bundle_sha(code)
    except ValueError:
        return False
    if MANIFEST_END not in code:
        return False
    body = code.split(MANIFEST_END, 1)[1]
    return hashlib.sha256(body.encode("utf-8")).hexdigest() == recorded


def module_name_from_path(rel_path: str) -> str:
    """'kislap/train/pretrain.py' -> 'kislap.train.pretrain'."""
    parts = Path(rel_path).with_suffix("").parts
    if parts and parts[0] == "kislap" and Path(rel_path).name == "__init__.py":
        return ".".join(parts[:-1])
    return ".".join(parts)


def _local_imports(source: str, module_name: str,
                   repo_root: Path) -> List[str]:
    """Dotted names of repository modules a source imports.

    Both spellings matter: the kernels use relative imports
    (``from .hf_hub import …``) and absolute ones
    (``from kislap.train.corpus_check import …``, sometimes inside a
    function body). A hand-maintained file list drifted from both and shipped
    a kernel that died on its first corpus fetch (audit P14), so the bundler
    reads the imports instead of trusting the caller's list.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        raise ValueError(f"cannot parse {module_name}: {e}") from e
    package = module_name.rpartition(".")[0]
    found: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = package
                for _ in range(node.level - 1):
                    base = base.rpartition(".")[0]
                if node.module:
                    found.append(f"{base}.{node.module}" if base else node.module)
                else:
                    found.extend(f"{base}.{a.name}" if base else a.name
                                 for a in node.names)
            elif node.module and (node.module == "kislap"
                                  or node.module.startswith("kislap.")):
                found.append(node.module)
                if not (repo_root / (node.module.replace(".", "/") + ".py")).is_file():
                    # ``from kislap.train import hf_hub`` names a submodule;
                    # ``from kislap.train.hf_hub import X`` does not.
                    found.extend(f"{node.module}.{a.name}" for a in node.names)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "kislap" or alias.name.startswith("kislap."):
                    found.append(alias.name)
    return found


def _expand_bundle(roots: Sequence[Any], repo_root: Path) -> List[Any]:
    """``(name, path)`` in dependency-first order.

    ``roots`` are the modules the caller asked for; every local module they
    import is added unless it is already present. A name with no ``.py`` file
    (a package, a stdlib module, a third-party one) is silently skipped: the
    bundle header creates package objects and the kernel imports the rest.
    """
    order: List[Any] = []
    seen = set()

    def visit(name: str, path: Optional[Path]) -> None:
        if name in seen:
            return
        seen.add(name)
        if path is None:
            candidate = repo_root / (name.replace(".", "/") + ".py")
            if not candidate.is_file():
                return
            path = candidate
        try:
            source = path.read_text(encoding="utf-8")
        except OSError as e:
            raise ValueError(f"cannot read {name}: {e}") from e
        for dep in _local_imports(source, name, repo_root):
            visit(dep, None)
        order.append((name, path))

    for name, path in roots:
        visit(name, path)
    return order


def bundle_sources(main_code: str, module_paths: Sequence[str], root: str = ".") -> str:
    """Build a single self-contained kernel file: our modules + main code.

    The modules are installed into ``sys.modules`` in the given order, so
    ``from kislap.train.pretrain import train`` works inside the main code.

    Two rules make this safe to push (audit finding P8):

    * **containment** — every path must resolve *inside* the repository.
      An absolute path or a ``../`` escape would publish an arbitrary local
      file's contents to a third party.
    * **no credentials** — the bundled source and the main code are
      scanned. A pushed kernel's source is retrievable through the API, so
      a credential inside it is a published credential.
    """
    repo_root = Path(root).resolve()
    roots: List[Any] = []
    for rel in module_paths:
        path = Path(rel)
        if path.is_absolute():
            raise ValueError(
                f"refusing to bundle {rel!r}: an absolute path is outside the "
                f"repository ({repo_root})")
        resolved = (repo_root / path).resolve()
        try:
            resolved.relative_to(repo_root)
        except ValueError:
            raise ValueError(
                f"refusing to bundle {rel!r}: the path is outside the "
                f"repository ({repo_root})") from None
        if not resolved.is_file():
            raise ValueError(f"refusing to bundle {rel!r}: not a file")
        roots.append((module_name_from_path(rel), resolved))

    modules = _expand_bundle(roots, repo_root)
    chunks = [_BUNDLE_HEADER.format(pkgs=_PKG_MODULES)]
    for name, resolved in modules:
        source = resolved.read_text(encoding="utf-8")
        reason = secret_source_reason(source)
        if reason:
            raise ValueError(
                f"refusing to bundle {name}: it contains a credential "
                f"({reason}); the value was not printed")
        chunks.append(repr((name, source)) + ",\n")
    reason = secret_source_reason(main_code)
    if reason:
        raise ValueError(
            f"refusing to push: the kernel source contains a credential "
            f"({reason}); the value was not printed")
    chunks.append("]\n_kislap_install(_kislap_MODULES)\ndel _kislap_MODULES\n\n# --- main ---\n")
    chunks.append(main_code)
    payload = "".join(chunks)
    # The digest is over the payload only: the manifest that carries it is
    # prepended afterwards, so the hash is never self-referential.
    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return manifest_block(sha, len(modules)) + payload


def push_kernel(folder: str, *, runner: Runner = _default_runner, timeout: float = 300.0) -> str:
    return run_cli(["kernels", "push", "-p", folder], runner=runner, timeout=timeout)


def kernel_status(ref: str, *, runner: Runner = _default_runner, timeout: float = 60.0) -> str:
    return run_cli(["kernels", "status", ref], runner=runner, timeout=timeout)


def kernel_output(ref: str, dest: str, *, runner: Runner = _default_runner, timeout: float = 300.0) -> str:
    return run_cli(["kernels", "output", ref, "-p", dest], runner=runner, timeout=timeout)
