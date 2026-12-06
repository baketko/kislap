"""Guard rails so a credential can never reach a pushed kernel or a log line.

Why this module exists
----------------------
``scripts/kaggle_run.py --env KEY=VALUE`` embeds the value into the **source
code** of the kernel it pushes to Kaggle. Two facts make that unsafe:

1. The Kaggle API's ``kernels_push`` payload has no secret fields, and the
   official client has no operation that attaches a secret to a kernel
   version. There is no API-supported way to inject a credential into a
   kernel, so ``--env`` is the only programmatic route — and it is a
   publishing route.
2. ``kernels_pull`` retrieves a kernel's ``blob.source``. Pushed source is
   retrievable through the API, and it is stored on a third party's servers.

A credential passed through ``--env`` is therefore a credential published.
This module is the guard that refuses to do it, and it keeps values out of
terminal output and scrollback.

The supported alternative: attach the secret in the Kaggle web UI
(Settings > Secrets) and read it with ``os.environ`` inside the kernel. The
kernel code needs no change — it already reads ``os.environ``.
"""
from __future__ import annotations

import re
from typing import Iterable, List, Optional, Tuple

# Value shapes that are credentials regardless of the variable name.
VALUE_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("kaggle token", re.compile(r"\bKGAT_[A-Za-z0-9]{16,}\b")),
    ("huggingface token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("nvidia nim key", re.compile(r"\bnvapi-[A-Za-z0-9_\-]{20,}\b")),
    ("openai-style key", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b")),
    ("aws access key id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)

# A name segment ending in one of these is treated as a credential name.
SECRET_NAME_SUFFIXES = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "PWD", "CREDENTIAL")

# Our own pipeline variables. These are counts, URLs and config blobs — never
# credentials — and they must stay usable through --env. (Note how many of
# them end in TOKEN-ish words: the suffix deny-list alone would refuse them,
# which is exactly why this allow-list exists and is tested.)
ALLOWED_ENV_KEYS = frozenset(
    {
        "KISLAP_TARGET_TOKENS",
        "KISLAP_TRAIN_TOKENS",
        "KISLAP_VAL_TOKENS",
        "KISLAP_TOKENIZERS",
        "KISLAP_TOKENIZER_URL",
        "KISLAP_TOKENIZER_VARIANTS",
        "KISLAP_BYTES_PER_TOKEN",
        "KISLAP_CONFIG_JSON",
        "KISLAP_CORPUS_MB",
        "KISLAP_STEPS",
        "KISLAP_PRESET",
        "KISLAP_SEQ_LEN",
        "KISLAP_LR_MATRIX",
        "KISLAP_SEED",
        "KISLAP_ROPE_THETA",
        "KISLAP_ATTN_BACKEND",
        "KISLAP_NO_GQA_SDPA",
        "KISLAP_DATA_DIR",
        "KISLAP_ALLOW_ANY_DATA_DIR",
        "PYTORCH_CUDA_ALLOC_CONF",
    }
)


def secret_value_reason(value: str) -> Optional[str]:
    """Why ``value`` looks like a credential, or ``None``."""
    for label, pattern in VALUE_PATTERNS:
        if pattern.search(value or ""):
            return label
    return None


def secret_key_reason(key: str) -> Optional[str]:
    """Why ``key`` names a credential, or ``None``."""
    if key in ALLOWED_ENV_KEYS:
        return None
    for segment in re.split(r"[^A-Za-z0-9]+", key or ""):
        upper = segment.upper()
        for suffix in SECRET_NAME_SUFFIXES:
            if upper.endswith(suffix):
                return f"variable name ends with {suffix}"
    return None


def find_secret_env(items: Iterable[str]) -> List[Tuple[str, str]]:
    """Credential-looking ``KEY=VALUE`` items as ``(key, reason)`` pairs."""
    found: List[Tuple[str, str]] = []
    for item in items:
        key, _, value = item.partition("=")
        reason = secret_key_reason(key) or secret_value_reason(value)
        if reason:
            found.append((key, reason))
    return found


#: A name whose last segment says "this is a checksum".
#:
#: The scan below refuses *opaque literals* assigned to credential-shaped
#: names, because a pushed kernel's source is retrievable. A sha256 of a
#: **public** artifact is not a credential — it is already in the repo (the
#: tokenizer parity fixture records it) — but the scanner cannot know what
#: the value is, only what it looks like. So a value that is exactly a
#: 64-character hex digest, in a name that says "digest", is let through.
#:
#: The rule is deliberately narrow: the name must end in ``_SHA256`` /
#: ``_SHA512`` / ``_DIGEST`` / ``_CHECKSUM`` **and** the value must be the
#: full hex digest and nothing else. A credential hidden in such a name
#: would still be caught by the value-shape patterns above.
DIGEST_NAME_RE = re.compile(r"(?i)_(?:SHA256|SHA512|DIGEST|CHECKSUM)$")
HEX_DIGEST_RE = re.compile(r"[0-9a-f]{64}")

#: A credential-shaped *assignment*: the name carries a credential word and
#: the value is a string literal.
CREDENTIAL_ASSIGNMENT_RE = re.compile(
    r"(?im)^\s*([A-Za-z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PWD|CREDENTIAL)"
    r"[A-Za-z0-9_]*)\s*=\s*['\"]([^'\"\n]{8,})['\"]")


def secret_source_reason(source: str) -> Optional[str]:
    """Why ``source`` looks like it carries a credential, or ``None``.

    This is the *text* scan — for source code that is about to be published.
    A pushed kernel's source is retrievable through the API, so a credential
    inside a bundled module is a published credential, exactly like one
    passed through ``--env``.

    Only the **kind** of credential is returned; the value never is.
    """
    for label, pattern in VALUE_PATTERNS:
        if pattern.search(source or ""):
            return label
    # A credential-shaped assignment whose *value* is not a known shape
    # (a short token, a local password) is still worth refusing — but the
    # name alone is not enough to refuse: `TOKENIZER_BASE = "https://…"`
    # contains TOKEN and is a URL, not a secret. Judge the VALUE: refuse
    # opaque literals, allow URLs, filesystem paths and env lookups.
    for match in CREDENTIAL_ASSIGNMENT_RE.finditer(source or ""):
        name, value = match.group(1), match.group(2)
        if value.startswith(("http://", "https://", "/", "./", "~")):
            continue  # a URL or a path is not a credential
        if re.fullmatch(r"[A-Za-z0-9_/.\[\]{}() +-]*", value) and (
            "{" in value or "os." in value or "environ" in value
        ):
            continue  # an interpolation/env expression, not a literal
        if (DIGEST_NAME_RE.search(name)
                and HEX_DIGEST_RE.fullmatch(value)):
            continue  # a checksum of a public artifact, not a credential
        return "a credential-shaped assignment"
    return None


def mask_value(value: str) -> str:
    """A safe stand-in for a value: length only, never the content."""
    return f"***redacted(len={len(value or '')})"


def env_keys(items: Iterable[str]) -> List[str]:
    """Just the variable names — safe to print."""
    return [item.partition("=")[0] for item in items]
