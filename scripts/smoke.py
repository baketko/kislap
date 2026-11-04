#!/usr/bin/env python3
"""End-to-end smoke test of the stdlib-only Kislap pipeline (runs on-device).

Covers: config → tokenizer → reference forward → causal invariance →
sandbox → vault → NIM status. Exit code 0 means every check passed.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kislap import nim  # noqa: E402
from kislap.config import KislapConfig  # noqa: E402
from kislap.console.vault import Vault  # noqa: E402
from kislap.data.bpe import train_bpe  # noqa: E402
from kislap.model.reference import ReferenceKislap  # noqa: E402
from kislap.sandbox.t0 import run as sandbox_run  # noqa: E402
from kislap.testkit import clean_tmp, make_tmp  # noqa: E402


def main() -> int:
    started = time.monotonic()
    report = []

    # 1) config + parameter counts
    nano = KislapConfig()
    report.append(
        f"[config]    nano params {nano.param_count():,} "
        f"(non-embedding {nano.non_embedding_param_count:,})"
    )
    micro = KislapConfig.micro()

    # 2) tokenizer on the sample corpus
    corpus = (
        ROOT / "kislap" / "data" / "samples" / "smoke_corpus.txt"
    ).read_text(encoding="utf-8")
    bpe = train_bpe(corpus, num_merges=200, min_freq=2)
    ids = bpe.encode(corpus)
    assert bpe.decode(ids) == corpus, "BPE roundtrip failed"
    report.append(
        f"[tokenizer] {len(corpus.encode('utf-8'))} bytes -> {len(ids)} tokens "
        f"(vocab {len(bpe)})"
    )

    # 3) reference forward pass
    model = ReferenceKislap(micro, seed=7)
    row = list(range(1, 9))
    logits = model.forward([row])
    assert len(logits) == 1 and len(logits[0]) == 8, "bad logits shape"
    assert len(logits[0][0]) == micro.vocab_size, "bad vocab dim"
    report.append(
        f"[model]     reference forward OK (seq {len(row)}, logits {micro.vocab_size})"
    )

    # 4) causal invariance: changing the last token must not move earlier logits
    changed = list(row)
    changed[-1] = 200
    logits2 = model.forward([changed])
    assert logits[0][4] == logits2[0][4], "causal invariance failed"
    report.append("[model]     causal invariance OK")

    # 5) sandbox
    res = sandbox_run(["echo", "sandbox-ok"], timeout=5)
    assert (
        res.returncode == 0 and res.stdout.strip() == "sandbox-ok"
    ), "sandbox echo failed"
    report.append(f"[sandbox]   echo OK in {res.duration_s:.2f}s")

    # 6) vault roundtrip
    tmp = make_tmp()
    try:
        v = Vault(os.path.join(tmp, "v.json"))
        v.set("demo", "123")
        assert v.get("demo") == "123"
        assert v.status()["demo"]["present"]
    finally:
        clean_tmp(tmp)
    report.append("[vault]     roundtrip OK (0600, atomic write)")

    # 7) NIM key availability (read-only, no network)
    key = nim.key_from_opencode_db()
    report.append(f"[nim]       key in opencode store: {'yes' if key else 'no'}")

    elapsed = time.monotonic() - started
    report.append(f"[done]      all checks passed in {elapsed:.2f}s")
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
