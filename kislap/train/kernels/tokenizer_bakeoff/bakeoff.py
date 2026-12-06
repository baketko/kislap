# Kislap tokenizer bake-off v1 (Kaggle CPU kernel, internet on).
#
# Trains byte-level BPE variants on a mixed Filipino + English + code sample
# streamed from HuggingFace, and reports compression metrics per language.
#
# Variants (v1):
#   - bpe32k / bpe48k / bpe64k : standard byte-level BPE (with pretokenization)
#   - bpe48k_nopretok          : no pretokenizer -> merges may cross whitespace
#                                ("superword"-style probe; true SuperBPE two-stage
#                                 training is a follow-up if this looks promising)
#
# Decision rule (per docs/research/intel-2026-11.md §3): pick by measured
# bytes/token on the actual mix + token premium vs English, then confirm with a
# 50M-param loss run per tokenizer (M2).
import json
import os
import random
import sys
import time

# Fixed seed for the holdout shuffle: the same corpus must always produce the
# same split, or two candidates stop being comparable.
SEED = 1337

def _ensure_deps() -> None:
    """Install only the missing deps (Kaggle has dataset/tokenizers preinstalled)."""
    missing = [
        mod for mod in ("datasets", "tokenizers") if not _has_module(mod)
    ]
    if missing:
        print(f"installing: {' '.join(missing)}", flush=True)
        os.system(f"{sys.executable} -m pip install --quiet " + " ".join(missing))


def _has_module(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


_ensure_deps()

import datasets  # noqa: E402

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402

# The special tokens the tokenizer bakes in. This list is NOT written here
# twice: it is imported from the one source of truth, ``kislap.config``.
#
# The previous version of this file carried its own copy of the list, and the
# two drifted — ``config.SPECIAL_TOKENS`` grew ``<|plan|>``/``<|patch|>``
# while the baked artifact kept 15 tokens ending at ``<|memory|>``. A
# checkpoint trained on one vocabulary and served with another is a silent
# corruption, so the list has exactly one home (audit 14, "Tokenizer
# desync").
#
# The kernel is bundled with the project modules by ``scripts/kaggle_run.py
# --bundle``, so ``kislap.config`` is importable here. If it is not (a
# standalone run of this file), the fallback below keeps the kernel working
# with the list that produced the *shipped* artifact — and the mismatch is
# loud rather than silent.
#
# NOTE: this bakes the 15 tokens of the published artifact. The four
# ``<|plan|>``/``<|patch|>`` dialect markers are deliberately NOT here: a
# vocabulary bump changes the embedding table and invalidates every
# checkpoint trained against the current vocabulary (ADR 0010). Adding them
# is a separate, deliberate bake — not a side effect of this one.
try:
    from kislap.config import SPECIAL_TOKENS as _CONFIG_SPECIALS

    SPECIALS = list(_CONFIG_SPECIALS.values())
except ImportError:  # pragma: no cover — standalone kernel run
    SPECIALS = [
        "<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>",
        "<|system|>", "<|user|>", "<|assistant|>",
        "<|think|>", "</|think|>",
        "<|tool_call|>", "<|tool_result|>",
        "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
        "<|memory|>",
    ]
    print("WARNING: kislap.config not importable; using the fallback special "
          "token list, which may differ from the shipped config", flush=True)

# Core Filipino function words whose single-token coverage decides how
# expensive Filipino text is (audit track 12 §3: 26% more tokens than
# English at the natural mix, because only 29 of these 35 are single tokens).
FILIPINO_FUNCTION_WORDS = [
    "ang", "ng", "sa", "na", "ay", "mga", "at", "ito", "iyon", "kung",
    "para", "din", "rin", "lang", "naman", "kasi", "talaga", "po", "opo",
    "oo", "hindi", "pwede", "gusto", "mahal", "araw", "gabi", "tubig",
    "bahay", "tao", "bata", "kumusta", "salamat", "walang", "maraming",
    "kislap",
]


def filipino_word_coverage(tok: Tokenizer) -> dict:
    """How many of the core Filipino words are a single token, and what the
    fragmentation costs. Reported per variant so the artifact shows the tax."""
    single = []
    fragmented = {}
    for word in FILIPINO_FUNCTION_WORDS:
        ids = tok.encode(word, add_special_tokens=False).ids
        if len(ids) == 1:
            single.append(word)
        else:
            fragmented[word] = len(ids)
    return {
        "single_token_words": len(single),
        "of_total": len(FILIPINO_FUNCTION_WORDS),
        "fragmented": fragmented,
    }

SOURCES = [
    ("filipino", "HuggingFaceFW/fineweb-2", "fil_Latn", 40),
    ("filipino", "MaAIos/HLPT2.0-filipino-subset", None, 20),
    ("filipino", "MaAIos/c4-filipino-subset", None, 20),
    ("english", "HuggingFaceFW/fineweb-edu", "sample-100BT", 60),
    ("code", "codeparrot/codeparrot-clean", None, 40),
]

# GPT-2's split pattern, and the same pattern with numbers chunked 1-2 digits
# at a time. nanochat tested several digit patterns and found `{1,2}` best at a
# 32k vocabulary ("avoids wasting tokens on numbers"); our mix is 30% code+math,
# so it is measured rather than assumed.
GPT2_RE = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
DIGITS_RE = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}{1,2}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"

VARIANTS = [
    ("bpe32k", 32000, "regex", {}),
    ("bpe48k", 48000, "regex", {}),
    ("bpe64k", 64000, "regex", {}),
    ("bpe48k_nopretok", 48000, "none", {}),
    ("bpe48k_digits", 48000, "digits", {}),
    # The Filipino-first tax, measured rather than assumed (audit track 12 §3):
    # at the natural mix, Filipino costs ~26% more tokens than English for
    # equivalent content (3.62 vs 4.56 bytes/token), because only 29 of 35 core
    # Filipino function words are single tokens. Repeating the Filipino groups
    # in the BPE *training* stream re-allocates merge budget to them at the
    # same vocabulary size. This is the cheapest possible tokenizer fix: no
    # architecture change, no vocabulary change, CPU-only, and it is measured
    # against the incumbent on the same holdout.
    ("bpe32k_fil3x", 32000, "regex", {"group_repeat": {"filipino": 3}}),
    ("bpe32k_fil6x", 32000, "regex", {"group_repeat": {"filipino": 6}}),
]

_only = os.environ.get("KISLAP_TOKENIZER_VARIANTS", "")
if _only:
    _wanted = {n.strip() for n in _only.split(",") if n.strip()}
    VARIANTS = [v for v in VARIANTS if v[0] in _wanted]
    if not VARIANTS:
        raise SystemExit(f"no known variant in {_only!r}")


def make_pretokenizer(mode: str):
    if mode == "regex":
        return pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    if mode == "digits":
        return pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(pattern=DIGITS_RE, behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
    if mode == "none":
        return None
    raise ValueError(f"unknown pretokenizer mode: {mode}")

TAGLISH_PROBE = (
    "Uy kumusta na? Actually, I was thinking na mag-build tayo ng sarili nating "
    "AI model na kaya mag-run kahit walang internet. Grabe, ang cool diba? "
    "Let me know kung game ka, tapos simulan natin agad."
)
FILIPINO_PROBE = (
    "Ang wika ay bahagi ng ating kultura at pagkakakilanlan. Sa pamamagitan ng "
    "pagbabasa at pagsusulat, napapaunlad natin ang ating kaisipan at "
    "nagkakaroon tayo ng mas malalim na pag-unawa sa mundo."
)


def collect(dataset: str, config, mb_target: float, text_keys=("text", "content", "code")):
    texts = []
    got = 0.0
    try:
        ds = datasets.load_dataset(dataset, config, split="train", streaming=True)
    except Exception as e:  # noqa: BLE001
        print(f"[skip] {dataset} {config}: {type(e).__name__}: {e}")
        return texts
    for row in ds:
        t = ""
        for k in text_keys:
            v = row.get(k)
            if isinstance(v, str) and v:
                t = v
                break
        if not t:
            continue
        texts.append(t)
        got += len(t.encode("utf-8")) / 1e6
        if got >= mb_target:
            break
    print(f"  collected {len(texts)} docs, ~{got:.1f} MB from {dataset}")
    return texts


def bytes_per_token(tok: Tokenizer, texts):
    n_tokens = 0
    n_bytes = 0
    for t in texts:
        n_tokens += len(tok.encode(t).ids)
        n_bytes += len(t.encode("utf-8"))
    return n_bytes / max(1, n_tokens)


def main() -> int:
    groups = {}
    for group, dataset, config, mb in SOURCES:
        print("collecting", group, dataset, config or "-", f"{mb} MB target")
        texts = collect(dataset, config, mb)
        groups.setdefault(group, []).extend(texts)

    train, holdout = {}, {}
    # The sources are collected in a fixed order (Filipino first), so taking
    # the *tail* as the holdout scored every candidate on a contiguous block
    # of whichever language happens to come last — the same order bias the
    # pilot pipeline fixed (audit P12/P5). Shuffling first makes the holdout a
    # uniform sample of the group, and a fixed seed keeps it reproducible.
    rng = random.Random(SEED)
    for g, texts in groups.items():
        shuffled = list(texts)
        rng.shuffle(shuffled)
        cut = max(1, int(len(shuffled) * 0.05))
        holdout[g] = shuffled[:cut]
        train[g] = shuffled[cut:]
    train_all = [t for g in train for t in train[g]]
    total_mb = sum(len(t.encode("utf-8")) for t in train_all) / 1e6
    print(f"training corpus: {len(train_all)} docs, ~{total_mb:.1f} MB")

    results = {}
    for name, vocab, pretok_mode, options in VARIANTS:
        t0 = time.time()
        # A group repeated N times in the training stream spends N times its
        # natural merge budget on that language (audit track 12 §3).
        repeat = (options.get("group_repeat") or {})
        stream = train_all
        if repeat:
            weighted = []
            for group in train:
                copies = max(1, int(repeat.get(group, 1)))
                weighted.extend(train[group] * copies)
            stream = weighted
            print(f"[{name}] weighting groups by {repeat}: "
                  f"{len(stream)} docs from {len(train_all)}")
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = make_pretokenizer(pretok_mode)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab,
            special_tokens=SPECIALS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(stream, trainer=trainer)

        metrics = {}
        for g, texts in holdout.items():
            metrics[f"bytes_per_token_{g}"] = round(bytes_per_token(tok, texts), 4)
        metrics["bytes_per_token_taglish_probe"] = round(
            bytes_per_token(tok, [TAGLISH_PROBE]), 4
        )
        metrics["bytes_per_token_filipino_probe"] = round(
            bytes_per_token(tok, [FILIPINO_PROBE]), 4
        )
        metrics["overall"] = round(
            bytes_per_token(tok, [t for g in holdout for t in holdout[g]]), 4
        )
        metrics["token_premium_fil_vs_eng"] = round(
            metrics.get("bytes_per_token_english", 1.0)
            / max(1e-9, metrics.get("bytes_per_token_filipino", 1.0)),
            4,
        )
        metrics["train_seconds"] = round(time.time() - t0, 1)
        metrics["actual_vocab"] = tok.get_vocab_size()
        metrics["filipino_word_coverage"] = filipino_word_coverage(tok)
        # The shipped corpus's byte mix (EN 50 / FIL 20 / code 25 / math 5;
        # math is not measured by this kernel, so the three measured groups
        # are renormalised). Reporting the holdout "overall" alone flatters
        # any Filipino-weighted variant: this bake-off's holdout is ~44%
        # Filipino by bytes while the shipping corpus is 20% (research note
        # 2026-12-05). bytes/token is a HARMONIC quantity — the mix figure is
        # 1 / sum(byte_share / bpt), never a weighted mean of bpt.
        ship = {"english": 0.50, "filipino": 0.20, "code": 0.25}
        if all(f"bytes_per_token_{g}" in metrics for g in ship):
            total_share = sum(ship.values())
            metrics["bytes_per_token_shipping_mix"] = round(
                1.0 / sum(ship[g] / total_share / metrics[f"bytes_per_token_{g}"]
                          for g in ship),
                4,
            )

        tok.save(f"/kaggle/working/{name}.json")
        results[name] = metrics
        print(f"[{name}] {json.dumps(metrics)}")

    report = {
        "corpus_mb": round(total_mb, 1),
        "sources": SOURCES,
        "variants": {n: {"vocab": v, "pretok": m, **o} for n, v, m, o in VARIANTS},
        "results": results,
    }
    with open("/kaggle/working/report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    lines = ["# Kislap tokenizer bake-off v1", "", f"corpus: ~{total_mb:.1f} MB", ""]
    lines.append("| variant | vocab | fil bpt | eng bpt | code bpt | taglish probe | premium fil/eng | fil words | **shipping-mix bpt** |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, m in results.items():
        coverage = m.get("filipino_word_coverage", {})
        words = ("—" if not coverage else
                 f"{coverage.get('single_token_words','—')}/{coverage.get('of_total','—')}")
        lines.append(
            f"| {name} | {m['actual_vocab']} | {m.get('bytes_per_token_filipino','—')} | "
            f"{m.get('bytes_per_token_english','—')} | {m.get('bytes_per_token_code','—')} | "
            f"{m.get('bytes_per_token_taglish_probe','—')} | {m['token_premium_fil_vs_eng']} | {words} | "
            f"{m.get('bytes_per_token_shipping_mix','—')} |"
        )
    lines.append("")
    lines.append("**shipping-mix bpt** is the corpus the pilot actually trains on "
                 "(EN 50 / FIL 20 / code 25, math unmeasured), not this kernel's "
                 "holdout — which is ~44% Filipino by bytes and therefore flatters "
                 "Filipino-weighted variants.")
    with open("/kaggle/working/report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
