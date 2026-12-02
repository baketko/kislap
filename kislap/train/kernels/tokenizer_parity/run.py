# Tokenizer parity (Kaggle, CPU).
#
# The phone cannot import `tokenizers`, so kislap/data/tokenizer.py is only a
# claim until it is checked against the reference implementation on the *same*
# file and the *same* strings. This kernel encodes a fixed probe set with the
# Rust library and writes parity.json; tests/test_tokenizer.py compares the
# local loader against it.
#
# The probes were chosen to exercise every branch of the GPT-2 split regex:
# contractions, one vs many spaces, tabs/newlines, digits, punctuation runs,
# Tagalog diacritics, emoji with a skin-tone modifier, CJK, CJK numerals,
# combining marks, code, NBSP, and the special tokens in the middle of text.
#
# CJK numerals (五, 〇, 壹 …) deserve their own probes: Python's ``isnumeric``
# accepts Numeric_Type=Numeric hanzi that Rust's ``\p{N}`` does not. The
# splitter's class order (space → letter → number) routes them through the
# letter branch in both implementations, but that ordering is now *evidence*,
# not an assumption: if either library ever changes, these probes diverge and
# the fixture test fails loudly.
#
# Shipping tokenizer: bpe32k (ADR 0006). The fixture used to pin the
# superseded bpe48k file, which left the loader the corpus actually uses
# unproven (audit follow-up A1/ADR-0006).
import hashlib
import json
import urllib.request

from tokenizers import Tokenizer

URL = "https://huggingface.co/Caasiyatnilab/kislap-tokenizers/resolve/main/bpe32k.json"
# Pinned: the local test compares against the same bytes. A silently updated
# Hub file would turn this from a parity check into a comparison of unknowns.
EXPECTED_SHA256 = "5e8267ac007fd2d42e502a2e719bea2e9c0019d50dbcdfa3b919689e2da7bdf2"

PROBES = [
    "",
    "hello",
    "hello world",
    "hello  world",
    "hello   world",
    "  leading and trailing  ",
    "it's don't we'll I'm you've",
    "Kislap ay isang maliit na modelo. It prints JSON, then stops.",
    "Ang wika ay bahagi ng ating kultura at pagkakakilanlan.",
    "Nakatira siya sa Maynila. Maligayang pagdating!",
    "emoji \U0001f600\U0001f44d\U0001f3fd and CJK \u4e2d\u6587 \u65e5\u672c\u8a9e",
    # Numeric_Type=Numeric hanzi: Python isnumeric() says yes, Rust \p{N} no.
    # The splitter must class them as letters in both (isalpha wins first).
    "CJK numerals: \u7b2c\u4e94\u7ae0 \u7b2c\u3007\u8282 \u56db\u5341\u516d \u58f9\u4f70\u8d30\u62fe\u53c1",
    "\u4e94\u5341\u4f59\u5e74\uff0c\u4eba\u751f\u767e\u5473\u3002",
    "caf\u00e9 na\u00efve r\u00e9sum\u00e9",
    "combining: e\u0301 a\u0308",
    "def f(x):\n    return x ** 2\n",
    "{\"tool\": \"read\", \"args\": {\"path\": \"a.py\"}}",
    "0123456789 12.5% 1,000,000",
    "<|bos|>hello<|eos|>",
    "a<|eos|>b",
    "text<|user|>hi<|assistant|>yo",
    "  ",
    "\n\n",
    "\t\t",
    "a" * 300,
    "lorem ipsum dolor sit amet " * 40,
    "x\u00a0y",
]


def main() -> int:
    path = "/kaggle/working/bpe32k.json"
    urllib.request.urlretrieve(URL, path)
    with open(path, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    if sha != EXPECTED_SHA256:
        raise SystemExit(f"tokenizer changed: {sha} != {EXPECTED_SHA256}")
    tok = Tokenizer.from_file(path)
    items = []
    for text in PROBES:
        enc = tok.encode(text)
        items.append({"text": text, "ids": enc.ids, "tokens": enc.tokens})
        print(json.dumps({"n": len(enc.ids), "text": text[:40]}), flush=True)
    payload = {
        "tokenizer_sha256": sha,
        "vocab_size": tok.get_vocab_size(),
        "items": items,
    }
    with open("/kaggle/working/parity.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    print("wrote parity.json:", len(items), "probes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
