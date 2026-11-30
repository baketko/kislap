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
# Tagalog diacritics, emoji with a skin-tone modifier, CJK, combining marks,
# code, NBSP, and the special tokens in the middle of text.
import hashlib
import json
import urllib.request

from tokenizers import Tokenizer

URL = "https://huggingface.co/Caasiyatnilab/kislap-tokenizers/resolve/main/bpe48k.json"
# Pinned: the local test compares against the same bytes. A silently updated
# Hub file would turn this from a parity check into a comparison of unknowns.
EXPECTED_SHA256 = "b05a470261ab55c51861211185435f9c02f978985a3b3b8b6026bf058f736abb"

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
    path = "/kaggle/working/bpe48k.json"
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
