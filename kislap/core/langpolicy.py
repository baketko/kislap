"""Output-language policy: Filipino and English out, Taglish in only.

The spec's rule is precise:

> must produce **Filipino and English outputs**. Taglish is an
> **input format only** — understand it, never output it.

That needs to be a **runtime guard**, not a wish in the prompt. This
module is the guard:

* **input** may be Taglish, and is classified but **never blocked**;
* **output** is classified sentence by sentence, and a sentence that mixes
  Filipino and English is **flagged**.

The rule is *sentence-level purity*. A response may be entirely Filipino,
entirely English, or a document with a Filipino paragraph and an English
paragraph — each sentence is checked on its own. What is not allowed is a
single sentence that code-switches, because that is Taglish.

**Honest scope.** This is a **lexical heuristic**, not a language model.
It has known limits — quoted English, product names, loanwords that are
common in both languages — and it is written to *flag*, not to silently
rewrite. Code blocks, URLs and inline code are excluded from the check,
because "print('hello')" is not Taglish. The policy is enforced by
Verified Mode as a named check, so a claim about language compliance is
verified or flagged like any other claim, never asserted.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Verdict statuses for an output.
OK = "ok"          # monolingual Filipino, monolingual English, or code-only
FLAGGED = "flagged"  # a sentence mixes Filipino and English (Taglish)
EMPTY = "empty"      # nothing to judge

# Input classifications.
IN_EN = "en"
IN_FIL = "fil"
IN_TAGLISH = "taglish"
IN_CODE = "code"
IN_EMPTY = "empty"

# Filipino markers: particles, pronouns, common words that are not loans.
# Deliberately excludes words that also live in English ("okay", "sorry",
# "yes", "no", "hi") — a marker that appears in both languages cannot
# distinguish them.
FILIPINO_MARKERS = frozenset({
    # particles / connectives
    "ang", "ng", "mga", "sa", "at", "ay", "kung", "dahil", "pero", "kayak",
    "kaya", "bakit", "paano", "ano", "sino", "saan", "kailan", "magkano",
    "para", "upang", "kapag", "bago", "pagkatapos", "habang", "tapos",
    # pronouns
    "ako", "ikaw", "kami", "tayo", "sila", "niya", "natin", "ninyo",
    "nila", "ko", "mo", "natin", "natin", "kita", "nila", "kanila",
    "siya", "sila", "atin", "inyo",
    # common verbs / adjectives / adverbs
    "dapat", "pwede", "puwede", "gusto", "ayaw", "kailangan", "mahal",
    "salamat", "kumusta", "magandang", "mabuti", "maling", "tama",
    "malaki", "maliit", "bago", "luma", "bago", "ngayon", "bukas",
    "kahapon", "mga", "lamang", "lang", "muli", "basta", "sigе",
    "sige", "tuloy", "hanggang", "mula", "tungo", "bawat", "lahat",
    "marami", "kaunti", "gabi", "umaga", "hapon", "gabi", "tanghali",
    "oras", "taon", "buwan", "araw", "linggo", "oras",
    # question / statement particles
    "ba", "pa", "rin", "po", "raw", "naman", "daw", "kita", "ba",
    "yung", "iyon", "iyon", "iyan", "ito", "iwal", "hindi", "wala", "may",
    "meron", "nasa", "pumunta", "pupunta", "nang", "para", "tungkol",
    "mukhang", "narito", "doon", "dito", "kulang", "sobra", "halos",
})

# English markers: function words that are not borrowed into everyday
# Filipino usage. A Taglish sentence needs at least one of these.
ENGLISH_MARKERS = frozenset({
    "the", "is", "are", "was", "were", "be", "been", "being", "am",
    "and", "but", "or", "if", "of", "to", "in", "on", "at", "by", "for",
    "you", "your", "yours", "we", "our", "ours", "they", "their", "them",
    "i", "my", "me", "he", "him", "his", "she", "her", "it", "its",
    "this", "that", "these", "those", "there", "here", "what", "which",
    "who", "whom", "whose", "when", "where", "why", "how", "do", "does",
    "did", "can", "could", "should", "would", "will", "shall", "may",
    "might", "must", "have", "has", "had", "having", "not", "please",
    "thank", "thanks", "hello", "hows", "cant", "wont", "dont", "isnt",
    "lets", "thats", "its", "youre", "were", "well", "much", "very",
    "with", "from", "about", "into", "over", "after", "before", "because",
    "while", "until", "again", "also", "just", "like", "get", "got",
    "make", "made", "use", "used", "need", "know", "think", "want",
    "give", "take", "see", "say", "tell", "find", "work", "good", "bad",
})

# Threshold: how many markers of the other language a sentence needs
# before it counts as mixed. One accidental loanword ("the" in a Filipino
# sentence) should not flag a whole answer.
MIX_THRESHOLD = 2

# Words that are shared/ambiguous and must never decide a verdict.
AMBIGUOUS = frozenset({
    "okay", "ok", "sorry", "yes", "no", "hi", "hello", "computer", "video",
    "internet", "online", "office", "student", "teacher", "doctor",
    "market", "salary", "party", "data", "system", "program", "project",
})

CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
URL_RE = re.compile(r"https?://\S+")
PATH_RE = re.compile(r"(?:^|\s)(?:/|\./|~/)[^\s]+")
WORD_RE = re.compile(r"[A-Za-z']+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def strip_non_prose(text: str) -> str:
    """Remove code blocks, inline code, URLs and paths from ``text``."""
    if not text:
        return ""
    cleaned = CODE_FENCE_RE.sub(" ", text)
    cleaned = INLINE_CODE_RE.sub(" ", cleaned)
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = PATH_RE.sub(" ", cleaned)
    return cleaned


def split_sentences(text: str) -> List[str]:
    """Split prose into sentences (code already removed)."""
    cleaned = strip_non_prose(text)
    sentences: List[str] = []
    for line in cleaned.splitlines():
        line = line.strip()
        if not line:
            continue
        for sentence in SENTENCE_SPLIT_RE.split(line):
            sentence = sentence.strip()
            if sentence:
                sentences.append(sentence)
    return sentences


def _tokens(sentence: str) -> List[str]:
    return [w.lower() for w in WORD_RE.findall(sentence)]


def marker_counts(sentence: str) -> Tuple[int, int]:
    """``(filipino_markers, english_markers)`` in one sentence."""
    fil = eng = 0
    for token in _tokens(sentence):
        if token in AMBIGUOUS:
            continue
        if token in FILIPINO_MARKERS:
            fil += 1
        elif token in ENGLISH_MARKERS:
            eng += 1
    return fil, eng


@dataclass
class SentenceVerdict:
    """The verdict for one sentence."""

    text: str
    language: str = IN_EN
    fil_markers: int = 0
    eng_markers: int = 0
    mixed: bool = False

    def to_json(self) -> Dict[str, object]:
        return {
            "text": self.text,
            "language": self.language,
            "fil_markers": self.fil_markers,
            "eng_markers": self.eng_markers,
            "mixed": self.mixed,
        }


@dataclass
class OutputVerdict:
    """The verdict for a whole output."""

    status: str = OK
    language: str = IN_EN
    reason: str = ""
    sentences: List[SentenceVerdict] = field(default_factory=list)
    flagged_sentences: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status in (OK, EMPTY)

    def to_json(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "language": self.language,
            "reason": self.reason,
            "ok": self.ok,
            "sentences": [s.to_json() for s in self.sentences],
            "flagged_sentences": list(self.flagged_sentences),
        }


def classify_sentence(sentence: str) -> SentenceVerdict:
    """Classify one sentence as Filipino, English, or mixed."""
    fil, eng = marker_counts(sentence)
    verdict = SentenceVerdict(text=sentence, fil_markers=fil, eng_markers=eng)
    if fil >= MIX_THRESHOLD and eng >= MIX_THRESHOLD:
        verdict.language = IN_TAGLISH
        verdict.mixed = True
    elif fil > eng:
        verdict.language = IN_FIL
    elif eng > fil:
        verdict.language = IN_EN
    else:
        # No markers either way: not enough evidence to call it anything.
        verdict.language = IN_EMPTY
    return verdict


def classify_output(text: str) -> OutputVerdict:
    """Classify a model output against the output-language policy."""
    sentences = split_sentences(text)
    if not sentences:
        return OutputVerdict(status=EMPTY, language=IN_EMPTY,
                             reason="nothing to judge")
    verdicts = [classify_sentence(s) for s in sentences]
    mixed = [v for v in verdicts if v.mixed]
    languages = {v.language for v in verdicts if v.language != IN_EMPTY}
    if mixed:
        return OutputVerdict(
            status=FLAGGED,
            language=IN_TAGLISH,
            reason=(f"{len(mixed)} sentence(s) mix Filipino and English "
                    f"(Taglish is input-only)"),
            sentences=verdicts,
            flagged_sentences=[v.text for v in mixed],
        )
    if languages == {IN_FIL}:
        language = IN_FIL
    elif languages == {IN_EN}:
        language = IN_EN
    elif languages:
        # A document with a Filipino paragraph and an English paragraph is
        # allowed: each sentence is monolingual.
        language = "fil+en"
    else:
        language = IN_EMPTY
    return OutputVerdict(status=OK, language=language,
                         reason="every sentence is monolingual",
                         sentences=verdicts)


def classify_input(text: str) -> str:
    """Classify an input. Taglish is **allowed** here — never blocked."""
    if not text or not text.strip():
        return IN_EMPTY
    verdicts = [classify_sentence(s) for s in split_sentences(text)]
    if any(v.mixed for v in verdicts):
        return IN_TAGLISH
    languages = {v.language for v in verdicts if v.language != IN_EMPTY}
    if languages == {IN_FIL}:
        return IN_FIL
    if languages == {IN_EN}:
        return IN_EN
    if languages:
        return "fil+en"
    return IN_EMPTY


def check_output_language(text: str) -> Dict[str, object]:
    """The check as Verified Mode wants it: a name → a pass/fail.

    Register it with ``Verifier.add_check("output_language", ...)`` and a
    claim may cite ``[output_language]`` — the claim is then verified
    only if the output really is Filipino/English.
    """
    verdict = classify_output(text)
    return {
        "passed": verdict.ok,
        "status": verdict.status,
        "language": verdict.language,
        "reason": verdict.reason,
        "flagged_sentences": list(verdict.flagged_sentences),
    }


def output_language_check(name: str = "output_language"):
    """Build a callable that runs the check and returns a bool.

    Usage in a Verified Mode run::

        verifier = Verifier()
        verifier.add_check("output_language", output_language_check()(answer))
    """
    def _check(text: str) -> bool:
        return bool(check_output_language(text)["passed"])

    _check.__name__ = f"check_{name}"
    return _check


def language_policy_prompt() -> str:
    """The instruction the model is given — short, because the guard is code."""
    return (
        "Write your answer in Filipino or in English — one language at a "
        "time, sentence by sentence. Do not mix the two inside a sentence "
        "(that is Taglish, which is accepted as input but never as output). "
        "If you need both, write them as separate sentences or separate "
        "sections."
    )


def choose_output_language(context: str = "") -> str:
    """Pick the output language for a request.

    The rule of thumb: answer in the language of the *question*, unless
    the request says otherwise. A Taglish input is answered in Filipino
    (the English half of Taglish is usually the loanword layer, not the
    request's language).
    """
    kind = classify_input(context)
    if kind == IN_TAGLISH:
        return IN_FIL
    if kind == IN_EN:
        return IN_EN
    if kind == IN_FIL:
        return IN_FIL
    return IN_FIL


def language_hint(context: str = "") -> str:
    """A short hint for the system prompt: which language to answer in."""
    language = choose_output_language(context)
    if language == IN_EN:
        return "Answer in English."
    return "Answer in Filipino."


def iter_markers(text: str) -> Iterable[Tuple[str, str]]:
    """Yield ``(token, language)`` for each marker found — for debugging."""
    for sentence in split_sentences(text):
        for token in _tokens(sentence):
            if token in AMBIGUOUS:
                continue
            if token in FILIPINO_MARKERS:
                yield token, IN_FIL
            elif token in ENGLISH_MARKERS:
                yield token, IN_EN


def flagged_summary(verdict: OutputVerdict, limit: int = 3) -> str:
    """A short, human-readable summary of what was flagged."""
    if verdict.ok:
        return f"output language: {verdict.language} (ok)"
    shown = verdict.flagged_sentences[:limit]
    more = len(verdict.flagged_sentences) - len(shown)
    text = "; ".join(f'"{s}"' for s in shown)
    if more > 0:
        text += f" (+{more} more)"
    return f"Taglish in the output: {text}"


def normalize_input(text: str) -> str:
    """Normalize a Taglish input for the model's context.

    The input is *not* rewritten into anything else — that would lose
    information. This only strips the code/URL noise and trims the
    whitespace, and reports what it found.
    """
    return strip_non_prose(text).strip()


def policy_summary() -> Dict[str, object]:
    """A machine-readable summary of the policy (for docs and the API)."""
    return {
        "input": "Filipino, English or Taglish — all accepted",
        "output": "Filipino or English, sentence-level purity",
        "taglish_output": "flagged (never silently rewritten)",
        "code_urls_paths": "excluded from the check",
        "heuristic": True,
        "check_name": "output_language",
        "mixed_threshold": MIX_THRESHOLD,
        "filipino_markers": len(FILIPINO_MARKERS),
        "english_markers": len(ENGLISH_MARKERS),
        "ambiguous_ignored": len(AMBIGUOUS),
    }


__all__ = [
    "OK", "FLAGGED", "EMPTY",
    "IN_EN", "IN_FIL", "IN_TAGLISH", "IN_CODE", "IN_EMPTY",
    "FILIPINO_MARKERS", "ENGLISH_MARKERS", "AMBIGUOUS", "MIX_THRESHOLD",
    "SentenceVerdict", "OutputVerdict",
    "strip_non_prose", "split_sentences", "marker_counts",
    "classify_sentence", "classify_output", "classify_input",
    "check_output_language", "output_language_check",
    "language_policy_prompt", "choose_output_language", "language_hint",
    "iter_markers", "flagged_summary", "normalize_input", "policy_summary",
]
