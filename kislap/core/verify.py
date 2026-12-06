"""Verified Mode: every claim is **verified** or **flagged**.

The spec's rule is blunt: a "100%" claim is only allowed through a
Verified Mode, and even then it must come back as *verified* or *flagged*.
Never as silence, never as a confident guess.

This module is that policy layer. It is deliberately **not** a prompt
phrase and **not** a model's belief about itself:

* the **answer** is split into claims (lines / sentences);
* each claim is checked against the *evidence* the run actually has — the
  citation table from RAG, the results of checks that ran, the artifacts
  that were produced;
* a claim that cites something unknown, asserts something absolute without
  a passing check, or hedges without evidence is **flagged**, with the
  reason;
* a claim with evidence is **verified**.

The output is a report, not a rewrite: the caller decides how to render
it. The point is that the difference between "true" and "checked" stops
being invisible.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

VERIFIED = "verified"
FLAGGED = "flagged"

# Language that asserts a universal guarantee. A universal needs a check.
ABSOLUTE_MARKERS = (
    "100%", "always", "never", "perfect", "perfectly", "guaranteed",
    "guarantees", "completely", "every single", "no exceptions",
    "without fail", "flawless",
)

# Language that admits uncertainty. Not wrong — but not verified either.
HEDGE_MARKERS = (
    "i think", "i believe", "probably", "maybe", "perhaps", "seems like",
    "i guess", "should be", "might be", "not sure", "i suspect",
)

# A citation handle: a source plus a position, e.g. "notes.md#3".
CITATION_RE = re.compile(r"([A-Za-z0-9_./-]+#\d+)")
# A bracketed reference: either a citation handle or a check name.
BRACKET_RE = re.compile(r"\[([^\]\n]{1,120})\]")
CITATION_HANDLE_RE = re.compile(r"^[A-Za-z0-9_./-]+#\d+$")

#: A path-like token in a claim: a name with a known file extension. The
#: extension list is closed on purpose — a permissive rule would read "e.g."
#: or "etc." as a filename and flag ordinary prose.
ARTIFACT_EXTENSIONS = (
    "py", "md", "json", "jsonl", "txt", "toml", "yaml", "yml", "cfg", "ini",
    "sh", "js", "ts", "html", "css", "csv", "tsv", "ipynb", "log", "pt",
    "safetensors", "gguf",
)
ARTIFACT_TOKEN_RE = re.compile(
    r"(?<![\w/.-])([A-Za-z0-9_][A-Za-z0-9_./-]*\.(" + "|".join(ARTIFACT_EXTENSIONS)
    # Not part of a longer word ("a.pyx"), and not a compound name ("a.py.bak"),
    # but a sentence-ending period after the name is fine ("fixed a.py.").
    + r"))(?![\w/-])(?!\.[A-Za-z0-9])"
)


@dataclass
class Claim:
    """One claim and its verdict."""

    text: str
    status: str = VERIFIED
    reason: str = ""
    citations: List[str] = field(default_factory=list)

    @property
    def verified(self) -> bool:
        return self.status == VERIFIED

    def to_json(self) -> Dict[str, object]:
        return {
            "text": self.text,
            "status": self.status,
            "reason": self.reason,
            "citations": list(self.citations),
        }


@dataclass
class VerifiedReport:
    """The verdict for a whole answer."""

    claims: List[Claim] = field(default_factory=list)

    @property
    def verified_claims(self) -> List[Claim]:
        return [c for c in self.claims if c.verified]

    @property
    def flagged_claims(self) -> List[Claim]:
        return [c for c in self.claims if not c.verified]

    @property
    def all_verified(self) -> bool:
        return bool(self.claims) and not self.flagged_claims

    def counts(self) -> Dict[str, int]:
        return {VERIFIED: len(self.verified_claims), FLAGGED: len(self.flagged_claims)}

    def to_json(self) -> Dict[str, object]:
        return {
            "claims": [c.to_json() for c in self.claims],
            "counts": self.counts(),
            "all_verified": self.all_verified,
        }

    def render(self, verified_mark: str = "verified", flagged_mark: str = "flagged") -> str:
        """The answer, with each claim marked."""
        lines = []
        for claim in self.claims:
            if claim.verified:
                lines.append(f"{claim.text}  [{verified_mark}]")
            else:
                lines.append(f"{claim.text}  [{flagged_mark}: {claim.reason}]")
        return "\n".join(lines)


def split_claims(text: str) -> List[str]:
    """Split an answer into candidate claims.

    One claim per line, and per sentence when a line holds several. A
    bullet or a numbered item is one claim; a heading is not a claim and
    is dropped.
    """
    claims: List[str] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            continue
        # A bullet marker is not part of the claim text.
        line = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line).strip()
        if not line:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", line):
            sentence = sentence.strip()
            if sentence:
                claims.append(sentence)
    return claims


def find_citations(text: str) -> List[str]:
    """The citation handles a claim mentions."""
    seen: List[str] = []
    for match in CITATION_RE.finditer(text or ""):
        handle = match.group(1)
        if handle not in seen:
            seen.append(handle)
    return seen


def find_artifacts(text: str) -> List[str]:
    """The path-like names a claim mentions (``mathutil.py``, ``a/b.md``).

    Citation handles are stripped first: ``src/app.py#0`` is a citation, not
    an artifact, and must be judged by the citation table alone.
    """
    cleaned = CITATION_RE.sub(" ", text or "")
    seen: List[str] = []
    for match in ARTIFACT_TOKEN_RE.finditer(cleaned):
        token = match.group(1)
        if token not in seen:
            seen.append(token)
    return seen


def find_check_refs(text: str) -> List[str]:
    """The named checks a claim cites, e.g. ``[corpus_count]``.

    A bracketed token that is *not* a citation handle is a check name. A
    claim that cites a check is claiming that check covers it — which is
    why an unrelated passing check must not verify it.
    """
    seen: List[str] = []
    for match in BRACKET_RE.finditer(text or ""):
        token = match.group(1).strip()
        if not token or CITATION_HANDLE_RE.match(token):
            continue
        if token not in seen:
            seen.append(token)
    return seen


def find_markers(text: str, markers: Iterable[str]) -> List[str]:
    """Which of ``markers`` appear in the text."""
    lowered = (text or "").lower()
    return [m for m in markers if m in lowered]


class Verifier:
    """Decides whether a claim is verified or flagged.

    The verifier knows three things and nothing else:

    * ``citations`` — the citation table that *resolves* (a handle → what
      it points at). A claim citing a handle that is not in the table is
      flagged, because that is a claim about evidence that does not exist;
    * ``checks`` — named checks that ran, and passed. A universal claim
      ("always", "100%") needs one of them;
    * ``artifacts`` — the names of artifacts the run **touched** (read or
      wrote). A claim naming an artifact that does not exist is flagged: the
      run never saw that thing, so the claim is not checkable.
    """

    def __init__(self, citations: Optional[Dict[str, Dict[str, object]]] = None,
                 checks: Optional[Dict[str, bool]] = None,
                 artifacts: Optional[Iterable[str]] = None) -> None:
        self.citations = dict(citations or {})
        self.checks = dict(checks or {})
        self.artifacts = set(artifacts or ())

    # -- adding evidence ------------------------------------------------

    def add_citation(self, handle: str, meta: Optional[Dict[str, object]] = None) -> None:
        self.citations[handle] = dict(meta or {})

    def add_check(self, name: str, passed: bool) -> None:
        self.checks[name] = bool(passed)

    def add_artifact(self, name: str) -> None:
        self.artifacts.add(name)

    # -- the decision ----------------------------------------------------

    def check_claim(self, text: str) -> Claim:
        """The verdict for one claim.

        Evidence comes from two places, and a claim needs one of them:
        a **citation** that resolves, or a **check it names** that passed.
        An unrelated passing check verifies nothing — a claim says which
        evidence covers it.
        """
        citations = find_citations(text)
        check_refs = find_check_refs(text)

        unknown_citations = [c for c in citations if c not in self.citations]
        if unknown_citations:
            return Claim(text=text, status=FLAGGED,
                         reason=f"cites unknown source: {', '.join(unknown_citations)}",
                         citations=citations)

        unknown_checks = [c for c in check_refs if c not in self.checks]
        if unknown_checks:
            return Claim(text=text, status=FLAGGED,
                         reason=f"cites unknown check: {', '.join(unknown_checks)}",
                         citations=citations)

        named_artifacts = find_artifacts(text)
        unknown_artifacts = [a for a in named_artifacts if a not in self.artifacts]
        if unknown_artifacts:
            return Claim(text=text, status=FLAGGED,
                         reason=("names an artifact this run did not touch: "
                                 + ", ".join(unknown_artifacts)),
                         citations=citations)

        failed_checks = [c for c in check_refs if not self.checks.get(c, False)]
        if failed_checks:
            return Claim(text=text, status=FLAGGED,
                         reason=f"the cited check failed: {', '.join(failed_checks)}",
                         citations=citations)

        passing = [c for c in check_refs if self.checks.get(c, False)]
        # An artifact the run produced is evidence about what the run did; a
        # check is evidence about what the run proved. Both are named.
        evidence = bool(citations) or bool(passing) or bool(named_artifacts)

        absolute = find_markers(text, ABSOLUTE_MARKERS)
        if absolute and not passing:
            return Claim(text=text, status=FLAGGED,
                         reason=f"universal claim without a passing check ({', '.join(absolute)})",
                         citations=citations)

        hedges = find_markers(text, HEDGE_MARKERS)
        if hedges and not evidence:
            return Claim(text=text, status=FLAGGED,
                         reason=f"hedged without evidence ({', '.join(hedges)})",
                         citations=citations)

        if not evidence:
            return Claim(text=text, status=FLAGGED, reason="no evidence", citations=citations)

        return Claim(text=text, status=VERIFIED, citations=citations)

    def check_answer(self, answer: str) -> VerifiedReport:
        """The verdict for a whole answer.

        The thinking block is **not** part of the answer. The runtime keeps
        the model's reasoning in the same message as its answer, and
        checking that reasoning as if it were a public claim flagged every
        trajectory ("<|think|>The citation resolves to a real document."
        → "no evidence") — the model's private notes are not claims it
        has to support (audit 14).
        """
        from .modes import split_thinking

        _thinking, spoken = split_thinking(answer or "")
        return VerifiedReport(claims=[self.check_claim(c) for c in split_claims(spoken)])

    # -- rendering ------------------------------------------------------

    def render(self, answer: str, verified_mark: str = "verified",
               flagged_mark: str = "flagged") -> str:
        """The answer, marked up. An empty answer stays empty."""
        report = self.check_answer(answer)
        if not report.claims:
            return answer
        return report.render(verified_mark, flagged_mark)


def verified_or_flagged(answer: str, verifier: Verifier) -> Dict[str, object]:
    """The report as a plain dict — the shape a harness or API returns."""
    return verifier.check_answer(answer).to_json()


def flag_reason(answer: str, verifier: Verifier) -> List[str]:
    """Just the reasons a claim was flagged."""
    report = verifier.check_answer(answer)
    return [c.reason for c in report.flagged_claims if c.reason]
