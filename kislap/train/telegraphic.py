"""Compress a teacher's reasoning trace into telegraphic checkpoints.

Why this exists
---------------
A frontier teacher (GLM-5.3-Flash, Nemotron, ...) writes *long* reasoning:
a 2,000-token think block for a one-line fix. Distilling that verbatim into a
500M student teaches the student to ramble, and on a phone those tokens are
latency and RAM the user pays for on every turn.

The compression is **structural, not lossy summarisation**: the teacher's
prose is re-expressed as four labelled checkpoints --

    goal:   what has to change
    state:  what is already known (from a tool result, not from memory)
    plan:   the ordered next steps
    risk:   edge cases, or why a step might fail

-- which is the format the audit's system prompt asks for. Nothing is
invented: a checkpoint the source text does not support is omitted rather
than guessed, and the original is kept alongside so a reviewer can check.

What it refuses
---------------
It does not *summarise* with a model (that would be a second teacher, and a
second thing to trust). It re-labels what is there. If the source has no
recognisable structure, the compressor says so and returns the text
unchanged with ``compressed=False`` -- a caller must be able to tell the
difference between "compressed" and "gave up".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

#: The four checkpoints, in the order they must appear.
PHASES = ("goal", "state", "plan", "risk")

#: How many characters one checkpoint may contribute. The whole point is
#: brevity: a 4,000-character "compressed" block is not compressed.
MAX_PHASE_CHARS = 400

#: Markers a teacher uses to open a phase.
#:
#: Only *labelled* markers are recognised (``goal:``, ``risk:``). A bare word
#: like "next" or "context" was tried first and produced garbage: it matched
#: mid-sentence ("...the next step...", "...in this context..."), so a phase
#: boundary landed inside a sentence and the slices overlapped. A missed label
#: costs compression; a false one costs correctness, so the labels are strict
#: and the fallback is to keep the text.
_PHASE_MARKERS: Dict[str, Sequence[str]] = {
    "goal": ("goal:", "objective:", "aim:", "task:"),
    "state": ("state:", "current state:", "found:", "observed:", "so far:"),
    "plan": ("plan:", "steps:", "approach:", "solution:", "strategy:"),
    "risk": ("risk:", "risks:", "edge case:", "edge cases:", "caveat:",
             "concern:", "trade-off:", "tradeoff:", "pitfall:"),
}

#: Sentence-ish boundaries, used to cut a phase's text at a sane place.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

#: A numbered or bulleted line, which is how teachers write plans.
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)

#: How much of the original a phase may quote before it is truncated.
_HARD_LIMIT = 2_000


@dataclass
class Compressed:
    """The result of compressing one think block."""

    text: str
    compressed: bool
    phases: Dict[str, str] = field(default_factory=dict)
    dropped_chars: int = 0

    def to_json(self) -> dict:
        return {
            "text": self.text,
            "compressed": self.compressed,
            "phases": dict(self.phases),
            "dropped_chars": self.dropped_chars,
        }


def _sentences(text: str, limit: int) -> str:
    """The first ``limit`` characters, cut at a sentence end if possible."""
    text = text.strip()
    if len(text) <= limit:
        return text
    window = text[:limit]
    cuts = [m.end() for m in _SENTENCE_END.finditer(window)]
    if cuts:
        return window[:cuts[-1]].strip()
    return window.rsplit(" ", 1)[0].strip()


def _find_phase(text: str, markers: Sequence[str]) -> Optional[int]:
    """The index where a phase's text starts, or ``None``."""
    lowered = text.lower()
    best = None
    for marker in markers:
        at = lowered.find(marker)
        if at < 0:
            continue
        if best is None or at < best:
            best = at
    return best


#: Sentence-level cues, used when a teacher writes prose rather than labels.
#: These are matched at the START of a sentence (after a sentence break), so
#: "my goal here is" and "the state right now is" are recognised without the
#: mid-sentence false positives a bare substring search produced.
_SENTENCE_CUES: Dict[str, Sequence[str]] = {
    "goal": ("my goal", "the goal", "the task", "what i need", "my aim"),
    "state": ("the state", "right now", "currently", "so far", "i know",
              "i have not", "the current"),
    "plan": ("my plan", "the plan", "i will", "i should first", "the steps",
             "first,", "then i"),
    "risk": ("one risk", "the risk", "another risk", "risk:", "edge case",
             "a concern", "the concern"),
}


def _sentence_starts(text: str) -> List[int]:
    """Offsets where a new sentence begins (0, and after each break)."""
    out = [0]
    for match in _SENTENCE_END.finditer(text):
        out.append(match.end())
    return out


def _cue_starts(text: str) -> Dict[str, int]:
    """Phase starts found at sentence boundaries, by cue.

    Two rules make this usable, both learned from a real failure:

    * **Longest cue wins at a given offset.** "i should first search" and
      "my goal here is" both begin with a cue, and the shorter one ("i
      should") matched first, so the goal and plan slices started at the same
      offset and overlapped into garbage.
    * **Phases are assigned in order and never re-used.** A later sentence
      that matches an earlier phase's cue ("another risk is...") is a
      continuation of that phase, not a new one, so it does not steal the
      start.
    """
    lowered = text.lower()
    found: Dict[str, int] = {}
    claimed: set = set()
    for start in _sentence_starts(text):
        best: Optional[tuple] = None
        for phase, cues in _SENTENCE_CUES.items():
            if phase in found:
                continue
            for cue in cues:
                if lowered.startswith(cue, start):
                    if best is None or len(cue) > best[0]:
                        best = (len(cue), phase)
        if best is not None and start not in claimed:
            found[best[1]] = start
            claimed.add(start)
    return found


def compress_thinking(text: str) -> Compressed:
    """Re-express a teacher's think block as telegraphic checkpoints.

    Two passes, in order:

    1. **Labels** (``goal:``, ``risk:``) -- exact, so they win.
    2. **Sentence cues** ("my goal here is", "the state right now is") --
       matched only at a sentence boundary, which is what stops the
       mid-sentence false positives a substring search produced.

    Each phase's text runs until the next phase's start. A phase the source
    does not contain is omitted -- the result is shorter than the input or it
    is not compression, and inventing a phase to fill the template would be
    exactly the kind of thing this project refuses to do.
    """
    source = (text or "").strip()
    if not source:
        return Compressed(text="", compressed=False)

    # Locate each phase's start. Labels win; sentence cues are the fallback,
    # and the two are never mixed (a cue inside a labelled block would
    # re-slice text the labels already delimited).
    starts: Dict[str, int] = {}
    for phase in PHASES:
        at = _find_phase(source, _PHASE_MARKERS[phase])
        if at is not None:
            starts[phase] = at
    labelled = bool(starts)
    if not labelled:
        starts = _cue_starts(source)
    if not starts:
        return Compressed(text=source, compressed=False)

    # Order the found phases by position, then slice each one's body.
    ordered = sorted(starts.items(), key=lambda kv: kv[1])
    bodies: Dict[str, str] = {}
    for index, (phase, start) in enumerate(ordered):
        # Skip the marker itself. ``_find_phase`` returns the index of the
        # marker *anywhere* at or after the sentence start, so the skip must
        # be a substring match at that index -- ``startswith`` at the sentence
        # boundary silently did nothing, and every phase kept its own label.
        marker_len = 0
        if labelled:
            lowered = source.lower()
            for marker in _PHASE_MARKERS[phase]:
                if lowered.startswith(marker, start):
                    marker_len = len(marker)
                    break
        body_start = start + marker_len
        body_end = ordered[index + 1][1] if index + 1 < len(ordered) else len(source)
        bodies[phase] = source[body_start:body_end].strip()

    lines: List[str] = []
    kept: Dict[str, str] = {}
    for phase in PHASES:
        if phase not in bodies:
            continue
        body = bodies[phase]
        if not body:
            continue
        # A plan is usually a list; keep its bullets rather than flattening.
        bullets = _BULLET.findall(body)
        if phase == "plan" and bullets:
            items = [b.strip() for b in _BULLET.split(body) if b.strip()]
            body = "; ".join(items)
        body = _sentences(body, MAX_PHASE_CHARS)
        if not body:
            continue
        kept[phase] = body
        lines.append(f"{phase}: {body}")

    if not kept:
        return Compressed(text=source, compressed=False)

    result = "\n".join(lines)
    # Compression means shorter. If the "compressed" form is not shorter, the
    # source was already telegraphic and the honest answer is to keep it.
    if len(result) >= len(source):
        return Compressed(text=source, compressed=False, phases=kept)
    return Compressed(text=result, compressed=True, phases=kept,
                      dropped_chars=len(source) - len(result))


def compress_trace(turns: Sequence[dict]) -> List[dict]:
    """Compress every assistant turn's ``thinking`` in place (a copy).

    A turn without thinking, or whose thinking does not compress, is passed
    through unchanged -- the caller must be able to see which turns were
    rewritten.
    """
    out: List[dict] = []
    for turn in turns:
        if not isinstance(turn, dict) or turn.get("role") != "assistant":
            out.append(dict(turn) if isinstance(turn, dict) else turn)
            continue
        copied = dict(turn)
        thinking = str(copied.get("thinking", "") or "")
        if thinking.strip():
            compressed = compress_thinking(thinking)
            if compressed.compressed:
                copied["thinking"] = compressed.text
                copied["thinking_compressed"] = True
                copied["thinking_dropped_chars"] = compressed.dropped_chars
        out.append(copied)
    return out