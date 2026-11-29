"""Reasoning modes: think (default), flash (no thinking), boost (deep).

The spec asks for three modes, and the honest way to ship them is as a
*budgeted runtime policy*, not as three prompt strings:

===========  =========  =========================  =========================
Mode         Thinking   Thinking budget             Tool rounds
===========  =========  =========================  =========================
``flash``    no         0                           up to 4
``think``    yes        512 tokens (the default)    up to 8
``boost``    yes        2048 tokens + a critique    up to 16
===========  =========  =========================  =========================

"Think by default but fast" means the default budget is *small*: a 275M model
that thinks for 2000 tokens on every prompt is slow and usually worse. The
budget is expressed in tokens, and the runtime counts them approximately
(4 characters per token) so the policy can be enforced without a tokenizer
being loaded — the server enforces it precisely with the real tokenizer.

The mode travels as a control token in the prompt (``<|mode:flash|>``), which
keeps it inside the chat template and out of a separate API field, so every
harness (OpenAI-compatible *and* Anthropic Messages) can express it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

MODE_FLASH = "flash"
MODE_THINK = "think"
MODE_BOOST = "boost"

MODE_CONTROL_OPEN = "<|mode:"
MODE_CONTROL_CLOSE = "|>"
THINK_OPEN = "<|think|>"
THINK_CLOSE = "</|think|>"

# Rough token estimate: ~4 characters per token for mixed Filipino/English.
CHARS_PER_TOKEN = 4


@dataclass(frozen=True)
class Mode:
    """A reasoning mode and its budgets."""

    name: str
    thinking: bool
    thinking_budget: int
    max_tool_rounds: int
    critique: bool = False

    def control_token(self) -> str:
        return f"{MODE_CONTROL_OPEN}{self.name}{MODE_CONTROL_CLOSE}"

    def allows_thinking(self) -> bool:
        return self.thinking

    def estimate_tokens(self, text: str) -> int:
        return max(0, len(text or "")) // CHARS_PER_TOKEN


FLASH = Mode(MODE_FLASH, thinking=False, thinking_budget=0, max_tool_rounds=4)
THINK = Mode(MODE_THINK, thinking=True, thinking_budget=512, max_tool_rounds=8)
BOOST = Mode(MODE_BOOST, thinking=True, thinking_budget=2048, max_tool_rounds=16, critique=True)

MODES: Dict[str, Mode] = {m.name: m for m in (FLASH, THINK, BOOST)}
DEFAULT_MODE = THINK


def mode_from_name(name: Optional[str]) -> Mode:
    """Look up a mode by name; unknown names fall back to the default."""
    if not name:
        return DEFAULT_MODE
    return MODES.get(str(name).strip().lower(), DEFAULT_MODE)


def mode_from_prompt(prompt: str) -> Mode:
    """Read the mode out of a prompt's control token."""
    match = re.search(re.escape(MODE_CONTROL_OPEN) + r"([a-z_]+)" + re.escape(MODE_CONTROL_CLOSE),
                      prompt or "", re.IGNORECASE)
    if not match:
        return DEFAULT_MODE
    return mode_from_name(match.group(1))


def strip_mode_control(prompt: str) -> str:
    """Remove the mode control token (it is policy, not content)."""
    return re.sub(re.escape(MODE_CONTROL_OPEN) + r"[a-z_]+" + re.escape(MODE_CONTROL_CLOSE),
                  "", prompt or "", flags=re.IGNORECASE)


def split_thinking(text: str) -> "tuple[str, str]":
    """Split a model output into (thinking, answer).

    A model that emits a thinking block when it should not (Flash) still
    parses: the caller decides what to do with the thinking part.
    """
    raw = text or ""
    start = raw.find(THINK_OPEN)
    if start < 0:
        return "", raw.strip()
    end = raw.find(THINK_CLOSE, start)
    if end < 0:
        # Unterminated block: treat the rest as thinking (the model was cut off).
        return raw[start + len(THINK_OPEN):].strip(), ""
    thinking = raw[start + len(THINK_OPEN):end].strip()
    answer = raw[end + len(THINK_CLOSE):].strip()
    return thinking, answer


def enforce_thinking_budget(text: str, mode: Mode) -> "tuple[str, str, bool]":
    """Trim an over-budget thinking block.

    Returns ``(text, thinking, truncated)``. In Flash mode any thinking block
    is removed entirely — "no thinking" is a contract of the mode, not a
    suggestion.
    """
    thinking, answer = split_thinking(text)
    if not mode.thinking:
        if thinking:
            return answer, "", True
        return text, thinking, False
    if mode.thinking_budget and mode.estimate_tokens(thinking) > mode.thinking_budget:
        keep = thinking[: mode.thinking_budget * CHARS_PER_TOKEN]
        trimmed = f"{THINK_OPEN}{keep}{THINK_CLOSE}\n{answer}".strip()
        return trimmed, keep, True
    return text, thinking, False


def mode_descriptions() -> List[str]:
    """One line per mode, for the system prompt."""
    return [
        f"- {m.name}: thinking={'yes' if m.thinking else 'no'}, "
        f"budget={m.thinking_budget} tokens, tool_rounds<={m.max_tool_rounds}"
        + (" + critique" if m.critique else "")
        for m in (FLASH, THINK, BOOST)
    ]
