"""The teacher license gate — **code**, not prose (spec 7 / audit F7).

The rule has always been written down (ADR 0002: block class-C teachers;
the research intel: the Llama naming clause). A written rule does not stop
a push; this module does. Every trajectory that carries teacher reasoning
passes through :func:`require_teacher` before it can enter the SFT set, so
a Llama-family output is structurally impossible in the training data
rather than forbidden on paper.

The allowlist is the families the user's NIM deployment offers and whose
licenses permit distilled outputs:

* **Gemma** — Gemma Terms of Use permit derivative models with distinct
  naming; Llama's clause is the counterexample, not Gemma's.
* **Qwen3** — Apache-2.0.
* **DeepSeek-R1** — MIT.
* **SEA-LION** — a SEA-language teacher, Apache-2.0 class.

Anything else is refused until an ADR adds it: an allowlist is safer than
a denylist because new providers default to *blocked*, not to *allowed*.
"""
from __future__ import annotations

import re
from typing import Dict, Tuple

#: family key -> (human license label, the reason it is allowed)
ALLOWED_FAMILIES: Dict[str, Tuple[str, str]] = {
    "gemma": ("Gemma Terms of Use", "derivative-model clause permits distillation"),
    "qwen": ("Apache-2.0", "license grants synthetic-data rights"),
    "deepseek": ("MIT", "license grants synthetic-data rights"),
    "sea-lion": ("Apache-2.0 class", "SEA-language teacher, open license"),
    # NVIDIA Nemotron Open Model License — Apache-style: commercial use,
    # derivative works and redistribution permitted with attribution, NVIDIA
    # claims no ownership of outputs, and the family is built for agentic
    # trajectories (NVIDIA distils its own post-training data from teachers).
    # Added by ADR 0008 after probing the NIM deployment: the Gemma ids are
    # not callable on this account, Nemotron is. Its supported languages are
    # English/Spanish/French/German/Italian/Japanese — NOT Filipino — so it
    # produces English traces; Filipino output data remains an open item.
    "nemotron": ("NVIDIA Nemotron Open Model License",
                 "Apache-style; derivative works and commercial use permitted"),
    # GLM-5.3-Flash: MIT on the HuggingFace model card (zai-org/GLM-5.3-Flash,
    # verified 2026-12-05), 320B total / 18B active, natively multimodal, and
    # it carries an explicit reasoning_effort control (low/high/max) -- which
    # is what makes it useful as a *teacher*: the thinking depth of the
    # distilled trace can be set per task rather than inherited from whatever
    # the model happens to default to. See ADR 0009.
    "glm": ("MIT", "model card license; distillation permitted"),
    # Data written **in this repository**, with no teacher model (the CoT
    # seed: ``kislap.train.cot_seed``). There is no model whose terms could
    # apply, so there is nothing to license — what the entry affects is
    # provenance: a trajectory that claims a teacher is persisted with that
    # name, and this name is the honest one for output no model produced.
    # It is NOT the same thing as ``scripted-offline``: that label marks a
    # stub model's output inside a pipeline test, and
    # ``sft_examples.validate`` refuses it from ever entering a training set.
    "authored": ("none (project-authored)",
                 "written in this repository; no model output to license"),
    # The offline stand-in for FACTORY PIPELINE TESTS only — it proves the
    # harness-to-SFT plumbing without network or credentials. It is NOT a
    # teacher. It is allowed through the *license* check so a factory run
    # needs no credentials; the matching *set* gate is in
    # ``sft_examples.validate`` (it refuses the label outright), and both
    # halves are required — this allowlist entry without that gate is a hole
    # through which scripted trajectories reach training data (audit track
    # 13, where exactly that was true).
    "scripted-offline": ("none (offline pipeline proof)",
                         "factory plumbing test only — never ship"),
}

#: Substrings that identify a refused family. The Llama clause is the
#: operative one ("outputs used to improve other models must carry the
#: Llama name"); unknown providers are refused by not being on the
#: allowlist at all.
DENIED_MARKERS = (
    "llama", "meta-llama",
    "gpt-4", "gpt-5", "o1", "o3",          # OpenAI ToS: no output training
    "claude",                                # Anthropic ToS: no output training
    "gemini",                                # Google ToS: no output training
)

_FORBIDDEN_RE = re.compile(
    "|".join(re.escape(marker) for marker in DENIED_MARKERS), re.IGNORECASE
)


class TeacherLicenseError(ValueError):
    """The named teacher is not licensed for distilled outputs."""


def teacher_allowed(name: str) -> Tuple[bool, str]:
    """``(ok, reason)`` for a teacher model id.

    The reason is safe to log: it names the family and the license, never
    the credential.
    """
    if not name or not name.strip():
        return False, "no teacher named — provenance is required, not optional"
    if _FORBIDDEN_RE.search(name):
        return False, (
            f"{name!r} belongs to a family whose terms forbid training on "
            "its outputs (or is unknown and unreviewed)")
    lowered = name.lower()
    for family, (license_label, why) in ALLOWED_FAMILIES.items():
        if family in lowered or family.replace("-", "") in lowered:
            return True, f"{family} ({license_label}: {why})"
    return False, (
        f"{name!r} is not on the allowlist "
        f"({', '.join(sorted(ALLOWED_FAMILIES))}) — add it by ADR first")


def require_teacher(name: str) -> str:
    """The license label for an allowed teacher, or raise.

    Every write path into the SFT set calls this: a trajectory's
    ``teacher`` field is checked, not trusted.
    """
    ok, reason = teacher_allowed(name)
    if not ok:
        raise TeacherLicenseError(reason)
    label = next(
        license_label
        for family, (license_label, _why) in ALLOWED_FAMILIES.items()
        if family in name.lower() or family.replace("-", "") in name.lower()
    )
    return label
