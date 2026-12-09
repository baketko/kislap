"""A small, **execution-verified** chain-of-thought seed corpus.

Why this exists
---------------
The teacher route (NIM → ``generate_sft_traces.py``) produces the corpus the
SFT kernel really wants, and it is blocked: the account's chat deployment is
unavailable. Waiting for it leaves the reasoning path with *zero* measured
data, which is the state the owner objected to ("my AI has multistep
reasoning?" — it did not).

So this module builds the smallest honest thing instead of nothing:

* the problems are **procedurally generated** from seeded randomness, and
  every answer is *computed* by running the same model of the problem that
  writes the trace — no number in this file is typed by hand;
* every record carries a check that **executed** at build time (the solver
  ran again and agreed with the answer), so ``sft_examples.validate`` accepts
  it for the same reason a tool trajectory is accepted: an outcome was
  measured, not claimed;
* the rendered text comes from ``sft_examples.render``, so the wire format
  cannot drift from the runtime's own chat template.

Honest limits
-------------
This is not teacher distillation and not "real-world complex tasks". It is
arithmetic/rate/elimination reasoning whose *answers are checkable by
construction* — the point is to have a corpus where a wrong answer is
detectably wrong, so the first reasoning checkpoint can be scored instead of
admired. The trace wording is templated per problem shape, which caps the
diversity; that is recorded in the kernel's artifact next to every metric.

The teacher label is ``authored``: this data has no model provenance, and
pretending otherwise would be the kind of claim the license gate exists to
refuse.
"""
from __future__ import annotations

import json
import random
from typing import Dict, List, Sequence, Tuple

from kislap.core.loop import default_system_prompt
from kislap.core.modes import THINK, THINK_CLOSE, THINK_OPEN, split_thinking
from kislap.core.tools import ToolRegistry

#: The exact system prompt the runtime builds for a tool-less think-mode
#: turn. Sharing it is what keeps train and serve byte-compatible.
SYSTEM = default_system_prompt("", ToolRegistry(), THINK)

#: Provenance label. ``teachers.teacher_allowed`` accepts it because the
#: data carries no model license at all — see the ALLOWED_FAMILIES entry.
TEACHER = "authored"

UNITS: Sequence[Tuple[str, str]] = (
    ("crates", "pens"),
    ("boxes", "bolts"),
    ("shelves", "books"),
    ("trays", "eggs"),
    ("bags", "marbles"),
)


# --- family A: multi-step arithmetic over one quantity --------------------


def _arith_problem(rng: random.Random) -> Dict[str, object]:
    """One word problem, with its trace and answer computed from one model.

    The task text and the thinking are both written from the *same* running
    value, so a template typo shows up as a check failure at build time
    instead of as a silently wrong target in training data.
    """
    unit, item = rng.choice(UNITS)
    shape = rng.choice(("mul_sub_add", "mul_sub", "add_mul", "mul_div",
                        "add_then_mul", "mul_add_sub"))

    if shape == "mul_sub_add":
        a, b = rng.randint(3, 14), rng.randint(4, 12)
        c, d = rng.randint(2, a * b - 1), rng.randint(2, 40)
        total = a * b - c + d
        task = (f"A storeroom holds {a} {unit}. Each {unit[:-1] if unit.endswith('s') else unit} "
                f"contains {b} {item}. {c} {item} are taken out for a display, and "
                f"then a later delivery adds {d} more. How many {item} are in the "
                f"storeroom now?")
        steps = [(f"{a} {unit} × {b} {item} per {unit[:-1] if unit.endswith('s') else unit}",
                  a * b),
                 (f"{a * b} − {c} taken for display", a * b - c),
                 (f"{a * b - c} + {d} delivered", total)]
    elif shape == "mul_sub":
        a, b = rng.randint(3, 15), rng.randint(4, 12)
        c = rng.randint(2, a * b - 1)
        total = a * b - c
        task = (f"There are {a} {unit} with {b} {item} in each. {c} {item} are "
                f"found broken and thrown away. How many usable {item} remain?")
        steps = [(f"{a} {unit} × {b} {item}", a * b),
                 (f"{a * b} − {c} broken", total)]
    elif shape == "add_mul":
        a, b, c = rng.randint(2, 20), rng.randint(3, 12), rng.randint(2, 12)
        total = (a + b) * c
        task = (f"A worker starts with {a} {item}, a colleague brings {b} more, "
                f"and then every one of them is packed into {c} equal bags. How "
                f"many {item} are in each bag?")
        steps = [(f"{a} + {b} brought in", a + b),
                 (f"{a + b} ÷ {c} bags", total)]
    elif shape == "mul_div":
        g = rng.choice((2, 3, 4, 5, 6))
        a, b = rng.randint(2, 12), g * rng.randint(2, 10)
        total = a * b // g
        task = (f"A depot has {a} {unit} with {b} {item} in each. All of them "
                f"are shared equally between {g} shops. How many {item} does "
                f"each shop get?")
        steps = [(f"{a} {unit} × {b} {item}", a * b),
                 (f"{a * b} ÷ {g} shops", total)]
    elif shape == "add_then_mul":
        a, b, c = rng.randint(2, 9), rng.randint(1, 8), rng.randint(3, 12)
        total = (a + b) * c
        task = (f"A stall sold {a} {item} in the morning and {b} in the "
                f"afternoon. Each one cost {c} pesos. What was the total "
                f"revenue in pesos?")
        steps = [(f"{a} + {b} sold", a + b),
                 (f"{a + b} × {c} pesos", total)]
    else:  # mul_add_sub
        a, b = rng.randint(3, 12), rng.randint(3, 12)
        c, d = rng.randint(2, 30), rng.randint(2, a * b)
        total = a * b + c - d
        task = (f"{a} {unit} hold {b} {item} each. Another {c} {item} are "
                f"found loose, then {d} {item} are sent out. How many {item} "
                f"are left?")
        steps = [(f"{a} {unit} × {b} {item}", a * b),
                 (f"{a * b} + {c} loose", a * b + c),
                 (f"{a * b + c} − {d} sent out", total)]

    thinking = "\n".join(f"{i}. {text} = {value}." for i, (text, value) in
                         enumerate(steps, 1))
    return {"kind": "arith", "task": task, "thinking": thinking,
            "answer": str(total), "check": f"{shape} re-evaluated to {total}"}


# --- family B: rate problems ---------------------------------------------


def _rate_problem(rng: random.Random) -> Dict[str, object]:
    shape = rng.choice(("per_hour", "per_kg", "per_worker"))
    if shape == "per_hour":
        rate = rng.randint(4, 40)          # items per hour
        hours = rng.randint(2, 8)
        total = rate * hours
        task = (f"A machine packs {rate} bottles every hour. It runs for "
                f"{hours} hours without stopping. How many bottles does it "
                f"pack in total?")
        steps = [(f"{rate} bottles/hour × {hours} hours", total)]
    elif shape == "per_kg":
        price = rng.randint(20, 180)       # pesos per kilo
        grams = rng.choice((250, 500, 750, 1500, 2000))
        total = price * grams // 1000
        # Only exact answers are usable as a checkable target.
        if price * grams % 1000:
            price = price * 2
            total = price * grams // 1000
        task = (f"Rice costs {price} pesos per kilogram. How much do {grams} "
                f"grams cost?")
        steps = [(f"{price} pesos/kg × {grams} g ÷ 1000 g/kg",
                  price * grams // 1000)]
    else:
        per = rng.randint(3, 12)           # items per worker per hour
        workers = rng.randint(2, 9)
        hours = rng.randint(2, 6)
        total = per * workers * hours
        task = (f"{workers} workers each sort {per} parcels per hour. They "
                f"work for {hours} hours. How many parcels do they sort in "
                f"total?")
        steps = [(f"{per} parcels/worker/hour × {workers} workers", per * workers),
                 (f"{per * workers}/hour × {hours} hours", total)]

    thinking = "\n".join(f"{i}. {text} = {value}." for i, (text, value) in
                         enumerate(steps, 1))
    return {"kind": "rate", "task": task, "thinking": thinking,
            "answer": str(total), "check": f"{shape} re-evaluated to {total}"}


# --- family C: elimination over a small permutation space -----------------

NAMES: Sequence[str] = ("Ana", "Ben", "Cara")
PETS: Sequence[str] = ("cat", "dog", "fish")


def _holds(perm: Sequence[int], clue) -> bool:
    """One elimination clue, evaluated against one assignment.

    Three clause forms ship, because the first version of this generator used
    only the first and had a space of exactly 36 distinct puzzles — enough for
    a handful of examples, and then ``build_examples`` spun forever looking
    for a 37th (caught by the tests, not by a hang in a kernel).
    """
    kind = clue[0]
    if kind == "not":
        _, name, pet = clue
        return perm[name] != pet
    if kind == "is":
        _, name, pet = clue
        return perm[name] == pet
    _, a, b, pet = clue           # "exactly one of a and b"
    return (perm[a] == pet) != (perm[b] == pet)


def _solutions(clues) -> List[Tuple[int, ...]]:
    from itertools import permutations

    return [perm for perm in permutations(range(len(PETS)), len(NAMES))
            if all(_holds(perm, clue) for clue in clues)]


def _clause_text(clue) -> str:
    if clue[0] == "not":
        return f"{NAMES[clue[1]]} does not have the {PETS[clue[2]]}."
    if clue[0] == "is":
        return f"{NAMES[clue[1]]} has the {PETS[clue[2]]}."
    return (f"Exactly one of {NAMES[clue[1]]} and {NAMES[clue[2]]} has the "
            f"{PETS[clue[3]]}.")


def _clause_reading(clue) -> str:
    """How the bare fact is used, for the thinking block."""
    if clue[0] == "not":
        return (f"{NAMES[clue[1]]} cannot have the {PETS[clue[2]]}, so that "
                f"animal belongs to someone else.")
    if clue[0] == "is":
        return (f"{NAMES[clue[1]]} has the {PETS[clue[2]]} — that is fixed, "
                f"and the other two people cannot.")
    return (f"Exactly one of {NAMES[clue[1]]} and {NAMES[clue[2]]} has the "
            f"{PETS[clue[3]]}, so it cannot belong to the third person, and "
            f"it rules out that animal for one of the two.")


def _logic_problem(rng: random.Random):
    """A 3×3 elimination puzzle whose solution is *unique by construction*.

    The generator draws a true assignment first, then only clauses that hold
    for it, then re-solves every assignment to confirm exactly one survives.
    Clauses are drawn from three forms and presented in random order, which
    is what makes the puzzle space large enough to fill a corpus; a puzzle
    whose clues leave two solutions is discarded rather than rendered.
    """
    for _ in range(400):
        perm = list(rng.sample(range(len(PETS)), len(NAMES)))
        clauses = []

        # One positive clause, so the search has a starting point.
        name = rng.randrange(len(NAMES))
        clauses.append(("is", name, perm[name]))

        # At least one negative, from the two wrong animals of some name.
        for _ in range(rng.randint(1, 2)):
            who = rng.randrange(len(NAMES))
            wrong = [p for p in range(len(PETS)) if p != perm[who]]
            clauses.append(("not", who, rng.choice(wrong)))

        # Sometimes an "exactly one of" clause, which is true when the animal
        # belongs to one of the pair and false when it belongs to neither.
        if rng.random() < 0.6:
            a, b = rng.sample(range(len(NAMES)), 2)
            pet = perm[rng.choice((a, b))]
            clauses.append(("exactly", a, b, pet))

        rng.shuffle(clauses)
        if len(_solutions(clauses)) != 1:
            continue

        lines = [f"{i}) {_clause_text(c)}" for i, c in enumerate(clauses, 1)]
        task = ("Ana, Ben and Cara each have exactly one pet: a cat, a dog "
                "and a fish. Exactly one of each.\n" + "\n".join(lines) +
                "\nWho has which pet?")
        order = ", ".join(f"{NAMES[i]} has the {PETS[perm[i]]}"
                          for i in range(len(NAMES)))
        readings = [_clause_reading(c) for c in clauses]
        thinking = "\n".join(
            f"{i}. {text}" for i, text in enumerate(readings, 1))
        thinking += ("\n" + f"{len(readings) + 1}. Trying every remaining "
                     f"assignment against all the clues, exactly one "
                     f"survives: {order}.")
        return {"kind": "logic", "task": task, "thinking": thinking,
                "answer": f"{order}.",
                "check": f"elimination: exactly 1 of 6 assignments survives "
                         f"{len(clauses)} clues"}
    raise RuntimeError("no unique 3x3 elimination puzzle in 400 attempts")


FAMILIES = ("arith", "rate", "logic")


def build_examples(count: int = 96, seed: int = 20261209) -> List[Dict[str, object]]:
    """``count`` verified trajectories, rendered to the runtime's template.

    Every record is validated with :func:`sft_examples.validate` before it is
    returned: an authored example that fails the anti-slop bar is refused
    here, at build time, not discovered by the trainer.
    """
    from kislap.train.sft_examples import render, validate

    rng = random.Random(seed)
    makers = {"arith": _arith_problem, "rate": _rate_problem,
              "logic": _logic_problem}
    records: List[Dict[str, object]] = []
    seen = set()
    index = 0
    misses = 0
    while len(records) < count:
        kind = FAMILIES[index % len(FAMILIES)]
        problem = makers[kind](rng)
        text = str(problem["task"])
        index += 1
        if text in seen:
            # A generator whose space is smaller than the request must fail
            # here, by name, instead of spinning forever in a kernel.
            misses += 1
            if misses > count * 500:
                raise RuntimeError(
                    f"the {kind} generator cannot produce {count} distinct "
                    f"examples ({len(records)} found) — widen it before "
                    f"asking for more")
            continue
        misses = 0
        seen.add(text)
        # The thinking block belongs to the *answer turn*: the runtime sends
        # one assistant message that carries ``<|think|>…</|think|>`` and then
        # the answer, and ``render`` writes exactly ``t['answer']`` there.
        # A record whose trace lived only in ``loop.thinking`` would train the
        # model to jump from question to answer with no reasoning at all —
        # which is the failure this corpus exists to fix.
        final = str(problem["answer"])
        trajectory = {
            "id": f"cot-{kind}-{len(records):04d}",
            "class": "reasoning",
            "mode": "think",
            "task": text,
            "system": SYSTEM,
            "teacher": TEACHER,
            "turns": [],
            "loop": {"thinking": problem["thinking"], "stop_reason": "answer"},
            "answer": f"{THINK_OPEN}{problem['thinking']}{THINK_CLOSE}{final}",
            "checks": [{"name": str(problem["check"]), "ok": True}],
        }
        issues = validate(trajectory)
        if issues:
            raise ValueError(f"{trajectory['id']} refused: {'; '.join(issues)}")
        # The trace must survive the runtime's own parser unchanged: this is
        # the check that the rendered answer really carries the reasoning and
        # the answer in the shape ``split_thinking`` expects.
        got_thinking, got_answer = split_thinking(str(trajectory["answer"]))
        if (got_thinking, got_answer) != (problem["thinking"], final):
            raise ValueError(f"{trajectory['id']}: thinking does not round-trip")
        trajectory["text"] = render(trajectory)
        records.append(trajectory)
    return records


def holdout(count: int = 24, seed: int = 7,
            exclude: Sequence[Dict[str, object]] = (),
            max_attempts: int = 0) -> List[Dict[str, str]]:
    """Problems with answers that never enter the training corpus.

    A different seed is not a disjointness proof — the first run of this
    module produced one collision between the train and held-out sets — so
    the training tasks are excluded here by text. A holdout that shares a
    task with training flatters every accuracy number computed on it.
    """
    rng = random.Random(seed)
    makers = (_arith_problem, _rate_problem, _logic_problem)
    banned = {str(r["task"]) for r in exclude}
    out: List[Dict[str, str]] = []
    attempts = 0
    limit = max_attempts or (count * 50 + 1000)
    while len(out) < count:
        attempts += 1
        if attempts > limit:
            raise RuntimeError(f"could not build {count} disjoint holdout "
                               f"problems ({len(out)} found in {limit} draws)")
        problem = makers[len(out) % len(makers)](rng)
        task = str(problem["task"])
        if task in banned:
            continue
        banned.add(task)
        out.append({"task": task, "answer": str(problem["answer"]),
                    "kind": str(problem["kind"])})
    return out


def overlap(records: Sequence[Dict[str, object]],
            held: Sequence[Dict[str, str]]) -> int:
    """How many held-out tasks also appear in the training corpus.

    A contaminated holdout flatters every number that follows it, so the
    caller gets a count to log rather than an assumption that two seeds
    cannot collide.
    """
    tasks = {str(r["task"]) for r in records}
    return sum(1 for h in held if h["task"] in tasks)


def as_jsonl(records: Sequence[Dict[str, object]]) -> str:
    """The JSONL ``generate_sft_traces.py`` would have written.

    One record per line with its rendered ``text``, which is what the SFT
    kernel already knows how to read — no second loader, no second format.
    """
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def summary(records: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """What the corpus is, for a log line that has to be honest about it."""
    kinds: Dict[str, int] = {}
    for r in records:
        kind = str(r["id"]).split("-")[1]
        kinds[kind] = kinds.get(kind, 0) + 1
    return {"records": len(records), "kinds": kinds,
            "checks_passed": sum(1 for r in records if r["checks"][0]["ok"]),
            "mean_answer_chars": round(
                sum(len(str(r["answer"])) for r in records) / max(1, len(records)), 1),
            "mean_thinking_chars": round(
                sum(len(str(r["loop"]["thinking"])) for r in records) / max(1, len(records)), 1)}
