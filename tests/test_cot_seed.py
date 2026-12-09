"""Tests for the authored CoT seed and its grader.

Two things are easy to fake here, so both are checked the hard way:

1. **The generated answer.** It is not trusted because the module says so.
   Every arithmetic record is re-evaluated from the *rendered steps*, and
   every logic record's uniqueness is re-derived by brute force over all six
   assignments in this file's own code.
2. **The grader's arithmetic.** ``summarize`` must never turn a truncated
   answer into a wrong answer, because that would report a length problem as
   a reasoning problem.
"""
import itertools
import re
import unittest

from kislap.train import cot_seed, reason_eval
from kislap.train.sft_examples import validate


def _eval_step(lhs: str):
    """Evaluate a generated step's left-hand side, without trusting eval.

    The step text is written for a reader ("8 shelves × 9 books"), so the
    unit words are dropped first: what is left must be arithmetic and
    nothing else.
    """
    expr = re.sub(r"[A-Za-z]+", " ", lhs)
    expr = (expr.replace(",", " ").replace("×", "*").replace("÷", "//")
            .replace("−", "-"))
    # Only digits, operators and spaces may appear; anything else is a bug
    # in the template, not something to feed to Python.
    if not re.fullmatch(r"[0-9+\-*/() ]+", expr):
        return None
    try:
        return eval(expr, {"__builtins__": {}}, {})  # noqa: S307 — digits only
    except SyntaxError:
        return None


class TestSeedIsVerified(unittest.TestCase):
    def setUp(self):
        self.records = cot_seed.build_examples(27)[:9]

    def test_every_record_validates(self):
        for record in cot_seed.build_examples(12):
            self.assertEqual(validate(record), [], record["id"])

    def test_the_teacher_label_is_the_honest_one(self):
        for record in cot_seed.build_examples(6):
            self.assertEqual(record["teacher"], "authored")

    def test_the_rendered_text_carries_the_trace(self):
        for record in cot_seed.build_examples(6):
            self.assertIn("<|think|>", record["text"])
            self.assertIn("</|think|>", record["text"])
            # The trace must precede the final answer inside the assistant
            # turn, which is the order the runtime's own parser expects.
            tail = record["text"].split("<|assistant|>", 1)[1]
            final = str(record["answer"]).rsplit("</|think|>", 1)[-1]
            # ``rindex`` because the final number can legitimately appear
            # inside the trace too ("91 − 37 = 54"); the *last* occurrence is
            # the answer the runtime reads.
            self.assertLess(tail.rindex("</|think|>"), tail.rindex(final))

    def test_records_are_unique(self):
        records = cot_seed.build_examples(30)
        tasks = [r["task"] for r in records]
        self.assertEqual(len(tasks), len(set(tasks)))

    def test_generation_is_deterministic(self):
        first = cot_seed.build_examples(8, seed=99)
        second = cot_seed.build_examples(8, seed=99)
        self.assertEqual([r["text"] for r in first], [r["text"] for r in second])

    def test_arithmetic_answers_recompute_from_the_rendered_steps(self):
        checked = 0
        for record in cot_seed.build_examples(18):
            if record["id"].split("-")[1] != "arith":
                continue
            lines = [line for line in record["loop"]["thinking"].splitlines()
                     if line.strip()]
            values = []
            for line in lines:
                match = re.match(r"\s*\d+\.\s*(.+?)\s*=\s*(-?\d+)\.?\s*$", line)
                self.assertIsNotNone(match, f"unparsable step: {line!r}")
                lhs, claimed = match.group(1), int(match.group(2))
                computed = _eval_step(lhs)
                self.assertIsNotNone(computed, f"non-numeric step: {lhs!r}")
                self.assertEqual(computed, claimed, f"step arithmetic: {lhs}")
                values.append(claimed)
            self.assertEqual(values[-1],
                             reason_eval.numbers(record["answer"])[-1],
                             record["id"])
            checked += 1
        self.assertGreaterEqual(checked, 3)

    def test_logic_puzzles_have_exactly_one_solution(self):
        names = cot_seed.NAMES
        pets = cot_seed.PETS
        checked = 0
        for record in cot_seed.build_examples(18):
            if record["id"].split("-")[1] != "logic":
                continue
            clues = []
            for line in record["task"].splitlines():
                if not re.match(r"\s*\d+\)", line):
                    continue  # the prose preamble, not a clue
                match = re.match(r"\s*\d+\)\s*(\w+)\s+(does not have|has)\s+the\s+(\w+)\.?$",
                                 line)
                if match:
                    who, verb, pet = match.groups()
                    clues.append(("is" if verb == "has" else "not",
                                  names.index(who), pets.index(pet)))
                    continue
                match = re.match(
                    r"\s*\d+\)\s*Exactly one of (\w+) and (\w+) has the (\w+)\.?$",
                    line)
                self.assertIsNotNone(match, f"unparsable clue: {line!r}")
                a, b, pet = match.groups()
                clues.append(("exactly", names.index(a), names.index(b),
                              pets.index(pet)))

            def holds(perm, clue):
                if clue[0] == "not":
                    return perm[clue[1]] != clue[2]
                if clue[0] == "is":
                    return perm[clue[1]] == clue[2]
                return (perm[clue[1]] == clue[3]) != (perm[clue[2]] == clue[3])

            survivors = [perm
                         for perm in itertools.permutations(range(len(pets)), len(names))
                         if all(holds(perm, clue) for clue in clues)]
            self.assertEqual(len(survivors), 1, f"{record['id']} is ambiguous")
            expected = ", ".join(f"{names[i]} has the {pets[survivors[0][i]]}"
                                 for i in range(len(names)))
            self.assertIn(expected, record["answer"])
            checked += 1
        self.assertGreaterEqual(checked, 3)


class TestHoldoutIsDisjoint(unittest.TestCase):
    def test_no_training_task_leaks_into_the_holdout(self):
        records = cot_seed.build_examples(40)
        held = cot_seed.holdout(12, seed=7, exclude=records)
        self.assertEqual(cot_seed.overlap(records, held), 0)
        self.assertEqual(len({h["task"] for h in held}), len(held))

    def test_a_starved_holdout_gives_up_instead_of_spinning(self):
        # A silent short holdout would shrink the denominator of every
        # accuracy number without anybody noticing, and an unbounded retry
        # would hang a kernel. The guard is exercised with a small budget so
        # the test does not have to burn the whole space to prove it fires.
        with self.assertRaises(RuntimeError):
            cot_seed.holdout(50, seed=1, max_attempts=5)


class TestGrader(unittest.TestCase):
    def test_a_right_number_is_correct(self):
        row = reason_eval.score("arith", "54", "The total is 54.")
        self.assertTrue(row["ok"])
        self.assertEqual(row["status"], "correct")

    def test_a_wrong_number_is_wrong(self):
        row = reason_eval.score("arith", "54", "The total is 53.")
        self.assertFalse(row["ok"])
        self.assertEqual(row["status"], "wrong")

    def test_thinking_is_stripped_before_grading(self):
        row = reason_eval.score("rate", "120", "<|think|>1. 40 × 3 = 120.</|think|>120")
        self.assertEqual(row["status"], "correct")
        self.assertEqual(row["answer"], "120")

    def test_an_unterminated_block_is_not_an_answer(self):
        row = reason_eval.score("arith", "54", "<|think|>1. 8 × 9 = 72.")
        self.assertEqual(row["status"], "no_answer")
        self.assertFalse(row["ok"])

    def test_words_instead_of_a_number_are_a_parse_failure(self):
        row = reason_eval.score("arith", "54", "fifty-four")
        self.assertEqual(row["status"], "no_number")

    def test_thousands_separators_do_not_break_the_reader(self):
        self.assertEqual(reason_eval.numbers("1,350,000 pesos"), [1350000])

    def test_logic_all_three_assignments_is_correct(self):
        answer = "Ana has the dog, Ben has the cat, Cara has the fish."
        row = reason_eval.score("logic", answer,
                                "<|think|>1. Ana cannot have the cat.</|think|>"
                                "Ana has the dog, Ben has the cat, Cara has the fish")
        self.assertEqual(row["status"], "correct")

    def test_logic_with_one_person_missing_is_incomplete(self):
        expected = "Ana has the dog, Ben has the cat, Cara has the fish."
        row = reason_eval.score("logic", expected, "Ana has the dog and Ben has the cat")
        self.assertEqual(row["status"], "incomplete")
        self.assertEqual(row["missing"], ["Cara"])
        self.assertFalse(row["ok"])

    def test_logic_with_a_wrong_pet_is_wrong(self):
        expected = "Ana has the dog, Ben has the cat, Cara has the fish."
        row = reason_eval.score("logic", expected,
                                "Ana has the dog, Ben has the fish, Cara has the cat")
        self.assertEqual(row["status"], "wrong")

    def test_a_crash_is_not_a_wrong_answer(self):
        def boom(_case):
            raise RuntimeError("CUDA out of memory")

        rows = reason_eval.run([{"kind": "arith", "task": "x", "answer": "1"}], boom)
        self.assertEqual(rows[0]["status"], "error")
        self.assertEqual(rows[0]["error"], "RuntimeError")

    def test_summary_keeps_formatting_out_of_the_accuracy(self):
        def generate(case):
            return {"a": "1", "b": "2", "c": "<|think|>cut off"}[case["task"]]

        cases = [{"kind": "arith", "task": t, "answer": "1"} for t in "abc"]
        summary = reason_eval.summarize(reason_eval.run(cases, generate))
        self.assertEqual(summary["statuses"]["correct"], 1)
        self.assertEqual(summary["statuses"]["wrong"], 1)
        self.assertEqual(summary["statuses"]["no_answer"], 1)
        self.assertEqual(summary["problems"], 3)
        self.assertEqual(summary["answered"], 2)
        self.assertAlmostEqual(summary["accuracy"], 1 / 3, places=4)
        self.assertAlmostEqual(summary["accuracy_answered"], 1 / 2, places=4)

    def test_mean_steps_counts_the_trace_shape(self):
        cases = [{"kind": "arith", "task": "x", "answer": "1"}]
        rows = reason_eval.run(cases, lambda _c: "<|think|>1. a\n2. b</|think|>1")
        self.assertEqual(rows[0]["steps"], 2)
        self.assertEqual(reason_eval.summarize(rows)["mean_steps"], 2.0)


class TestInteractiveGuards(unittest.TestCase):
    def test_the_offline_stand_in_is_still_refused(self):
        record = cot_seed.build_examples(1)[0]
        record["teacher"] = "scripted-offline"
        self.assertTrue(validate(record))

    def test_an_unchecked_record_is_still_refused(self):
        record = cot_seed.build_examples(1)[0]
        record["checks"] = [{"name": "nothing ran", "ok": False}]
        self.assertTrue(validate(record))


if __name__ == "__main__":
    unittest.main()
