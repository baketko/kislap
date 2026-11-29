"""Contract tests for self-correction (kislap.core.selfcorrect).

The ladder is bounded and the escalation is honest, and that is what the
tests pin:

* the failure feedback is actually shown to the model on the retry;
* the number of attempts is capped;
* a critique that cannot be parsed is a **fail**, never a pass;
* when the attempts do not succeed, the answer says so — it does not
  return the last attempt as if it were good.
"""
import unittest

from kislap.core.selfcorrect import (
    CorrectionAttempt,
    correct,
    critique,
    escalation,
    parse_critique,
    self_check,
)


class ScriptedModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.seen = []

    def __call__(self, messages):
        self.seen.append([dict(m) for m in messages])
        if not self.responses:
            return "no more responses"
        return self.responses.pop(0)


class TestCritiqueParsing(unittest.TestCase):
    def test_a_clean_json_verdict(self):
        c = parse_critique('{"verdict": "ok", "reason": "fine"}')
        self.assertTrue(c.ok)
        self.assertEqual(c.reason, "fine")

    def test_json_inside_prose(self):
        c = parse_critique('Here you go: {"verdict": "needs_work", "suggestion": "add evidence"}')
        self.assertFalse(c.ok)
        self.assertEqual(c.suggestion, "add evidence")

    def test_unparseable_is_a_fail(self):
        c = parse_critique("I cannot say")
        self.assertFalse(c.ok)
        self.assertIn("could not be parsed", c.reason)

    def test_an_unknown_verdict_is_a_fail(self):
        c = parse_critique('{"verdict": "great"}')
        self.assertFalse(c.ok)

    def test_empty_is_a_fail(self):
        self.assertFalse(parse_critique("").ok)


class TestCritique(unittest.TestCase):
    def test_the_criteria_are_shown_to_the_critic(self):
        model = ScriptedModel(['{"verdict": "ok"}'])
        critique("the answer", "must cite a source", model)
        content = " ".join(m["content"] for m in model.seen[0])
        self.assertIn("must cite a source", content)
        self.assertIn("the answer", content)

    def test_a_crashing_critic_is_a_fail_not_a_crash(self):
        def broken(_messages):
            raise RuntimeError("critic down")

        c = critique("a", "b", broken)
        self.assertFalse(c.ok)
        self.assertIn("critic down", c.reason)


class TestCorrect(unittest.TestCase):
    def test_a_first_attempt_answers_the_task(self):
        model = ScriptedModel(["first answer"])
        result = correct("the task", model)
        self.assertEqual(result.answer, "first answer")
        self.assertEqual(result.attempt_count, 1)
        self.assertFalse(result.escalated)

    def test_a_retry_shows_the_feedback(self):
        model = ScriptedModel(["bad answer", "good answer"])
        result = correct("the task", model, feedback="the test failed: expected 4",
                         initial_answer="even worse", max_retries=1)
        self.assertEqual(result.answer, "good answer")
        retry_prompt = " ".join(m["content"] for m in model.seen[1])
        self.assertIn("the test failed", retry_prompt)
        self.assertIn("even worse", retry_prompt)

    def test_attempts_are_capped(self):
        model = ScriptedModel(["a", "b", "c", "d"])
        result = correct("t", model, feedback="still wrong", initial_answer="x",
                         max_retries=1, criteria="must be right", critic=ScriptedModel(
                             ['{"verdict": "needs_work"}'] * 5))
        self.assertLessEqual(result.attempt_count, 3)
        self.assertTrue(result.escalated)

    def test_a_passing_critique_stops_the_ladder(self):
        critic = ScriptedModel(['{"verdict": "ok", "reason": "looks right"}'])
        model = ScriptedModel(["answer"])
        result = correct("t", model, criteria="must be right", critic=critic)
        self.assertEqual(result.answer, "answer")
        self.assertFalse(result.escalated)
        self.assertTrue(result.critique.ok)

    def test_escalation_is_explicit(self):
        critic = ScriptedModel(['{"verdict": "needs_work", "reason": "no evidence"}'] * 5)
        model = ScriptedModel(["a", "b"])
        result = correct("t", model, feedback="wrong", initial_answer="x",
                         max_retries=1, criteria="c", critic=critic,
                         needed="a passing test")
        self.assertTrue(result.escalated)
        self.assertIn("could not verify", result.answer)
        self.assertIn("a passing test", result.answer)

    def test_a_crashing_model_escalates(self):
        def broken(_messages):
            raise RuntimeError("model down")

        result = correct("t", broken)
        self.assertTrue(result.escalated)
        self.assertIn("could not verify", result.answer)
        self.assertIn("model down", result.escalation_reason)


class TestSelfCheck(unittest.TestCase):
    def test_a_passing_check_finishes(self):
        model = ScriptedModel(["the answer"])
        result = self_check("t", model, check=lambda a: "answer" in a)
        self.assertEqual(result.answer, "the answer")
        self.assertFalse(result.escalated)

    def test_a_failing_check_triggers_a_retry(self):
        model = ScriptedModel(["wrong", "right"])
        result = self_check("t", model, check=lambda a: a == "right", max_retries=1)
        self.assertEqual(result.answer, "right")
        self.assertEqual(result.attempt_count, 2)

    def test_a_check_that_never_passes_escalates(self):
        model = ScriptedModel(["a", "b", "c"])
        result = self_check("t", model, check=lambda a: False, max_retries=2)
        self.assertTrue(result.escalated)
        self.assertIn("could not verify", result.answer)

    def test_a_crashing_check_is_not_a_pass(self):
        def broken(_answer):
            raise RuntimeError("check exploded")

        model = ScriptedModel(["a"])
        result = self_check("t", model, check=broken, max_retries=0)
        self.assertTrue(result.escalated)


class TestEscalation(unittest.TestCase):
    def test_the_attempts_are_summarized(self):
        text = escalation("nothing worked", [CorrectionAttempt("a", "failed once", 1)])
        self.assertIn("nothing worked", text)
        self.assertIn("failed once", text)


if __name__ == "__main__":
    unittest.main()
