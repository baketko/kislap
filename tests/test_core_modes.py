"""Contract tests for the reasoning-mode policy (kislap.core.modes).

The spec's three modes are only real if they are *enforced*, not suggested.
These tests pin: the default is think-but-bounded, Flash never carries a
thinking block, Boost is allowed to think long, and an over-budget thinking
block is trimmed rather than passed through.
"""
import unittest

from kislap.core.modes import (
    BOOST,
    CHARS_PER_TOKEN,
    DEFAULT_MODE,
    FLASH,
    THINK,
    Mode,
    enforce_thinking_budget,
    mode_descriptions,
    mode_from_name,
    mode_from_prompt,
    split_thinking,
    strip_mode_control,
)


class TestModeTable(unittest.TestCase):
    def test_default_is_think(self):
        self.assertIs(DEFAULT_MODE, THINK)
        self.assertTrue(DEFAULT_MODE.thinking)
        self.assertLess(DEFAULT_MODE.thinking_budget, BOOST.thinking_budget)

    def test_flash_has_no_thinking(self):
        self.assertFalse(FLASH.thinking)
        self.assertEqual(FLASH.thinking_budget, 0)

    def test_boost_is_the_deepest(self):
        self.assertTrue(BOOST.thinking)
        self.assertTrue(BOOST.critique)
        self.assertGreater(BOOST.thinking_budget, THINK.thinking_budget)
        self.assertGreater(BOOST.max_tool_rounds, THINK.max_tool_rounds)

    def test_control_token_shape(self):
        self.assertEqual(THINK.control_token(), "<|mode:think|>")
        self.assertEqual(FLASH.control_token(), "<|mode:flash|>")

    def test_token_estimate(self):
        self.assertEqual(THINK.estimate_tokens("x" * 400), 100)


class TestModeLookup(unittest.TestCase):
    def test_by_name(self):
        self.assertIs(mode_from_name("flash"), FLASH)
        self.assertIs(mode_from_name("BOOST"), BOOST)
        self.assertIs(mode_from_name("  think "), THINK)

    def test_unknown_falls_back_to_default(self):
        self.assertIs(mode_from_name("turbo"), DEFAULT_MODE)
        self.assertIs(mode_from_name(None), DEFAULT_MODE)

    def test_from_prompt(self):
        self.assertIs(mode_from_prompt("<|mode:flash|> do it"), FLASH)
        self.assertIs(mode_from_prompt("no control here"), DEFAULT_MODE)

    def test_strip_control(self):
        self.assertEqual(strip_mode_control("<|mode:flash|> hi"), " hi")
        self.assertEqual(strip_mode_control("hi"), "hi")


class TestSplitThinking(unittest.TestCase):
    def test_normal_block(self):
        thinking, answer = split_thinking("<|think|>because</|think|>\nThe answer is 4")
        self.assertEqual(thinking, "because")
        self.assertEqual(answer, "The answer is 4")

    def test_no_block(self):
        thinking, answer = split_thinking("just an answer")
        self.assertEqual(thinking, "")
        self.assertEqual(answer, "just an answer")

    def test_unterminated_block_keeps_the_text(self):
        thinking, answer = split_thinking("<|think|>cut off mid thought")
        self.assertEqual(thinking, "cut off mid thought")
        self.assertEqual(answer, "")


class TestEnforceBudget(unittest.TestCase):
    def test_flash_removes_thinking(self):
        text = "<|think|>secret reasoning</|think|>\nAnswer"
        out, thinking, truncated = enforce_thinking_budget(text, FLASH)
        self.assertEqual(out, "Answer")
        self.assertEqual(thinking, "")
        self.assertTrue(truncated)
        self.assertNotIn("secret reasoning", out)

    def test_flash_leaves_a_plain_answer_alone(self):
        out, thinking, truncated = enforce_thinking_budget("Answer", FLASH)
        self.assertEqual(out, "Answer")
        self.assertEqual(thinking, "")
        self.assertFalse(truncated)

    def test_think_keeps_a_short_block(self):
        text = "<|think|>short</|think|>\nAnswer"
        out, thinking, truncated = enforce_thinking_budget(text, THINK)
        self.assertEqual(out, text)
        self.assertEqual(thinking, "short")
        self.assertFalse(truncated)

    def test_think_trims_an_over_budget_block(self):
        long = "w" * (THINK.thinking_budget * CHARS_PER_TOKEN + 100)
        text = f"<|think|>{long}</|think|>\nAnswer"
        out, thinking, truncated = enforce_thinking_budget(text, THINK)
        self.assertTrue(truncated)
        self.assertLessEqual(len(thinking), THINK.thinking_budget * CHARS_PER_TOKEN)
        self.assertIn("Answer", out)

    def test_boost_keeps_a_long_block(self):
        long = "w" * (THINK.thinking_budget * CHARS_PER_TOKEN + 100)
        text = f"<|think|>{long}</|think|>\nAnswer"
        out, _thinking, truncated = enforce_thinking_budget(text, BOOST)
        self.assertFalse(truncated)
        self.assertIn(long, out)


class TestDescriptions(unittest.TestCase):
    def test_one_line_per_mode(self):
        desc = mode_descriptions()
        self.assertEqual(len(desc), 3)
        for line in desc:
            self.assertNotIn("\n", line)
        self.assertTrue(any("flash" in d for d in desc))
        self.assertTrue(any("boost" in d for d in desc))


class TestCustomMode(unittest.TestCase):
    def test_a_custom_mode_is_usable_directly(self):
        m = Mode("turbo", thinking=True, thinking_budget=10, max_tool_rounds=1)
        self.assertEqual(m.control_token(), "<|mode:turbo|>")
        self.assertEqual(m.estimate_tokens("x" * 40), 10)

    def test_an_unregistered_name_falls_back_to_the_default(self):
        # Only the built-in modes are addressable by name; a custom Mode is
        # passed explicitly (LoopConfig(mode=...)).
        self.assertIs(mode_from_name("turbo"), DEFAULT_MODE)


if __name__ == "__main__":
    unittest.main()
