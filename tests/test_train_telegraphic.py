"""The telegraphic compressor: shorter, or it did not compress.

A frontier teacher writes 2,000-token think blocks for one-line fixes.
Distilling that verbatim teaches a 500M student to ramble, and on a phone
those tokens are latency and RAM on every turn. The compressor re-labels the
teacher's prose as four checkpoints -- and if it cannot, it says so.
"""
import unittest

from kislap.train.telegraphic import (
    PHASES, compress_thinking, compress_trace,
)


class TestLabelledInput(unittest.TestCase):
    """A teacher that already uses labels."""

    LABELLED = (
        "goal: fix the parsePort validation.\n"
        "state: parsePort currently returns Number(raw) with no checks.\n"
        "plan: grep for parsePort; read the file; add an integer and range "
        "check; run the tests.\n"
        "risk: existing callers may rely on the current behaviour; empty "
        "strings and floats are the edge cases."
    )

    def test_all_four_phases_are_found(self):
        result = compress_thinking(self.LABELLED)
        self.assertEqual(sorted(result.phases), sorted(PHASES))

    def test_the_label_itself_is_not_re_emitted(self):
        # A phase slice that still contains "goal:" was re-rendering the
        # label -- the marker skip was a startswith at the sentence boundary
        # while _find_phase returns an index anywhere at or after it.
        result = compress_thinking(self.LABELLED)
        for phase in PHASES:
            if phase in result.phases:
                self.assertNotIn(f"{phase}:", result.phases[phase])

    def test_already_telegraphic_text_is_left_alone(self):
        # Compression means shorter. If the "compressed" form is not shorter,
        # the honest answer is to keep the source and say so.
        result = compress_thinking(self.LABELLED)
        self.assertFalse(result.compressed)
        self.assertEqual(result.text, self.LABELLED)


class TestProseInput(unittest.TestCase):
    """A teacher that writes prose, with cues at sentence boundaries."""

    PROSE = (
        "Well, let me think. The user wants parsePort fixed.\n"
        "My goal here is to make it validate input.\n"
        "The state right now is that I have not read the file.\n"
        "My plan is to grep, read, edit, then run tests.\n"
        "One risk is existing callers expecting the old behaviour."
    )

    def test_sentence_cues_are_recognised(self):
        result = compress_thinking(self.PROSE)
        self.assertTrue(result.compressed)
        self.assertEqual(sorted(result.phases), sorted(PHASES))

    def test_it_is_shorter_than_the_source(self):
        result = compress_thinking(self.PROSE)
        self.assertLess(len(result.text), len(self.PROSE))
        self.assertGreater(result.dropped_chars, 0)

    def test_no_phase_is_invented(self):
        # A source with only a goal must not gain a plan or a risk.
        only_goal = "My goal here is to fix the bug."
        result = compress_thinking(only_goal)
        self.assertEqual(list(result.phases), ["goal"])
        self.assertEqual(result.text, only_goal)  # nothing to compress away


class TestMidSentenceFalsePositives(unittest.TestCase):
    """The bug that made the first version useless."""

    def test_a_bare_word_inside_a_sentence_is_not_a_boundary(self):
        # "next" and "context" as bare substrings matched mid-sentence, so a
        # phase boundary landed inside a sentence and the slices overlapped.
        # With only one real phase (goal) there is nothing to compress, so the
        # source is kept verbatim -- which is the honest answer, and the reason
        # the assertion is about the phases, not the text.
        text = ("I need to look at this in context first. "
                "The next step is unclear. "
                "My goal here is to fix it.")
        result = compress_thinking(text)
        self.assertEqual(list(result.phases), ["goal"])
        self.assertNotIn("next step is unclear", result.phases["goal"])

    def test_longest_cue_wins_at_one_offset(self):
        # "i should first" and "i should" both match at the same offset; the
        # shorter one used to win, so two phases claimed one start. The state
        # cue is a different sentence, so it must survive as its own phase.
        text = ("I should first search for the symbol. "
                "The state right now is unknown.")
        result = compress_thinking(text)
        self.assertIn("state", result.phases)
        self.assertNotIn("I should first search", result.phases["state"])


class TestEmptyAndDegenerate(unittest.TestCase):
    def test_empty_input(self):
        result = compress_thinking("")
        self.assertFalse(result.compressed)
        self.assertEqual(result.text, "")

    def test_whitespace_only(self):
        result = compress_thinking("   \n  ")
        self.assertFalse(result.compressed)

    def test_no_structure_at_all_is_kept_verbatim(self):
        text = "just some words with no structure whatsoever"
        result = compress_thinking(text)
        self.assertFalse(result.compressed)
        self.assertEqual(result.text, text)


class TestCompressTrace(unittest.TestCase):
    def test_only_assistant_thinking_is_touched(self):
        turns = [
            {"role": "user", "content": "hi"},
            # Prose with cues, not labels: a labelled block is already
            # telegraphic and is correctly left alone.
            {"role": "assistant",
             "thinking": "Well, the user wants x done. My goal here is to do it. "
             "The state right now is that nothing is read. My plan is to read, "
             "then edit. One risk is that callers break.",
             "content": "answer"},
            {"role": "tool", "content": "result"},
        ]
        out = compress_trace(turns)
        self.assertEqual(out[0], turns[0])
        self.assertEqual(out[2], turns[2])
        self.assertTrue(out[1].get("thinking_compressed"))
        self.assertIn("goal:", out[1]["thinking"])

    def test_the_original_turn_is_not_mutated(self):
        turns = [{"role": "assistant", "thinking": "My goal here is x."}]
        compress_trace(turns)
        self.assertNotIn("thinking_compressed", turns[0])

    def test_a_turn_without_thinking_passes_through(self):
        turns = [{"role": "assistant", "content": "no thinking here"}]
        out = compress_trace(turns)
        self.assertEqual(out, turns)


if __name__ == "__main__":
    unittest.main()