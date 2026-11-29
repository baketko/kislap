"""Contract tests for the output-language policy (kislap.core.langpolicy).

The policy has two halves and they are deliberately different:

* **input** may be Taglish — it is classified, never blocked;
* **output** must be Filipino or English — a sentence that mixes them is
  flagged, not silently rewritten.

The tests pin the sentence-level rule, the exclusions (code, URLs, paths),
and the fact that an ambiguous word ("okay") never decides a verdict.
"""
import unittest

from kislap.core.langpolicy import (
    EMPTY,
    FLAGGED,
    IN_EN,
    IN_FIL,
    IN_TAGLISH,
    OK,
    check_output_language,
    choose_output_language,
    classify_input,
    classify_output,
    classify_sentence,
    flagged_summary,
    language_hint,
    language_policy_prompt,
    marker_counts,
    output_language_check,
    policy_summary,
    split_sentences,
    strip_non_prose,
)


class TestClassifySentence(unittest.TestCase):
    def test_a_pure_filipino_sentence(self):
        v = classify_sentence("Mahal kita at kumusta ka na?")
        self.assertEqual(v.language, IN_FIL)
        self.assertFalse(v.mixed)

    def test_a_pure_english_sentence(self):
        v = classify_sentence("How are you doing today?")
        self.assertEqual(v.language, IN_EN)
        self.assertFalse(v.mixed)

    def test_a_taglish_sentence_is_mixed(self):
        v = classify_sentence("Magandang umaga, how are you?")
        self.assertEqual(v.language, IN_TAGLISH)
        self.assertTrue(v.mixed)

    def test_one_english_word_alone_does_not_flag(self):
        # A single loanword in a Filipino sentence is not Taglish.
        v = classify_sentence("Ang ganda ng pagkain, ang sarap!")
        self.assertFalse(v.mixed)

    def test_ambiguous_words_never_decide(self):
        # "okay" exists in both languages: it cannot be evidence.
        self.assertEqual(marker_counts("Okay."), (0, 0))
        # ...and the Filipino words around it still count.
        self.assertEqual(marker_counts("Okay lang ito."), (2, 0))

    def test_a_sentence_with_no_markers_is_undecided(self):
        v = classify_sentence("HTTPServer")
        self.assertFalse(v.mixed)
        self.assertEqual(v.language, "empty")


class TestClassifyOutput(unittest.TestCase):
    def test_a_whole_filipino_answer_is_ok(self):
        verdict = classify_output(
            "Kumusta ka? Mabuti naman ako. Salamat sa pagtatanong.")
        self.assertEqual(verdict.status, OK)
        self.assertEqual(verdict.language, IN_FIL)

    def test_a_whole_english_answer_is_ok(self):
        verdict = classify_output("I am fine. Thank you for asking.")
        self.assertEqual(verdict.status, OK)
        self.assertEqual(verdict.language, IN_EN)

    def test_a_taglish_sentence_flags_the_output(self):
        verdict = classify_output("Magandang umaga, how are you?")
        self.assertEqual(verdict.status, FLAGGED)
        self.assertEqual(verdict.language, IN_TAGLISH)
        self.assertEqual(len(verdict.flagged_sentences), 1)

    def test_a_filipino_paragraph_and_an_english_paragraph_are_ok(self):
        # Sentence-level purity: separate sentences are allowed.
        verdict = classify_output(
            "Kumusta ka? I am fine, thank you.")
        self.assertEqual(verdict.status, OK)
        self.assertEqual(verdict.language, "fil+en")

    def test_code_blocks_are_not_judged(self):
        # English-looking identifiers inside a code block are not Taglish.
        verdict = classify_output(
            "```python\nprint('the quick brown fox')\n```\n")
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.flagged_sentences, [])

    def test_prose_around_a_code_block_is_still_judged(self):
        verdict = classify_output(
            "Here is the code:\n```python\nx = 1\n```\n")
        self.assertEqual(verdict.language, IN_EN)

    def test_inline_code_and_urls_are_excluded(self):
        verdict = classify_output("Call `print_the_value` and see https://example.com/the-page")
        self.assertEqual(verdict.status, OK)

    def test_an_empty_output(self):
        verdict = classify_output("")
        self.assertEqual(verdict.status, EMPTY)
        self.assertTrue(verdict.ok)

    def test_one_flagged_sentence_reports_just_that_one(self):
        verdict = classify_output(
            "This is plain English. Magandang umaga, how are you? More English here.")
        self.assertEqual(verdict.status, FLAGGED)
        self.assertEqual(len(verdict.flagged_sentences), 1)
        self.assertIn("how are you", verdict.flagged_sentences[0])

    def test_to_json(self):
        blob = classify_output("Kumusta ka?").to_json()
        self.assertEqual(blob["status"], OK)
        self.assertIn("sentences", blob)


class TestInputIsNeverBlocked(unittest.TestCase):
    def test_taglish_input_is_classified_as_taglish(self):
        self.assertEqual(classify_input("Magandang umaga, how are you?"),
                         IN_TAGLISH)

    def test_filipino_input(self):
        self.assertEqual(classify_input("Kumusta ka?"), IN_FIL)

    def test_english_input(self):
        self.assertEqual(classify_input("How are you?"), IN_EN)

    def test_empty_input(self):
        self.assertEqual(classify_input(""), "empty")


class TestCheck(unittest.TestCase):
    def test_a_clean_answer_passes(self):
        result = check_output_language("Mabuti naman ako, salamat.")
        self.assertTrue(result["passed"])
        self.assertEqual(result["language"], IN_FIL)

    def test_a_taglish_answer_fails(self):
        result = check_output_language("Magandang umaga, how are you?")
        self.assertFalse(result["passed"])
        self.assertEqual(result["status"], FLAGGED)
        self.assertTrue(result["flagged_sentences"])

    def test_the_check_callable(self):
        check = output_language_check()
        self.assertTrue(check("I am fine, thank you."))
        self.assertFalse(check("Magandang umaga, how are you?"))

    def test_the_check_is_named_for_verified_mode(self):
        summary = policy_summary()
        self.assertEqual(summary["check_name"], "output_language")

    def test_the_policy_is_documented_as_a_heuristic(self):
        self.assertTrue(policy_summary()["heuristic"])


class TestPromptAndHints(unittest.TestCase):
    def test_the_prompt_states_the_rule(self):
        prompt = language_policy_prompt()
        self.assertIn("Filipino", prompt)
        self.assertIn("Taglish", prompt)

    def test_a_taglish_request_is_answered_in_filipino(self):
        self.assertEqual(choose_output_language("Magandang umaga, how are you?"),
                         IN_FIL)

    def test_an_english_request_is_answered_in_english(self):
        self.assertEqual(choose_output_language("How do I sort a list in Python?"),
                         IN_EN)

    def test_the_hint_is_short(self):
        hint = language_hint("How are you?")
        self.assertLess(len(hint), 40)
        self.assertIn("English", hint)


class TestHelpers(unittest.TestCase):
    def test_strip_non_prose(self):
        self.assertNotIn("```", strip_non_prose("a\n```\nx\n```\nb"))

    def test_split_sentences(self):
        self.assertEqual(split_sentences("One. Two. Three."),
                         ["One.", "Two.", "Three."])

    def test_flagged_summary(self):
        verdict = classify_output("Magandang umaga, how are you?")
        summary = flagged_summary(verdict)
        self.assertIn("Taglish", summary)

    def test_flagged_summary_of_a_clean_answer(self):
        summary = flagged_summary(classify_output("Mabuti naman."))
        self.assertIn("ok", summary)


if __name__ == "__main__":
    unittest.main()
