"""Contract tests for Verified Mode (kislap.core.verify).

Verified Mode is the project's honesty guarantee, so the tests are about
what the verifier refuses to pass:

* a claim citing a source that does not resolve → flagged;
* a universal claim ("always", "100%") with no passing check → flagged;
* a hedge with no evidence → flagged;
* a claim with a resolvable citation or a passing check → verified;
* the report counts and renders, and nothing is silently dropped.
"""
import unittest

from kislap.core.verify import (
    ABSOLUTE_MARKERS,
    FLAGGED,
    VERIFIED,
    Verifier,
    find_citations,
    find_markers,
    flag_reason,
    split_claims,
    verified_or_flagged,
)


class TestSplitClaims(unittest.TestCase):
    def test_one_line_one_claim(self):
        self.assertEqual(split_claims("first line\nsecond line"),
                         ["first line", "second line"])

    def test_bullets_are_stripped(self):
        self.assertEqual(split_claims("- a bullet\n* another\n1. numbered"),
                         ["a bullet", "another", "numbered"])

    def test_headings_are_not_claims(self):
        self.assertEqual(split_claims("# A heading\ntext"), ["text"])

    def test_sentences_are_split(self):
        self.assertEqual(split_claims("One thing. Two things."),
                         ["One thing.", "Two things."])

    def test_empty(self):
        self.assertEqual(split_claims(""), [])
        self.assertEqual(split_claims("   \n  "), [])


class TestCitationFinding(unittest.TestCase):
    def test_handles_are_found(self):
        self.assertEqual(find_citations("see notes.md#3 and report.json#0"),
                         ["notes.md#3", "report.json#0"])

    def test_duplicates_are_collapsed(self):
        self.assertEqual(find_citations("a#1 and a#1"), ["a#1"])

    def test_none(self):
        self.assertEqual(find_citations("no citation here"), [])

    def test_markers(self):
        self.assertIn("always", find_markers("it always works", ABSOLUTE_MARKERS))
        self.assertEqual(find_markers("it works", ABSOLUTE_MARKERS), [])


class TestVerifier(unittest.TestCase):
    def test_a_cited_claim_is_verified(self):
        verifier = Verifier(citations={"notes.md#0": {"source": "notes.md"}})
        claim = verifier.check_claim("The tokenizer is bpe64k [notes.md#0].")
        self.assertEqual(claim.status, VERIFIED)
        self.assertEqual(claim.citations, ["notes.md#0"])

    def test_an_unknown_citation_is_flagged(self):
        verifier = Verifier(citations={})
        claim = verifier.check_claim("The answer is 4 [made-up.md#7].")
        self.assertEqual(claim.status, FLAGGED)
        self.assertIn("unknown source", claim.reason)

    def test_a_universal_claim_without_a_check_is_flagged(self):
        verifier = Verifier()
        claim = verifier.check_claim("The model always answers in English.")
        self.assertEqual(claim.status, FLAGGED)
        self.assertIn("universal claim", claim.reason)

    def test_a_universal_claim_with_a_passing_check_is_verified(self):
        # The claim must *name* the check that covers it.
        verifier = Verifier()
        verifier.add_check("output_language_test", True)
        claim = verifier.check_claim(
            "The model always answers in English [output_language_test].")
        self.assertEqual(claim.status, VERIFIED)

    def test_a_failing_check_does_not_verify_a_universal(self):
        verifier = Verifier()
        verifier.add_check("output_language_test", False)
        claim = verifier.check_claim(
            "The model always answers in English [output_language_test].")
        self.assertEqual(claim.status, FLAGGED)
        self.assertIn("the cited check failed", claim.reason)

    def test_an_unrelated_passing_check_verifies_nothing(self):
        # A check that did not run for this claim cannot verify it.
        verifier = Verifier()
        verifier.add_check("some_other_check", True)
        claim = verifier.check_claim("The model always answers in English.")
        self.assertEqual(claim.status, FLAGGED)

    def test_an_unknown_check_name_is_flagged(self):
        verifier = Verifier()
        claim = verifier.check_claim("The corpus is large [corpus_count].")
        self.assertEqual(claim.status, FLAGGED)
        self.assertIn("unknown check", claim.reason)

    def test_a_hedge_without_evidence_is_flagged(self):
        verifier = Verifier()
        claim = verifier.check_claim("I think the corpus is big enough.")
        self.assertEqual(claim.status, FLAGGED)
        self.assertIn("hedged", claim.reason)

    def test_a_hedge_with_a_citation_is_verified(self):
        verifier = Verifier(citations={"meta.json#0": {}})
        claim = verifier.check_claim("I think the corpus is big enough [meta.json#0].")
        self.assertEqual(claim.status, VERIFIED)

    def test_a_plain_claim_with_no_evidence_is_flagged(self):
        verifier = Verifier()
        claim = verifier.check_claim("The corpus is one billion tokens.")
        self.assertEqual(claim.status, FLAGGED)
        self.assertEqual(claim.reason, "no evidence")

    def test_a_plain_claim_with_a_passing_check_is_verified(self):
        verifier = Verifier()
        verifier.add_check("corpus_count", True)
        self.assertEqual(
            verifier.check_claim("The corpus is one billion tokens [corpus_count].").status,
            VERIFIED)

    def test_a_plain_claim_with_an_unrelated_check_is_flagged(self):
        verifier = Verifier()
        verifier.add_check("gate", True)
        self.assertEqual(
            verifier.check_claim("The corpus is one billion tokens.").status,
            FLAGGED)

    def test_an_empty_answer_is_not_a_pass(self):
        report = Verifier().check_answer("")
        self.assertFalse(report.all_verified)
        self.assertEqual(report.claims, [])


class TestReport(unittest.TestCase):
    def setUp(self):
        self.verifier = Verifier(citations={"notes.md#0": {}})
        self.verifier.add_check("gate", True)
        self.answer = (
            "The tokenizer is bpe64k [notes.md#0].\n"
            "The model always answers in Filipino.\n"
            "The corpus is one billion tokens."
        )

    def test_counts(self):
        report = self.verifier.check_answer(self.answer)
        counts = report.counts()
        self.assertEqual(counts[VERIFIED], 1)
        self.assertEqual(counts[FLAGGED], 2)
        self.assertFalse(report.all_verified)

    def test_render_marks_every_claim(self):
        rendered = self.verifier.render(self.answer)
        self.assertEqual(rendered.count("[verified]"), 1)
        self.assertEqual(rendered.count("[flagged"), 2)

    def test_to_json(self):
        blob = verified_or_flagged(self.answer, self.verifier)
        self.assertEqual(blob["counts"][FLAGGED], 2)
        self.assertIn("claims", blob)

    def test_flag_reasons(self):
        reasons = flag_reason(self.answer, self.verifier)
        self.assertEqual(len(reasons), 2)

    def test_an_empty_answer_renders_unchanged(self):
        self.assertEqual(self.verifier.render(""), "")

    def test_evidence_can_be_added_later(self):
        verifier = Verifier()
        verifier.add_citation("late.md#1")
        self.assertEqual(verifier.check_claim("A claim [late.md#1].").status, VERIFIED)
        verifier.add_artifact("report.md")
        self.assertIn("report.md", verifier.artifacts)


class TestArtifactEvidence(unittest.TestCase):
    """A39: `artifacts` was stored and never consulted — a documented promise
    that the code did not keep. These tests pin the promise down."""

    def test_a_claim_naming_a_produced_artifact_is_verified(self):
        verifier = Verifier(artifacts=["mathutil.py"])
        claim = verifier.check_claim("I changed mathutil.py to add instead of subtract.")
        self.assertEqual(claim.status, VERIFIED)

    def test_a_claim_naming_an_unproduced_artifact_is_flagged(self):
        verifier = Verifier(artifacts=["mathutil.py"])
        claim = verifier.check_claim("I also rewrote parser.py.")
        self.assertEqual(claim.status, FLAGGED)
        self.assertIn("parser.py", claim.reason)

    def test_a_nested_path_is_matched_exactly(self):
        verifier = Verifier(artifacts=["src/app.py"])
        self.assertEqual(
            verifier.check_claim("Fixed src/app.py.").status, VERIFIED)
        self.assertEqual(
            verifier.check_claim("Fixed app.py.").status, FLAGGED)

    def test_a_citation_handle_is_not_an_artifact(self):
        verifier = Verifier(citations={"src/app.py#0": {}}, artifacts=[])
        self.assertEqual(
            verifier.check_claim("It returns 42 [src/app.py#0].").status, VERIFIED)

    def test_ordinary_prose_is_not_read_as_a_filename(self):
        # The false-positive guard: "e.g." and "etc." must not look like paths.
        verifier = Verifier()
        claim = verifier.check_claim("It is slow, e.g. on large inputs, etc. [ci]")
        verifier.add_check("ci", True)
        claim = verifier.check_claim("It is slow, e.g. on large inputs, etc. [ci]")
        self.assertEqual(claim.status, VERIFIED)
        self.assertIn("no evidence", verifier.check_claim("It is slow, e.g. today.").reason)

    def test_find_artifacts_lists_known_extensions_only(self):
        from kislap.core.verify import find_artifacts
        self.assertEqual(find_artifacts("see a/b.md and c.json and d.exe"),
                         ["a/b.md", "c.json"])

    def test_an_artifact_without_an_extension_is_not_matched(self):
        from kislap.core.verify import find_artifacts
        self.assertEqual(find_artifacts("I edited Makefile and mathutil"),
                         [])


if __name__ == "__main__":
    unittest.main()
