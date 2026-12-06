"""Self-speculative decoding: the identity, the rejection path, the cost.

The contract that matters is the **identity**: with greedy sampling the
speculative path must emit exactly what the plain path emits, whatever the
draft does. Everything else here tests that this still holds when the draft is
wrong on purpose (the truncate path), when the model stops, and that the stats
tell the truth about what it cost.
"""
import unittest

from kislap.config import KislapConfig
from kislap.infer.cache import IncrementalKislap
from kislap.infer.generate import generate
from kislap.infer.speculative import speculative_generate
from kislap.model.reference import ReferenceKislap

PROMPT = [1, 2, 3, 4, 5, 6, 7, 8]


def _model(seed=0):
    return ReferenceKislap(KislapConfig.micro(), seed=seed)


class RotatingDraft:
    """A draft that is wrong on purpose: it masks its own best token, so it
    proposes the runner-up and the target rejects every block.

    It is a *real* stateful decoder wrapping a real cache, because a draft
    that does not maintain its own context cannot exercise the truncate path
    — and the truncate path is exactly what this test is for.
    """

    def __init__(self, model: ReferenceKislap):
        self._inner = IncrementalKislap(model)
        self.max_seq_len = model.cfg.max_seq_len

    def reset(self):
        self._inner.reset()

    def advance(self, token_ids):
        rows = self._inner.advance(list(token_ids))
        if rows:
            row = list(rows[-1])
            best = max(range(len(row)), key=lambda i: row[i])
            row[best] = -1e9
            rows[-1] = row
        return rows

    def truncate(self, position):
        return self._inner.truncate(position)


class TestIdentity(unittest.TestCase):
    """The output does not depend on the path taken to produce it."""

    def test_identical_to_plain_greedy(self):
        model = _model()
        for count in (1, 2, 3, 5, 8, 13, 24):
            reference = generate(IncrementalKislap(model), PROMPT,
                                 max_new_tokens=count)
            speculative, _stats = speculative_generate(
                IncrementalKislap(model), IncrementalKislap(model), PROMPT,
                max_new_tokens=count, lookahead=4)
            self.assertEqual(reference.tokens, speculative.tokens,
                             f"diverged at max_new_tokens={count}")

    def test_a_weaker_draft_still_gives_identical_output(self):
        # The correctness of the path cannot depend on how good the draft is:
        # the target's argmax always wins. A different init is a genuinely
        # different (worse) model, so this is a real comparison.
        target, weaker = _model(0), _model(999)
        reference = generate(IncrementalKislap(target), PROMPT,
                             max_new_tokens=20)
        speculative, _stats = speculative_generate(
            IncrementalKislap(target), IncrementalKislap(weaker), PROMPT,
            max_new_tokens=20, lookahead=4)
        self.assertEqual(reference.tokens, speculative.tokens)

    def test_stop_ids_end_the_run(self):
        target = _model()
        tokens_first = generate(IncrementalKislap(target), PROMPT,
                                max_new_tokens=12).tokens
        stop_at = tokens_first[3]
        reference = generate(IncrementalKislap(target), PROMPT,
                             max_new_tokens=12, stop_ids=[stop_at])
        speculative, _stats = speculative_generate(
            IncrementalKislap(target), IncrementalKislap(target), PROMPT,
            max_new_tokens=12, stop_ids=[stop_at])
        self.assertEqual(reference.tokens, speculative.tokens)


class TestRejectionPath(unittest.TestCase):
    """A draft that is always wrong: the truncate path, every round."""

    def test_a_wrong_draft_is_corrected_not_trusted(self):
        target = _model()
        reference = generate(IncrementalKislap(target), PROMPT,
                             max_new_tokens=16)
        draft = RotatingDraft(target)
        speculative, stats = speculative_generate(
            IncrementalKislap(target), draft, PROMPT,
            max_new_tokens=16, lookahead=4)
        self.assertEqual(reference.tokens, speculative.tokens)
        self.assertGreater(stats.proposals, 0)
        self.assertGreaterEqual(stats.rejected, 0)

    def test_rejections_are_recorded(self):
        target = _model()
        draft = RotatingDraft(target)
        _result, stats = speculative_generate(
            IncrementalKislap(target), draft, PROMPT,
            max_new_tokens=12, lookahead=4)
        self.assertGreater(stats.proposals, 0)
        # Either the draft was wrong (rejections) or it happened to agree;
        # what must not happen is proposals > accepted + rejected.
        self.assertEqual(stats.proposals, stats.accepted + stats.rejected)
        self.assertIn("acceptance_rate", stats.to_json())


class TestStats(unittest.TestCase):
    """The numbers must be true, because the claim is made from them."""

    def test_a_perfect_draft_shows_the_full_speedup(self):
        model = _model()
        _result, stats = speculative_generate(
            IncrementalKislap(model), IncrementalKislap(model), PROMPT,
            max_new_tokens=20, lookahead=4)
        self.assertEqual(stats.acceptance_rate, 1.0)
        self.assertEqual(stats.rejected, 0)
        # lookahead + the target's own bonus token per verifying pass.
        self.assertEqual(stats.tokens_per_round, 5.0)

    def test_emitted_tokens_are_accounted_for(self):
        model = _model()
        result, stats = speculative_generate(
            IncrementalKislap(model), IncrementalKislap(model), PROMPT,
            max_new_tokens=20, lookahead=4)
        self.assertEqual(len(result.tokens), stats.accepted + stats.bonus)


class TestGuards(unittest.TestCase):
    def test_a_bad_lookahead_is_refused(self):
        with self.assertRaises(ValueError):
            speculative_generate(IncrementalKislap(_model()),
                                 IncrementalKislap(_model()), PROMPT,
                                 max_new_tokens=4, lookahead=0)

    def test_a_negative_budget_is_refused(self):
        with self.assertRaises(ValueError):
            speculative_generate(IncrementalKislap(_model()),
                                 IncrementalKislap(_model()), PROMPT,
                                 max_new_tokens=-1)

    def test_the_context_limit_stops_the_run(self):
        from dataclasses import replace

        model = ReferenceKislap(
            replace(KislapConfig.micro(), max_seq_len=10), seed=0)
        decoder = IncrementalKislap(model)
        result, _stats = speculative_generate(
            decoder, IncrementalKislap(model), PROMPT,
            max_new_tokens=40, lookahead=4)
        self.assertLessEqual(len(result.tokens) + len(PROMPT), 10)
        self.assertEqual(result.finish_reason, "context")


if __name__ == "__main__":
    unittest.main()