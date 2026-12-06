"""Tests for the corpus-mix policy and decontamination primitives."""
import random
import unittest

from kislap.data.corpus import (
    SHINGLE_BASE,
    ShingleSet,
    WeightedInterleaver,
    resolve_quotas,
    shingle_hashes,
    slice_mix,
)


class TestShingleHashes(unittest.TestCase):
    def test_matches_manual_polynomial(self):
        ids = [7, 42, 65535, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        got = shingle_hashes(ids, n=3)
        manual = []
        for i in range(len(ids) - 2):
            h = 0
            for j in range(3):
                h = (h * SHINGLE_BASE + ids[i + j]) % (1 << 64)
            manual.append(h)
        self.assertEqual(got, manual)

    def test_window_count(self):
        ids = list(range(20))
        self.assertEqual(len(shingle_hashes(ids, n=13)), 20 - 13 + 1)

    def test_short_ids_produce_no_hashes(self):
        self.assertEqual(shingle_hashes([], n=13), [])
        self.assertEqual(shingle_hashes([1, 2, 3], n=13), [])
        self.assertEqual(shingle_hashes(list(range(12)), n=13), [])

    def test_wraparound_is_part_of_the_hash(self):
        # base**(n-1) overflows 2**64 for n=13, so the values only make sense
        # as residues — pin that the function applies the modulus per step.
        ids = [65535] * 13
        h = 0
        for _ in range(13):
            h = (h * SHINGLE_BASE + 65535) % (1 << 64)
        self.assertEqual(shingle_hashes(ids)[0], h)

    def test_identical_windows_hash_identically(self):
        ids = list(range(20)) + list(range(20))
        hashes = shingle_hashes(ids)
        self.assertEqual(hashes[0], hashes[20])


class TestShingleSet(unittest.TestCase):
    def test_detects_contaminated_document(self):
        s = ShingleSet()
        s.add_ids(list(range(13)) + [99, 98])
        self.assertTrue(s.contaminated(list(range(13)) + [50, 51]))
        # a window shifted by one still shares 12 of 13 tokens — and the
        # exact window (0..12) is present, so detection fires.
        self.assertTrue(s.contaminated(list(range(30))))

    def test_clean_document_passes(self):
        s = ShingleSet()
        s.add_ids(list(range(13)))
        self.assertFalse(s.contaminated([10_000 + i for i in range(40)]))

    def test_short_documents_are_never_contaminated(self):
        s = ShingleSet()
        s.add_ids(list(range(13)))
        self.assertFalse(s.contaminated([0, 1, 2]))  # shorter than n

    def test_false_positive_rate_on_random_ids(self):
        # two independent random id streams share a 13-token window only with
        # astronomically small probability: (2**16)**-13.
        rng = random.Random(7)
        s = ShingleSet()
        s.add_ids([rng.randrange(1 << 16) for _ in range(400)])
        clean = [rng.randrange(1 << 16) for _ in range(400)]
        self.assertFalse(s.contaminated(clean))


class TestResolveQuotas(unittest.TestCase):
    MIX = [
        ("english", "d-en", None, 0.50),
        ("filipino", "d-tl", "cfg", 0.12),
        ("code", "d-code", None, 0.25),
        ("math", "d-math", None, 0.05),
        ("filipino", "d-hq", "cfg2", 0.08),
    ]

    def test_quotas_sum_to_target(self):
        quotas = resolve_quotas(self.MIX, 1_000_003, 40_000)
        self.assertEqual(sum(q["quota"] for q in quotas), 1_000_003)
        self.assertEqual(sum(q["val_quota"] for q in quotas), 40_000)

    def test_quota_math(self):
        quotas = resolve_quotas(self.MIX, 1_000, 100)
        by_ds = {q["dataset"]: q["quota"] for q in quotas}
        self.assertEqual(by_ds["d-en"], 500)
        self.assertEqual(by_ds["d-tl"], 120)
        self.assertEqual(by_ds["d-code"], 250)
        self.assertEqual(by_ds["d-math"], 50)
        self.assertEqual(by_ds["d-hq"], 80)

    def test_rejects_bad_shares(self):
        with self.assertRaises(ValueError):
            resolve_quotas(self.MIX[:-1], 1000, 10)  # sums to 0.95
        with self.assertRaises(ValueError):
            resolve_quotas([("g", "d", None, -0.5), ("g", "d2", None, 1.5)], 1000, 10)

    def test_rejects_zero_target(self):
        with self.assertRaises(ValueError):
            resolve_quotas(self.MIX, 0, 10)


class TestSliceMix(unittest.TestCase):
    """Slicing the build across runners: disjoint, and the same mixture.

    The two properties are the whole point. Disjoint because a duplicated
    document is paid for twice and a skipped one is silently lost from a
    language; the same mixture because the union of the slices must be the
    corpus MIX describes, not a reshuffled one.
    """

    MIX = [
        ("english", "d-en", None, 0.50),
        ("filipino", "d-tl", "cfg", 0.12),
        ("code", "d-code", None, 0.25),
        ("math", "d-math", None, 0.05),
        ("filipino", "d-hq", "cfg2", 0.08),
    ]

    def test_every_source_is_owned_by_exactly_one_job(self):
        n = len(self.MIX)
        owned = []
        for j in range(n):
            mix, _t, _v = slice_mix(self.MIX, j, n, 1_000_000, 10_000)
            owned.extend(m[1] for m in mix)
        self.assertEqual(sorted(owned), sorted(m[1] for m in self.MIX))
        self.assertEqual(len(owned), len(set(owned)))

    def test_shares_sum_to_one_so_resolve_quotas_accepts_them(self):
        n = len(self.MIX)
        for j in range(n):
            mix, target, val = slice_mix(self.MIX, j, n, 1_000_000, 10_000)
            self.assertEqual(sum(m[3] for m in mix), 1.0)
            # And the unchanged validator agrees.
            quotas = resolve_quotas(mix, target, val)
            self.assertEqual(sum(q["quota"] for q in quotas), target)

    def test_slices_reconstruct_the_global_target(self):
        n = len(self.MIX)
        total = sum(slice_mix(self.MIX, j, n, 1_000_000, 10_000)[1]
                    for j in range(n))
        # Integer rounding per job may drift by a token or two; the mixture
        # must not.
        self.assertAlmostEqual(total, 1_000_000, delta=n)

    def test_a_single_job_is_the_whole_build(self):
        mix, target, val = slice_mix(self.MIX, 0, 1, 1_000_000, 10_000)
        self.assertEqual([m[1] for m in mix], [m[1] for m in self.MIX])
        self.assertEqual(target, 1_000_000)
        self.assertEqual(val, 10_000)

    def test_a_job_that_owns_nothing_is_refused(self):
        # The silent-failure class: a runner that builds zero shards while the
        # build reports success has dropped a language.
        with self.assertRaises(ValueError):
            slice_mix(self.MIX, 0, len(self.MIX) + 1, 1_000, 10)
        with self.assertRaises(ValueError):
            slice_mix(self.MIX, 5, 5, 1_000, 10)
        with self.assertRaises(ValueError):
            slice_mix(self.MIX, 0, 0, 1_000, 10)


class TestWeightedInterleaver(unittest.TestCase):
    def test_exhausts_exactly_by_quota(self):
        rng = random.Random(1337)
        it = WeightedInterleaver([500, 300, 200], rng)
        drawn = [0, 0, 0]
        while len(it) > 0:
            i = it.next_index()
            self.assertGreaterEqual(i, 0)
            it.credit(i, 10)
            drawn[i] += 10
        self.assertEqual(drawn, [500, 300, 200])
        self.assertEqual(it.next_index(), -1)

    def test_credit_overdraw_is_clamped(self):
        rng = random.Random(0)
        it = WeightedInterleaver([100], rng)
        it.credit(0, 10_000)
        self.assertEqual(len(it), 0)
        self.assertEqual(it.next_index(), -1)

    def test_zero_credit_is_a_noop(self):
        rng = random.Random(0)
        it = WeightedInterleaver([100], rng)
        it.credit(0, 0)
        self.assertEqual(len(it), 100)

    def test_retire_removes_source_from_schedule(self):
        rng = random.Random(1337)
        it = WeightedInterleaver([10, 1000], rng)
        it.retire(0)
        # source 0 never comes back, and its weight no longer counts
        for _ in range(50):
            self.assertEqual(it.next_index(), 1)
        self.assertEqual(len(it), 1000)

    def test_schedule_is_reproducible(self):
        a = WeightedInterleaver([50, 30, 20], random.Random(5))
        b = WeightedInterleaver([50, 30, 20], random.Random(5))
        seq_a, seq_b = [], []
        while len(a) > 0:
            i = a.next_index()
            a.credit(i, 10)
            seq_a.append(i)
        while len(b) > 0:
            i = b.next_index()
            b.credit(i, 10)
            seq_b.append(i)
        self.assertEqual(seq_a, seq_b)


if __name__ == "__main__":
    unittest.main()
