import unittest

import numpy as np

from blocked import MAX_RANGE, apply_scores, intersect, observations, train_scores
from bounds import FIXED
from simulation import true_law, utilities
from stream_certificate import Region, certify_region


class BlockedScoresTests(unittest.TestCase):
    def setUp(self):
        self.utility = utilities()
        self.train = np.rint(true_law((.13, .04)) * 100).astype(int)
        self.test = np.rint(true_law((.10, .10)) * 100).astype(int)
        self.model = train_scores(np.repeat(self.train[None], 32, axis=0), self.utility, FIXED)

    def test_frozen_controls_cancel_at_a_different_law(self):
        cells = self.test.ravel() / self.test.sum()
        a = np.repeat(self.test.sum(axis=2)[None], 12, axis=0)
        v = np.repeat(self.test.sum(axis=1)[None], 12, axis=0)
        p = np.repeat(self.test[None], 3, axis=0)
        actual = observations(a, v, p, self.model)
        np.testing.assert_allclose(actual, np.tile(self.model.directions @ cells, (len(p), 1)), atol=1e-12)

    def test_fitted_score_respects_range_even_when_arms_disagree(self):
        rng = np.random.default_rng(96)
        raw = rng.multinomial(40, self.train.ravel() / self.train.sum(), size=100).reshape(-1, 2, 2, 2)
        model = train_scores(raw, self.utility, FIXED)
        self.assertTrue(np.any(np.abs(model.a) > 1e-5))
        a_part = model.a.min(axis=1)
        v_part = model.v.min(axis=1)
        np.testing.assert_allclose(model.lower, model.residual.min(axis=1) + a_part + v_part)
        np.testing.assert_array_less(model.upper - model.lower,
                                     MAX_RANGE * np.ptp(model.directions, axis=1) + 1e-9)
        a = raw[:40].sum(axis=3)
        v = raw[40:80].sum(axis=2)
        observed = observations(a, v, raw[80:90], model)
        self.assertTrue(np.all(observed >= model.lower - 1e-9))
        self.assertTrue(np.all(observed <= model.upper + 1e-9))

    def test_intersection_tightens_nested_gain_and_preserves_shared_truth(self):
        law = self.test / self.test.sum()
        a = np.repeat(self.test.sum(axis=2)[None], 80, axis=0)
        v = np.repeat(self.test.sum(axis=1)[None], 80, axis=0)
        pilot = np.repeat(self.train[None], 32, axis=0)
        paired = np.concatenate((pilot, np.repeat(self.test[None], 20, axis=0)))
        old = apply_scores(a[:40], v[:40], paired[:42], self.utility, FIXED, self.model, "blocked_scores")
        new = apply_scores(a, v, paired, self.utility, FIXED, self.model, "blocked_scores")
        combined = intersect(old, new)
        for original in (old, new):
            start = certify_region(original, self.utility, FIXED)
            end = certify_region(combined, self.utility, FIXED)
            self.assertTrue(combined.contains(law))
            self.assertGreaterEqual(end.lower, start.lower - 1e-8)
            self.assertLessEqual(end.upper, start.upper + 1e-8)
            self.assertGreaterEqual(end.deployable, start.deployable - 1e-8)

    def test_rejects_incompatible_directions_and_block_sizes(self):
        first = Region(np.eye(2), np.array([[0, 1], [0, 1]]))
        with self.assertRaises(ValueError):
            intersect(first, Region(np.flip(first.matrix, axis=0), first.limits))
        with self.assertRaises(ValueError):
            observations(self.test[None], self.test[None], self.test[None], self.model)


if __name__ == "__main__":
    unittest.main()
