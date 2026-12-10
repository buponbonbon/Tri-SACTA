import unittest

import numpy as np

from bounds import FIXED, policy_payoffs
from group_panels import anytime_group_panels
from transport import certify_panel_intervals, certify_transport


class GroupPanelTests(unittest.TestCase):
    def test_identical_within_group_repetition_preserves_group_estimand(self):
        a = np.array([[[4, 0], [0, 1]], [[0, 2], [3, 5]]])
        v = np.array([[[1, 3], [2, 1]]])
        before = anytime_group_panels(a, v)
        after = anytime_group_panels(a * np.array([30, 1])[:, None, None], v)
        for expected, observed in zip(before, after):
            np.testing.assert_allclose(expected, observed)

    def test_handoff_to_frozen_v16_certificate(self):
        table = np.array([[[3, 5], [2, 5]], [[4, 7], [3, 8]]])
        a = np.repeat(table.sum(axis=2)[None], 600, axis=0)
        v = np.repeat(table.sum(axis=1)[None], 700, axis=0)
        predictors = {
            "root": np.zeros((2, 2), dtype=int), "a": np.ones((2, 2), dtype=int),
            "v": np.tile([0, 1], (2, 1)), "av": np.array([[1, 0], [0, 0]]),
        }
        utilities = policy_payoffs(predictors, 2, .12)
        mass = table.sum()
        exact = certify_transport(a[0] / mass, v[0] / mass, utilities, FIXED)
        uncertain = certify_panel_intervals(*anytime_group_panels(a, v), utilities, FIXED)
        self.assertLessEqual(uncertain.lower, exact.lower + 1e-9)
        self.assertGreaterEqual(uncertain.upper + 1e-9, exact.upper)
        self.assertLessEqual(uncertain.deployable, exact.deployable + 1e-9)

    def test_rejects_empty_and_incompatible_group_counts(self):
        good = np.array([[[1, 0], [1, 0]]])
        for broken in (np.zeros((1, 2, 2)), np.ones((1, 3, 2)), good * .5):
            with self.assertRaises(ValueError):
                anytime_group_panels(broken, good)


if __name__ == "__main__":
    unittest.main()
