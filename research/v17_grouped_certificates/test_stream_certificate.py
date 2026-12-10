import unittest

import numpy as np

from bounds import FIXED
from simulation import true_law, utilities
from stream_certificate import METHODS, Region, action, certify_region, group_region, panel_maps
from vector_certificate import PanelWealth, vector_certificate


class StreamCertificateTests(unittest.TestCase):
    def setUp(self):
        self.law = true_law((.10, .10))
        self.utility = utilities()
        material = np.rint(self.law * 100).astype(int)
        self.a = np.repeat(material.sum(axis=2)[None], 128, axis=0)
        self.v = np.repeat(material.sum(axis=1)[None], 112, axis=0)
        self.paired = np.repeat(material[None], 40, axis=0)

    def test_all_group_methods_keep_known_law_and_contain_policy_gain(self):
        scores = self.utility.reshape(len(self.utility), -1) @ self.law.ravel()
        base = scores[list(FIXED)].max()
        for method in METHODS[:-1]:
            with self.subTest(method=method):
                region = group_region(self.a, self.v, self.paired, self.utility, FIXED, method)
                cert = certify_region(region, self.utility, FIXED)
                self.assertTrue(region.contains(self.law))
                self.assertIsNotNone(cert)
                self.assertLessEqual(cert.lower, scores.max() - base + 1e-8)
                self.assertGreaterEqual(cert.upper, scores.max() - base - 1e-8)
                self.assertGreaterEqual(cert.policy_mix @ scores - base, cert.deployable - 1e-8)

    def test_empty_paired_prefix_reserves_budget(self):
        empty = self.paired[:0]
        for method in ("group_hoeffding", "betting_directions"):
            reserved = group_region(self.a, self.v, empty, self.utility, FIXED, method)
            later = group_region(self.a, self.v, self.paired, self.utility, FIXED, method)
            np.testing.assert_allclose(reserved.limits, later.limits[:len(reserved.limits)])

    def test_vector_tangent_is_global_lower_support(self):
        rng = np.random.default_rng(204)
        process = PanelWealth(self.a, .05 / 3)
        interior = self.law.sum(axis=2).ravel()
        certified = [interior, *(.965 * interior + .035 * rng.dirichlet(np.ones(4), 10))]
        self.assertTrue(all(process.log_wealth(p) <= process.level for p in certified))
        for point in rng.dirichlet(np.ones(4), 12):
            slope, cap = process.tangent(point)
            for plausible in certified:
                self.assertLessEqual(slope @ plausible, cap + 1e-9)

    def test_vector_refinement_keeps_true_law_and_tightens_outer_region(self):
        arguments = self.a, self.v, self.paired, self.utility, FIXED
        first, outer = vector_certificate(*arguments, rounds=0)
        refined, narrowed = vector_certificate(*arguments, rounds=2)
        np.testing.assert_allclose(outer.matrix, narrowed.matrix[:len(outer.matrix)])
        self.assertTrue(narrowed.contains(self.law))
        self.assertLessEqual(refined.upper, first.upper + 1e-8)
        self.assertGreaterEqual(refined.lower, first.lower - 1e-8)
        self.assertGreaterEqual(refined.deployable, first.deployable - 1e-8)

    def test_contradictory_constraints_withhold_decision(self):
        a, _ = panel_maps(self.law.shape)
        impossible = Region(a, np.array([[.3, .5]] * len(a)))
        self.assertEqual(action(certify_region(impossible, self.utility, FIXED), .02), "empty")


if __name__ == "__main__":
    unittest.main()
