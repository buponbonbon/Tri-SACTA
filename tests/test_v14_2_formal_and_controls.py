"""
tests/test_v14_2_formal_and_controls.py: Pure Synthetic CPU-Only CI Tests for V14.2
(Requires NO local CMU-MOSEI feature caches or checkpoints).
"""

import os
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.v14_2_research.shared_env_and_controls import (
    corrected_vof_example,
    valid_v14_06_counterexample,
    solve_bellman_vs_enumeration,
    synthetic_positive_and_negative_controls,
)


class TestV142FormalAndControls(unittest.TestCase):
    def test_corrected_vof_is_0_075(self):
        res = corrected_vof_example()
        self.assertAlmostEqual(res["corrected_VoF"], 0.075, places=6)

    def test_valid_v14_06_counterexample_satisfies_assumptions_and_falsifies(self):
        ce = valid_v14_06_counterexample()
        self.assertTrue(ce["assumptions_hold"])
        self.assertTrue(ce["parallel_strictly_better"])

    def test_generic_bellman_matches_exhaustive_enumeration(self):
        bm = solve_bellman_vs_enumeration(rng_seed=42, num_trees=20)
        self.assertTrue(bm["exact_match"])

    def test_synthetic_positive_and_negative_controls(self):
        ctrl = synthetic_positive_and_negative_controls()
        self.assertTrue(ctrl["positive_control"]["lookahead_wins"])
        self.assertTrue(ctrl["negative_control"]["equal"])


if __name__ == "__main__":
    unittest.main()
