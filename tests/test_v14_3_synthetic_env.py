"""
tests/test_v14_3_synthetic_env.py: Pure Synthetic CPU-Only CI Tests for V14.3 SharedAcquisitionEnv.
"""
import os
import sys
import unittest
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.v14_3_research.shared_env import SharedAcquisitionEnv


class TestV143SyntheticEnv(unittest.TestCase):
    def setUp(self):
        self.probs = {
            "T": np.array([0.5, 0.3, 0.2]),
            "TA": np.array([0.4, 0.4, 0.2]),
            "TV": np.array([0.2, 0.6, 0.2]),
            "TAV": np.array([0.1, 0.1, 0.8]),
        }

    def test_observation_isolation_has_no_labels_or_future_probs(self):
        env = SharedAcquisitionEnv()
        obs = env.reset(self.probs, {"text": True, "audio": True, "visual": True}, deadline_ms=50.0, budget=3.5, rtt_ms=10.0)
        self.assertNotIn("y_true", obs)
        self.assertNotIn("probs_by_sub", obs)
        self.assertEqual(obs["acquired_subset"], "T")

    def test_deadline_propagation_blocks_second_sequential_step(self):
        env = SharedAcquisitionEnv()
        # D=30ms, RTT=15ms: T=1ms (rem=29ms). ACQUIRE_A takes 5+15=20ms (rem=9ms). ACQUIRE_V needs 8+15=23ms -> infeasible!
        env.reset(self.probs, {"text": True, "audio": True, "visual": True}, deadline_ms=30.0, budget=3.5, rtt_ms=15.0)
        self.assertIn("ACQUIRE_A", env.feasible_actions())
        self.assertIn("ACQUIRE_AV_PAR", env.feasible_actions())
        env.step("ACQUIRE_A")
        self.assertEqual(env.feasible_actions(), ["STOP"])

    def test_unavailable_modality_excluded(self):
        env = SharedAcquisitionEnv()
        env.reset(self.probs, {"text": True, "audio": False, "visual": True}, deadline_ms=50.0, budget=3.5, rtt_ms=0.0)
        self.assertEqual(set(env.feasible_actions()), {"STOP", "ACQUIRE_V"})


if __name__ == "__main__":
    unittest.main()
