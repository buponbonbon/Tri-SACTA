"""
tests/test_v15r3_phase_a.py
Phase A adversarial regression tests for fail-closed loader (A3.5) and
repaired decision environment / deployable JOV (A4.5).
"""

import os
import sys
import tempfile
import unittest
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.v15_r3_research.a3_fail_closed_loader import load_verified_cache
from scripts.v15_r3_research.a4_decision_env import (
    DecisionEnvR3,
    ObservableState,
    compute_deployable_jov,
    feasible_actions,
)


class TestFailClosedLoader(unittest.TestCase):
    def _make_valid_dir(self, d: str, n: int = 4, vid: str = "v1"):
        torch.save(torch.randn(n, 768), os.path.join(d, "text.pt"))
        torch.save(torch.randn(n, 74), os.path.join(d, "audio.pt"))
        torch.save(torch.randn(n, 35), os.path.join(d, "visual.pt"))
        meta = [{"video_id": vid, "segment_id": f"s{i}", "raw_sentiment": 0.5} for i in range(n)]
        torch.save(meta, os.path.join(d, "meta.pt"))

    def test_missing_cache_fails(self):
        with self.assertRaises(FileNotFoundError):
            load_verified_cache("S1", os.path.join(REPO_ROOT, "nonexistent_dir_xyz"))

    def test_mismatched_hash_fails(self):
        with tempfile.TemporaryDirectory() as d:
            self._make_valid_dir(d)
            with self.assertRaises(ValueError):
                load_verified_cache("S1", d, expected_hashes={"text.pt": "0" * 64})

    def test_wrong_dimension_fails(self):
        with tempfile.TemporaryDirectory() as d:
            self._make_valid_dir(d)
            torch.save(torch.randn(4, 128), os.path.join(d, "text.pt"))
            with self.assertRaises(ValueError):
                load_verified_cache("S1", d)

    def test_duplicate_identity_fails(self):
        with tempfile.TemporaryDirectory() as d:
            self._make_valid_dir(d)
            meta = [{"video_id": "v1", "segment_id": "dup", "raw_sentiment": 0.0} for _ in range(4)]
            torch.save(meta, os.path.join(d, "meta.pt"))
            with self.assertRaises(ValueError):
                load_verified_cache("S1", d)

    def test_protected_group_fails(self):
        with tempfile.TemporaryDirectory() as d:
            self._make_valid_dir(d, vid="protected_vid")
            with self.assertRaises(ValueError):
                load_verified_cache("S1", d, excluded_video_ids={"protected_vid"})

    def test_incomplete_metadata_fails(self):
        with tempfile.TemporaryDirectory() as d:
            self._make_valid_dir(d)
            torch.save([{"video_id": "v1"} for _ in range(4)], os.path.join(d, "meta.pt"))
            with self.assertRaises(ValueError):
                load_verified_cache("S1", d)


class TestDecisionEnvAndJOV(unittest.TestCase):
    def _probs(self, t_p=None, ta_p=None):
        base = np.array([0.5, 0.3, 0.2])
        return {
            "T": t_p if t_p is not None else base,
            "TA": ta_p if ta_p is not None else np.array([0.8, 0.1, 0.1]),
            "TV": np.array([0.7, 0.2, 0.1]),
            "TAV": np.array([0.9, 0.05, 0.05]),
        }

    def test_1_generous_budget_nonempty_jov(self):
        env = DecisionEnvR3()
        obs = env.reset(self._probs(), {"text": True, "audio": True, "visual": True}, 100.0, 5.0, 5.0)
        q = compute_deployable_jov(obs, lambda s, a: 0.15)
        self.assertTrue(len(q) > 0)
        self.assertIn("ACQUIRE_A", q)

    def test_2_tight_deadline_eliminates_second_sequential(self):
        env = DecisionEnvR3()
        # T takes 1ms -> 17ms left. ACQUIRE_A takes 5+5=10ms -> 7ms left. ACQUIRE_V needs 8+5=13ms > 7ms
        obs = env.reset(self._probs(), {"text": True, "audio": True, "visual": True}, 18.0, 5.0, 5.0)
        obs2, done = env.step("ACQUIRE_A")
        self.assertTrue(done)
        self.assertEqual(feasible_actions(obs2), [])

    def test_3_parallel_feasible_when_sequential_both_infeasible(self):
        env = DecisionEnvR3()
        # T=1ms -> 14ms left. RTT=5ms. Seq A+V = 10+13 = 23ms > 14ms. Par AV = 8+5 = 13ms <= 14ms
        obs = env.reset(self._probs(), {"text": True, "audio": True, "visual": True}, 15.0, 5.0, 5.0)
        feas = feasible_actions(obs)
        self.assertIn("ACQUIRE_AV_PAR", feas)

    def test_4_continuation_zero_when_second_impossible(self):
        # With 12ms left after T, ACQUIRE_A (10ms) leaves 2ms -> no continuation
        obs = ObservableState("T", np.array([0.5, 0.3, 0.2]), {"text": True, "audio": True, "visual": True}, 12.0, 5.0, 5.0)
        q = compute_deployable_jov(obs, lambda s, a: 0.2, cost_weight=0.0)
        self.assertAlmostEqual(q["ACQUIRE_A"], 0.2, places=6)

    def test_5_identical_observable_identical_decision(self):
        e1, e2 = DecisionEnvR3(), DecisionEnvR3()
        o1 = e1.reset(self._probs(ta_p=np.array([0.9, 0.05, 0.05])), {"text": True, "audio": True, "visual": True}, 50.0, 5.0, 5.0)
        o2 = e2.reset(self._probs(ta_p=np.array([0.1, 0.8, 0.1])), {"text": True, "audio": True, "visual": True}, 50.0, 5.0, 5.0)
        q1 = compute_deployable_jov(o1, lambda s, a: 0.1)
        q2 = compute_deployable_jov(o2, lambda s, a: 0.1)
        self.assertEqual(q1, q2)

    def test_6_unavailable_modality_infeasible(self):
        obs = ObservableState("T", np.array([0.5, 0.3, 0.2]), {"text": True, "audio": False, "visual": True}, 50.0, 5.0, 5.0)
        feas = feasible_actions(obs)
        self.assertNotIn("ACQUIRE_A", feas)
        self.assertNotIn("ACQUIRE_AV_PAR", feas)

    def test_7_already_incurred_prevents_action(self):
        env = DecisionEnvR3()
        obs = env.reset(self._probs(), {"text": True, "audio": True, "visual": True}, 50.0, 2.3, 0.0)
        # Budget 2.3 - 1.0 (T) = 1.3 left. ACQUIRE_A (1.2) leaves 0.1 < 1.3 (V)
        obs2, done = env.step("ACQUIRE_A")
        self.assertTrue(done)
        self.assertNotIn("ACQUIRE_V", feasible_actions(obs2))

    def test_8_invalid_action_recorded(self):
        env = DecisionEnvR3()
        env.reset(self._probs(), {"text": True, "audio": False, "visual": False}, 50.0, 5.0, 0.0)
        _, done = env.step("ACQUIRE_A")
        self.assertTrue(done)
        self.assertEqual(env.invalid_attempts, ["ACQUIRE_A"])

    def test_9_elapsed_time_not_reset(self):
        env = DecisionEnvR3()
        obs1 = env.reset(self._probs(), {"text": True, "audio": True, "visual": True}, 50.0, 5.0, 5.0)
        self.assertAlmostEqual(obs1.remaining_deadline_ms, 49.0)
        obs2, _ = env.step("ACQUIRE_A")
        self.assertAlmostEqual(obs2.remaining_deadline_ms, 39.0)

    def test_10_hard_budget_not_exceeded(self):
        env = DecisionEnvR3()
        obs = env.reset(self._probs(), {"text": True, "audio": True, "visual": True}, 50.0, 2.0, 0.0)
        # 1.0 left; ACQUIRE_A costs 1.2 -> infeasible
        self.assertEqual(feasible_actions(obs), [])


if __name__ == "__main__":
    unittest.main()
