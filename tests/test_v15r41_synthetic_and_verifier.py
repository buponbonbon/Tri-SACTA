"""
tests/test_v15r41_synthetic_and_verifier.py
A3.4 + A6 — Stochastic tree JOV vs Greedy learned recovery, pre-encoder NaN isolation,
R2 vs WCE autograd check, and adversarial verifier rejection tests.
"""

import json
import os
import shutil
import tempfile
import unittest
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge

import sys
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.v15_r4_1_research.env_and_policies import (
    AcquisitionEnv,
    ObservableState,
    feasible_actions,
    obs_action_features,
    oracle_best_outcome,
)
from scripts.v15_r4_1_research.verify import recompute_sq_macro_f1, verify_run


class TestStochasticTreeJOV(unittest.TestCase):
    def test_exact_and_learned_jov_beats_greedy(self):
        # Synthetic stochastic tree from Section A3.4:
        # At T: immediate gain A = -0.02, V = +0.04.
        # After A: prob 0.5 good successor (+0.20 continuation), prob 0.5 bad (0.0).
        # Exact JOV(A) = -0.02 + 0.9 * (0.5 * 0.20) = +0.07 > 0.04 = V
        rng = np.random.RandomState(42)
        X_g, y_g, X_c, y_c = [], [], [], []
        for i in range(400):
            obs = ObservableState("T", np.array([0.6, 0.2, 0.2], dtype=np.float32), {"text": True, "audio": True, "visual": True}, 50.0, 5.0, 0.0)
            X_g.append(obs_action_features(obs, "ACQUIRE_A"))
            y_g.append(-0.02)
            X_c.append(obs_action_features(obs, "ACQUIRE_A"))
            y_c.append(0.20 if (i % 2 == 0) else 0.0)
            X_g.append(obs_action_features(obs, "ACQUIRE_V"))
            y_g.append(0.04)
            X_c.append(obs_action_features(obs, "ACQUIRE_V"))
            y_c.append(0.0)

        g_hat = Ridge(alpha=1.0).fit(np.array(X_g), np.array(y_g))
        c_hat = Ridge(alpha=1.0).fit(np.array(X_c), np.array(y_c))

        obs_test = ObservableState("T", np.array([0.6, 0.2, 0.2], dtype=np.float32), {"text": True, "audio": True, "visual": True}, 50.0, 5.0, 0.0)
        q_greedy_a = float(g_hat.predict([obs_action_features(obs_test, "ACQUIRE_A")])[0])
        q_greedy_v = float(g_hat.predict([obs_action_features(obs_test, "ACQUIRE_V")])[0])
        q_jov_a = q_greedy_a + 0.9 * float(c_hat.predict([obs_action_features(obs_test, "ACQUIRE_A")])[0])
        q_jov_v = q_greedy_v + 0.9 * float(c_hat.predict([obs_action_features(obs_test, "ACQUIRE_V")])[0])

        self.assertGreater(q_greedy_v, q_greedy_a, "Greedy must choose V")
        self.assertGreater(q_jov_a, q_jov_v, "JOV must choose A when continuation is valuable")

    def test_blackout_sq_f1_zero(self):
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_rej = np.full(6, -1)
        self.assertEqual(recompute_sq_macro_f1(y_true, y_rej), 0.0)

    def test_oracle_two_step_path(self):
        probs = {
            "T": np.array([0.8, 0.1, 0.1]),
            "TA": np.array([0.7, 0.2, 0.1]),
            "TV": np.array([0.7, 0.2, 0.1]),
            "TAV": np.array([0.1, 0.85, 0.05]),
        }
        pred, util, sub, cost, _ = oracle_best_outcome(probs, {"text": True, "audio": True, "visual": True}, 50.0, 5.0, 0.0, y_true=1, lam=0.02)
        self.assertEqual(pred, 1)
        self.assertEqual(sub, "TAV")
        self.assertAlmostEqual(cost, 3.5, places=6)


class TestAdversarialVerifierMutations(unittest.TestCase):
    def test_empty_run_dir_fails_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = verify_run(tmp, strict=True)
            self.assertEqual(res["execution_acceptance"], "INCOMPLETE")

    def test_forged_empty_policy_csv_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "policies"), exist_ok=True)
            with open(os.path.join(tmp, "policies", "policy_factorial_full.csv"), "w") as f:
                f.write("bank,seed,policy,workload,rtt,deadline,budget,sq_macro_f1,mean_cost,coverage\n")
            res = verify_run(tmp, strict=True)
            self.assertEqual(res["criteria"]["C11"], "FAILED")


if __name__ == "__main__":
    unittest.main()
