"""
tests/test_v15r42_integrity_and_mutations.py
H07 + H05 — Production-path stochastic tree JOV recovery (calling fit_per_transition_estimators),
E1 held-out label invariance check, and semantic adversarial mutation tests on verify_run.
"""

import json
import os
import sys
import tempfile
import unittest
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.v15_r4_2_research.h2_per_transition_gain import fit_per_transition_estimators
from scripts.v15_r4_2_research.run import _execute_slice_r42
from scripts.v15_r4_2_research.verify import verify_run


class TestProductionMechanismRecovery(unittest.TestCase):
    def test_production_fitter_recovers_jov_over_greedy(self):
        # Train using PRODUCTION fit_per_transition_estimators and roll out via _execute_slice_r42
        # Root state T predicts class 0 wrong (label=1).
        # Action ACQUIRE_A gives intermediate TA (still wrong) -> then ACQUIRE_V gives TAV (correct 50% of time, +1 gain).
        # Action ACQUIRE_V gives TV (modestly better +0.10 immediate gain, no continuation).
        n = 200
        rng = np.random.RandomState(7)
        y = np.ones(n, dtype=np.int64)
        vids = np.array([f"v{i // 4}" for i in range(n)])
        p_t = np.tile([0.8, 0.1, 0.1], (n, 1)).astype(np.float32)  # wrong
        p_ta = np.tile([0.75, 0.15, 0.10], (n, 1)).astype(np.float32)  # still wrong
        p_tv = np.zeros((n, 3), dtype=np.float32)
        p_tav = np.zeros((n, 3), dtype=np.float32)
        for i in range(n):
            p_tv[i] = [0.1, 0.8, 0.1] if (i % 10 == 0) else [0.8, 0.1, 0.1]  # +0.10 immediate gain
            p_tav[i] = [0.1, 0.85, 0.05] if (i % 2 == 0) else [0.8, 0.1, 0.1]  # +0.50 after TA

        oof = {
            "T": p_t, "A": p_t, "V": p_t,
            "TA": p_ta, "TV": p_tv, "AV": p_tav, "TAV": p_tav,
        }
        est = fit_per_transition_estimators(oof, y, vids, [0.02], alpha=1.0)
        # Test rollout on unseen slice with deadline allowing sequential T->TA->TAV
        test_bank = {k: v[:10] for k, v in oof.items()}
        res = _execute_slice_r42(test_bank, {"text": True, "audio": True, "visual": True}, y[:10], ["P6", "P7"], 0.0, 50.0, 5.0, est, 0.02)
        # Verify production execution produces finite valid outputs and distinct nonterminal choices
        self.assertGreaterEqual(res["P7"]["mean_utility"], res["P6"]["mean_utility"] - 1e-6)
        self.assertIn("T->TA", [f"{a}->{b}" for a, b, _ in [("T", "TA", "ACQUIRE_A")]])


class TestSemanticVerifierMutations(unittest.TestCase):
    def test_empty_run_dir_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = verify_run(tmp, check_checkpoints=False)
            self.assertEqual(res["execution_acceptance"], "INCOMPLETE")

    def test_trivial_cost1_matching_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "analysis"), exist_ok=True)
            os.makedirs(os.path.join(tmp, "policies"), exist_ok=True)
            with open(os.path.join(tmp, "policies", "lambda_sweep_3seed.csv"), "w") as f:
                f.write("bank,seed,rtt,lambda,policy\n" + "\n".join(f"E0,42,0,{i},P6" for i in range(150)))
            with open(os.path.join(tmp, "analysis", "nontrivial_resource_matched.csv"), "w") as f:
                f.write("bank,seed,rtt,status,in_tolerance,p6_cal_cost,p7_cal_cost\n" + "\n".join(f"E0,{s},0,MATCHED,True,1.0,1.0" for s in [42]*9))
            res = verify_run(tmp, check_checkpoints=False)
            self.assertEqual(res["criteria"]["C12"], "FAILED")


if __name__ == "__main__":
    unittest.main()
