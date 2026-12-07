"""
tests/test_v15r42_integrity_and_mutations.py
H07 + H05 - Production-path stochastic tree JOV recovery (calling fit_per_transition_estimators),
strict P7 > P6 unseen split advantage, and semantic adversarial mutation tests on verify_run.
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


def _onehot_prob(cls: int, hi: float) -> list[float]:
    lo = (1.0 - hi) / 2.0
    v = [lo, lo, lo]
    v[cls] = hi
    return v


def _make_sequential_tree_bank(n: int, seed_offset: int) -> tuple[dict, np.ndarray, np.ndarray]:
    """
    Synthetic 3-class DAG where sequential depth-2 acquisition (P7) strictly beats
    myopic 1-step greedy (P6) at lam=0.42 on an unseen split:
    - T is wrong (0% acc -> immediately stops if greedy).
    - T->TA rescues 30% of samples (acc=0.30, immediate net 0.30 - 0.42*1.0 = -0.12 < 0 -> rejected by P6).
    - T->TV rescues 20% (immediate net 0.20 - 0.42*1.5 = -0.43 < 0 -> rejected by P6).
    - T->TAV (parallel BOTH) gets 100% acc (immediate net 1.00 - 0.42*2.5 = -0.05 < 0 -> rejected by P6).
    - Sequential P7 sees TA's positive continuation on the remaining 70% hard samples (1.0 - 0.42*1.5 = +0.37),
      chooses T->TA, stops early on easy 30% (cost 2.0), and acquires V on hard 70% (cost 3.5),
      strictly outperforming P6 in both SQ-macro-F1 and utility.
    """
    y = np.array([i % 3 for i in range(n)], dtype=np.int64)
    vids = np.array([f"vid_{seed_offset}_{i // 4}" for i in range(n)])
    p_t = np.array([_onehot_prob((int(y[i]) + 1) % 3, 0.85) for i in range(n)], dtype=np.float32)
    p_ta = np.zeros((n, 3), dtype=np.float32)
    p_tv = np.zeros((n, 3), dtype=np.float32)
    p_tav = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        yi = int(y[i])
        wi = (yi + 1) % 3
        p_ta[i] = _onehot_prob(yi, 0.90) if (i % 10 < 3) else _onehot_prob(wi, 0.80)
        p_tv[i] = _onehot_prob(yi, 0.90) if (i % 10 < 2) else _onehot_prob(wi, 0.85)
        p_tav[i] = _onehot_prob(yi, 0.90)
    bank = {"T": p_t, "A": p_t, "V": p_t, "TA": p_ta, "TV": p_tv, "AV": p_tav, "TAV": p_tav}
    return bank, y, vids


class TestProductionMechanismRecovery(unittest.TestCase):
    def test_production_fitter_recovers_jov_over_greedy(self):
        oof, y_tr, vids_tr = _make_sequential_tree_bank(n=240, seed_offset=1)
        est = fit_per_transition_estimators(oof, y_tr, vids_tr, [0.42], alpha=0.5)

        unseen_bank, y_te, _ = _make_sequential_tree_bank(n=60, seed_offset=2)
        res = _execute_slice_r42(
            unseen_bank,
            {"text": True, "audio": True, "visual": True},
            y_te,
            ["P6", "P7"],
            rtt=0.0,
            dl=50.0,
            bud=5.0,
            est_bundle=est,
            lam=0.42,
        )
        # Strict superiority of learned sequential P7 over myopic 1-step greedy P6 on unseen split
        self.assertGreater(res["P7"]["mean_utility"], res["P6"]["mean_utility"] + 0.05)
        self.assertGreater(res["P7"]["sq_macro_f1"], res["P6"]["sq_macro_f1"] + 0.50)
        self.assertEqual(set(np.unique(res["P6"]["term_sub"]).tolist()), {0})  # P6 stops at T
        self.assertEqual(set(np.unique(res["P7"]["term_sub"]).tolist()), {3, 6})  # P7 visits TA (easy) and TAV (hard)


class TestSemanticVerifierMutations(unittest.TestCase):
    def test_empty_run_dir_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = verify_run(tmp, check_checkpoints=False)
            self.assertEqual(res["execution_acceptance"], "INCOMPLETE")

    def test_pending_defect_register_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "protocol"), exist_ok=True)
            os.makedirs(os.path.join(tmp, "audit"), exist_ok=True)
            with open(os.path.join(tmp, "protocol", "frozen_amendment.json"), "w") as f:
                json.dump({"ok": True}, f)
            with open(os.path.join(tmp, "audit", "defect_register.json"), "w") as f:
                json.dump({"defects": [{"id": f"H0{i}", "status": "PENDING_R4_2"} for i in range(1, 8)]}, f)
            res = verify_run(tmp, check_checkpoints=False)
            self.assertEqual(res["criteria"]["C01"], "FAILED")

    def test_stale_e9_claim_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "analysis"), exist_ok=True)
            os.makedirs(os.path.join(tmp, "predictors"), exist_ok=True)
            with open(os.path.join(tmp, "predictors", "transition_metrics.csv"), "w") as f:
                f.write(
                    "config,seed,edge,rescue,harm,net_delta_acc\n"
                    "E9_GatedResidualR2,42,T->TAV,0.090667,0.092,-0.001333\n"
                    "E9_GatedResidualR2,100,T->TAV,0.090667,0.092,-0.001333\n"
                    "E9_GatedResidualR2,2026,T->TAV,0.090667,0.092,-0.001333\n"
                )
            # Deliberately forge retracted R4.1 E9 rescue=0.084
            with open(os.path.join(tmp, "analysis", "exact_t_to_tav_summary.json"), "w") as f:
                json.dump({"E9_GatedResidualR2": {"rescue": 0.084, "harm": 0.076}}, f)
            res = verify_run(tmp, check_checkpoints=False)
            self.assertEqual(res["criteria"]["C05"], "FAILED")

    def test_trivial_cost1_matching_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "analysis"), exist_ok=True)
            os.makedirs(os.path.join(tmp, "policies"), exist_ok=True)
            with open(os.path.join(tmp, "policies", "lambda_sweep_3seed.csv"), "w") as f:
                f.write("bank,seed,rtt,lambda,policy\n" + "\n".join(f"E0,42,0,{i},P6" for i in range(150)))
            with open(os.path.join(tmp, "analysis", "nontrivial_resource_matched.csv"), "w") as f:
                f.write("bank,seed,rtt,status,in_tolerance,p6_cal_cost,p7_cal_cost\n" + "\n".join(f"E0,{s},0,MATCHED,True,1.0,1.0" for s in [42] * 9))
            res = verify_run(tmp, check_checkpoints=False)
            self.assertEqual(res["criteria"]["C12"], "FAILED")


if __name__ == "__main__":
    unittest.main()
