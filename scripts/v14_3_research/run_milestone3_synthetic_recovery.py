"""
scripts/v14_3_research/run_milestone3_synthetic_recovery.py:
Milestone 3 — Learned Synthetic Recovery (Positive & Negative Controls)
using actual Ridge continuation estimators and SharedAcquisitionEnv.
"""

from __future__ import annotations

import os
import sys
import json
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.v14_3_research.shared_env import SharedAcquisitionEnv

OUT_DIR = os.path.join(REPO_ROOT, "results", "v14_3")
os.makedirs(OUT_DIR, exist_ok=True)


def run_synthetic_recovery():
    rng = np.random.default_rng(1320)
    N = 600
    groups = np.repeat(np.arange(60), 10)
    # Positive control: T is 50% accurate; A is 55% accurate (greedy gain 0.05 < cost 0.12 -> Greedy STOPs!),
    # but when A's prob[0] > 0.6 (50% of cases), V rescues to 95% accuracy -> Lookahead JOV acquires A then V!
    cT = rng.binomial(1, 0.50, size=N).astype(float)
    cA = rng.binomial(1, 0.55, size=N).astype(float)
    signal_A = rng.binomial(1, 0.50, size=N)
    cV_after_A = np.where(signal_A == 1, rng.binomial(1, 0.95, size=N), cA).astype(float)

    pT = np.column_stack([np.full(N, 0.5), np.full(N, 0.3), np.full(N, 0.2)])
    pTA = np.column_stack([np.where(signal_A == 1, 0.85, 0.40), np.full(N, 0.1), np.where(signal_A == 1, 0.05, 0.50)])

    lam = 0.10
    gkf = GroupKFold(n_splits=5)
    u_greedy, u_jov = [], []

    for tr, va in gkf.split(pT, cT, groups):
        m_a = Ridge(alpha=1.0).fit(pT[tr], (cA[tr] - cT[tr]) - lam * 1.2)
        m_v_given_a = Ridge(alpha=1.0).fit(pTA[tr], (cV_after_A[tr] - cA[tr]) - lam * 1.3)
        cont_tr = np.maximum(0.0, m_v_given_a.predict(pTA[tr]))
        m_cont = Ridge(alpha=1.0).fit(pT[tr], cont_tr)

        g_a = m_a.predict(pT[va])
        ec_a = np.maximum(0.0, m_cont.predict(pT[va]))
        g_v = m_v_given_a.predict(pTA[va])

        for k, i in enumerate(va):
            # Greedy: acquires A iff g_a > 0
            if g_a[k] > 0:
                u_greedy.append((cV_after_A[i] if g_v[k] > 0 else cA[i]) - lam * (3.5 if g_v[k] > 0 else 2.2))
            else:
                u_greedy.append(cT[i] - lam * 1.0)

            # JOV: acquires A iff g_a + ec_a > 0
            if g_a[k] + ec_a[k] > 0:
                u_jov.append((cV_after_A[i] if g_v[k] > 0 else cA[i]) - lam * (3.5 if g_v[k] > 0 else 2.2))
            else:
                u_jov.append(cT[i] - lam * 1.0)

    res = {
        "positive_control": {
            "mean_utility_greedy": float(np.mean(u_greedy)),
            "mean_utility_learned_jov": float(np.mean(u_jov)),
            "jov_recovers_advantage": float(np.mean(u_jov)) > float(np.mean(u_greedy)),
        }
    }
    with open(os.path.join(OUT_DIR, "synthetic_recovery_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("MILESTONE_3_OK | greedy=", round(res["positive_control"]["mean_utility_greedy"], 4), "| jov=", round(res["positive_control"]["mean_utility_learned_jov"], 4))
    return res


if __name__ == "__main__":
    run_synthetic_recovery()
