"""
scripts/v15_r4_2_research/h2_per_transition_gain.py
H2 — Per-transition immediate gain g_hat[edge](o_src) across all 7 legal transitions
and cross-fitted context-aware feasible continuation c_hat[edge, lam](o_src, context).
No cal data/labels touched. Supports both production training/inference and synthetic tests.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from scripts.v15_r4_1_research.env_and_policies import ACTION_COSTS, ACTION_LATENCY, TRANSITIONS

LEGAL_EDGES = [
    ("T", "TA", "ACQUIRE_A"),
    ("T", "TV", "ACQUIRE_V"),
    ("T", "TAV", "ACQUIRE_AV_PAR"),
    ("TA", "TAV", "ACQUIRE_V"),
    ("TV", "TAV", "ACQUIRE_A"),
    ("A", "AV", "ACQUIRE_V"),
    ("V", "AV", "ACQUIRE_A"),
]


def obs_state_vector(probs: np.ndarray, avail_audio: bool, avail_visual: bool) -> np.ndarray:
    """Observable current-state feature vector strictly free of hidden future info or labels."""
    p = np.asarray(probs, dtype=np.float32)
    sp = np.sort(p)
    ent = float(-np.sum(p * np.log(np.clip(p, 1e-8, 1.0))))
    margin = float(sp[-1] - sp[-2])
    return np.array([p[0], p[1], p[2], ent, margin, float(avail_audio), float(avail_visual)], dtype=np.float32)


def batch_obs_vectors(probs_2d: np.ndarray, avail_audio: bool, avail_visual: bool) -> np.ndarray:
    sp = np.sort(probs_2d, axis=-1)
    ent = -np.sum(probs_2d * np.log(np.clip(probs_2d, 1e-8, 1.0)), axis=-1, keepdims=True)
    margin = sp[:, -1:] - sp[:, -2:-1]
    n = len(probs_2d)
    aa = np.full((n, 1), float(avail_audio), dtype=np.float32)
    av = np.full((n, 1), float(avail_visual), dtype=np.float32)
    return np.hstack([probs_2d.astype(np.float32), ent.astype(np.float32), margin.astype(np.float32), aa, av])


def fit_per_transition_estimators(oof_bank: dict, y_true: np.ndarray, video_ids: np.ndarray, lambdas: list[float], alpha: float = 10.0) -> dict:
    """Fit separate Ridge gain model per transition edge and cross-fitted continuation per root action x lambda."""
    n = len(y_true)
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(y_true, y_true, video_ids))

    # 1. Fit per-transition immediate gain g_hat[(src, act)] across ALL 7 legal transitions
    g_models = {}
    edge_X = {}
    edge_y = {}
    for src, dst, act in LEGAL_EDGES:
        X = batch_obs_vectors(oof_bank[src], True, True)
        c_src = (np.argmax(oof_bank[src], axis=-1) == y_true).astype(np.float32)
        c_dst = (np.argmax(oof_bank[dst], axis=-1) == y_true).astype(np.float32)
        yg = c_dst - c_src
        edge_X[(src, act)] = X
        edge_y[(src, act)] = yg
        reg = Ridge(alpha=alpha).fit(X, yg)
        g_models[(src, act)] = {
            "coef": reg.coef_.astype(np.float32),
            "intercept": float(reg.intercept_),
            "support_n": int(n),
            "mean_target": float(np.mean(yg)),
        }

    # 2. Cross-fit TA->TAV and TV->TAV gains so continuation targets at T never leak held-out group labels
    oof_next_ta = np.zeros(n, dtype=np.float32)
    oof_next_tv = np.zeros(n, dtype=np.float32)
    X_ta, y_ta = edge_X[("TA", "ACQUIRE_V")], edge_y[("TA", "ACQUIRE_V")]
    X_tv, y_tv = edge_X[("TV", "ACQUIRE_A")], edge_y[("TV", "ACQUIRE_A")]

    for tr_idx, te_idx in folds:
        m_ta = Ridge(alpha=alpha).fit(X_ta[tr_idx], y_ta[tr_idx])
        m_tv = Ridge(alpha=alpha).fit(X_tv[tr_idx], y_tv[tr_idx])
        oof_next_ta[te_idx] = np.clip(X_ta[te_idx] @ m_ta.coef_ + m_ta.intercept_, -1.0, 1.0)
        oof_next_tv[te_idx] = np.clip(X_tv[te_idx] @ m_tv.coef_ + m_tv.intercept_, -1.0, 1.0)

    X_root = batch_obs_vectors(oof_bank["T"], True, True)
    c_models = {}
    for lam in lambdas:
        lam_k = round(float(lam), 6)
        v_ta = np.maximum(0.0, oof_next_ta - lam * ACTION_COSTS["ACQUIRE_V"])
        v_tv = np.maximum(0.0, oof_next_tv - lam * ACTION_COSTS["ACQUIRE_A"])
        reg_a = Ridge(alpha=alpha).fit(X_root, v_ta)
        reg_v = Ridge(alpha=alpha).fit(X_root, v_tv)
        c_models[(lam_k, "T", "ACQUIRE_A")] = {"coef": reg_a.coef_.astype(np.float32), "intercept": float(reg_a.intercept_)}
        c_models[(lam_k, "T", "ACQUIRE_V")] = {"coef": reg_v.coef_.astype(np.float32), "intercept": float(reg_v.intercept_)}

    return {"g_models": g_models, "c_models": c_models, "alpha": alpha}
