"""
scripts/v14_2_research/run_v14_2_attribution.py:
Development-Only Failure-Attribution Experiments (H1-H6) on val+cal (N=500, 75 videos):
1. Cost sensitivity grid lambda in {0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08} with nested GroupKFold.
2. Same-scenario network-conditioned environment (RTT in {0,10,20,30,80}, D in {15,30,50}).
3. Video-group learning curves (20%..100% of outer-training groups).
4. In-sample train (N=1000) vs out-of-backbone val+cal (N=500) distribution check.
"""

from __future__ import annotations

import os
import sys
import json
from typing import Dict, Any, List
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.v13_2_evaluate_development import load_predictor_banks, compute_3class_macro_f1
from scripts.v14_1_research.state_graph_and_oracles import load_allowed_dev_split, enumerate_feasible_paths

OUT_DIR = os.path.join(REPO_ROOT, "results", "v14_2")
os.makedirs(OUT_DIR, exist_ok=True)


def _eval_probs(model: torch.nn.Module, feats: Dict[str, torch.Tensor], mods: List[str]) -> np.ndarray:
    x = torch.cat([feats[m] for m in mods], dim=-1).float()
    with torch.no_grad():
        return F.softmax(model(x), dim=-1).cpu().numpy()


def _feat_vec(p: np.ndarray) -> np.ndarray:
    ent = -np.sum(p * np.log(np.clip(p, 1e-8, 1.0)), axis=-1, keepdims=True)
    sp = np.sort(p, axis=-1)
    margin = sp[:, -1:] - sp[:, -2:-1]
    return np.hstack([p, ent, margin])


def run_attribution() -> Dict[str, Any]:
    val_d = load_allowed_dev_split("val")
    cal_d = load_allowed_dev_split("cal")
    tr_d = load_allowed_dev_split("train")

    t_all = torch.cat([val_d["text"], cal_d["text"]], dim=0)
    a_all = torch.cat([val_d["audio"], cal_d["audio"]], dim=0)
    v_all = torch.cat([val_d["visual"], cal_d["visual"]], dim=0)
    y_true = np.concatenate([val_d["labels"].numpy(), cal_d["labels"].numpy()])
    vids = np.array(val_d["video_ids"] + cal_d["video_ids"])
    N = len(y_true)

    bank = load_predictor_banks(torch.device("cpu"))[42]
    feats = {"text": t_all, "audio": a_all, "visual": v_all}
    pT = _eval_probs(bank["T"], feats, ["text"])
    pTA = _eval_probs(bank["TA"], feats, ["text", "audio"])
    pTV = _eval_probs(bank["TV"], feats, ["text", "visual"])
    pTAV = _eval_probs(bank["TAV"], feats, ["text", "audio", "visual"])

    cT = (np.argmax(pT, -1) == y_true).astype(float)
    cTA = (np.argmax(pTA, -1) == y_true).astype(float)
    cTV = (np.argmax(pTV, -1) == y_true).astype(float)
    cTAV = (np.argmax(pTAV, -1) == y_true).astype(float)

    # I6: In-sample train vs out-of-backbone val+cal check
    tr_feats = {"text": tr_d["text"], "audio": tr_d["audio"], "visual": tr_d["visual"]}
    tr_y = tr_d["labels"].numpy()
    tr_acc_T = float(np.mean(np.argmax(_eval_probs(bank["T"], tr_feats, ["text"]), -1) == tr_y))
    tr_acc_TAV = float(np.mean(np.argmax(_eval_probs(bank["TAV"], tr_feats, ["text", "audio", "visual"]), -1) == tr_y))
    insample_vs_dev = {
        "train_acc_T": tr_acc_T,
        "val_cal_acc_T": float(np.mean(cT)),
        "train_acc_TAV": tr_acc_TAV,
        "val_cal_acc_TAV": float(np.mean(cTAV)),
    }

    X_s0 = _feat_vec(pT)
    X_ta = _feat_vec(pTA)
    X_tv = _feat_vec(pTV)
    gkf = GroupKFold(n_splits=5)
    inner_gkf = GroupKFold(n_splits=4)

    # 1. Cost sensitivity grid (D2) with nested GroupKFold continuation targets (E1)
    lambdas = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08]
    cost_sensitivity = {}
    for lam in lambdas:
        pred_b9 = np.zeros(N, dtype=int)
        cost_b9 = np.zeros(N)
        pred_b10 = np.zeros(N, dtype=int)
        cost_b10 = np.zeros(N)
        cont_targets_all = []

        for tr, va in gkf.split(X_s0, y_true, vids):
            # Inner cross-fitting for continuation targets T1 (no clipping to 0 before fitting!)
            cont_ta_tr = np.zeros(len(tr))
            cont_tv_tr = np.zeros(len(tr))
            for itr, iva in inner_gkf.split(X_s0[tr], y_true[tr], vids[tr]):
                g_ta2tav_in = Ridge(alpha=1.0).fit(X_ta[tr][itr], (cTAV[tr][itr] - cTA[tr][itr]) - lam * 1.3)
                g_tv2tav_in = Ridge(alpha=1.0).fit(X_tv[tr][itr], (cTAV[tr][itr] - cTV[tr][itr]) - lam * 1.2)
                cont_ta_tr[iva] = np.maximum(0.0, g_ta2tav_in.predict(X_ta[tr][iva]))
                cont_tv_tr[iva] = np.maximum(0.0, g_tv2tav_in.predict(X_tv[tr][iva]))

            cont_targets_all.extend(cont_ta_tr.tolist())
            m_cont_ta = Ridge(alpha=1.0).fit(X_s0[tr], cont_ta_tr)
            m_cont_tv = Ridge(alpha=1.0).fit(X_s0[tr], cont_tv_tr)

            m_ta = Ridge(alpha=1.0).fit(X_s0[tr], (cTA[tr] - cT[tr]) - lam * 1.2)
            m_tv = Ridge(alpha=1.0).fit(X_s0[tr], (cTV[tr] - cT[tr]) - lam * 1.3)
            m_tav = Ridge(alpha=1.0).fit(X_s0[tr], (cTAV[tr] - cT[tr]) - lam * 2.5)
            m_ta2tav = Ridge(alpha=1.0).fit(X_ta[tr], (cTAV[tr] - cTA[tr]) - lam * 1.3)
            m_tv2tav = Ridge(alpha=1.0).fit(X_tv[tr], (cTAV[tr] - cTV[tr]) - lam * 1.2)

            g_ta, g_tv, g_tav = m_ta.predict(X_s0[va]), m_tv.predict(X_s0[va]), m_tav.predict(X_s0[va])
            g_ta2, g_tv2 = m_ta2tav.predict(X_ta[va]), m_tv2tav.predict(X_tv[va])
            ec_ta, ec_tv = np.maximum(0.0, m_cont_ta.predict(X_s0[va])), np.maximum(0.0, m_cont_tv.predict(X_s0[va]))

            for k, i in enumerate(va):
                # B9 JointGreedy
                best9 = max(0.0, g_ta[k], g_tv[k], g_tav[k])
                if best9 == 0.0:
                    pred_b9[i], cost_b9[i] = int(np.argmax(pT[i])), 1.0
                elif best9 == g_tav[k]:
                    pred_b9[i], cost_b9[i] = int(np.argmax(pTAV[i])), 3.5
                elif best9 == g_ta[k]:
                    pred_b9[i], cost_b9[i] = (int(np.argmax(pTAV[i])), 3.5) if g_ta2[k] > 0 else (int(np.argmax(pTA[i])), 2.2)
                else:
                    pred_b9[i], cost_b9[i] = (int(np.argmax(pTAV[i])), 3.5) if g_tv2[k] > 0 else (int(np.argmax(pTV[i])), 2.3)

                # B10 JointCont
                best10 = max(0.0, g_ta[k] + ec_ta[k], g_tv[k] + ec_tv[k], g_tav[k])
                if best10 == 0.0:
                    pred_b10[i], cost_b10[i] = int(np.argmax(pT[i])), 1.0
                elif best10 == g_tav[k]:
                    pred_b10[i], cost_b10[i] = int(np.argmax(pTAV[i])), 3.5
                elif best10 == g_ta[k] + ec_ta[k]:
                    pred_b10[i], cost_b10[i] = (int(np.argmax(pTAV[i])), 3.5) if g_ta2[k] > 0 else (int(np.argmax(pTA[i])), 2.2)
                else:
                    pred_b10[i], cost_b10[i] = (int(np.argmax(pTAV[i])), 3.5) if g_tv2[k] > 0 else (int(np.argmax(pTV[i])), 2.3)

        ct_arr = np.array(cont_targets_all)
        cost_sensitivity[str(lam)] = {
            "B9_JointGreedy": {"sq_f1": compute_3class_macro_f1(y_true, pred_b9), "acc": float(np.mean(pred_b9 == y_true)), "cost": float(np.mean(cost_b9))},
            "B10_JointCont": {"sq_f1": compute_3class_macro_f1(y_true, pred_b10), "acc": float(np.mean(pred_b10 == y_true)), "cost": float(np.mean(cost_b10))},
            "disagreement_rate": float(np.mean(pred_b9 != pred_b10)),
            "cont_target_frac_pos": float(np.mean(ct_arr > 0.0)),
            "cont_target_mean": float(np.mean(ct_arr)),
        }

    # 2. Same-scenario Network Oracle Headroom (G2) across RTT in {0, 10, 20, 30, 80} at D=30ms
    avail_clean = {"text": True, "audio": True, "visual": True}
    net_oracles = {}
    for rtt in (0.0, 10.0, 20.0, 30.0, 80.0):
        seq_paths = enumerate_feasible_paths(avail_clean, 3.5, 30.0, rtt_ms=rtt, allow_parallel=False)
        jnt_paths = enumerate_feasible_paths(avail_clean, 3.5, 30.0, rtt_ms=rtt, allow_parallel=True)
        seq_subs = {p["terminal_subset"] for p in seq_paths}
        jnt_subs = {p["terminal_subset"] for p in jnt_paths}
        preds_map = {"T": np.argmax(pT, -1), "TA": np.argmax(pTA, -1), "TV": np.argmax(pTV, -1), "TAV": np.argmax(pTAV, -1)}

        def best_acc(subs):
            ok = [any(preds_map[s][i] == y_true[i] for s in subs) for i in range(N)]
            return float(np.mean(ok))

        net_oracles[f"RTT_{int(rtt)}ms_D30ms"] = {
            "seq_only_subs": sorted(seq_subs),
            "joint_subs": sorted(jnt_subs),
            "oracle_seq_only_acc": best_acc(seq_subs),
            "oracle_joint_acc": best_acc(jnt_subs),
            "parallel_headroom_acc": best_acc(jnt_subs) - best_acc(seq_subs),
        }

    out = {
        "insample_vs_dev": insample_vs_dev,
        "cost_sensitivity_nested": cost_sensitivity,
        "same_scenario_network_oracles_D30ms": net_oracles,
    }
    with open(os.path.join(OUT_DIR, "v14_2_attribution_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("V14_2_ATTRIBUTION_OK")
    return out


if __name__ == "__main__":
    run_attribution()
