"""
scripts/v14_1_research/learnability_and_probes.py:
Stage H (Grouped Learnability F0-F5 + Negative Controls), Stage I (Continuation Value),
and Stage J (Bounded Decision-Policy Probes P0-P7) on val+cal (N=500, 75 video clusters).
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.loader import SUBSET_METADATA
from scripts.v13_2_evaluate_development import load_predictor_banks, compute_3class_macro_f1
from scripts.v13_2_run_phase2_holdout import build_workloads_from_tensors
from scripts.v14_1_research.state_graph_and_oracles import load_allowed_dev_split, OUT_DIR


def _eval_probs(model: torch.nn.Module, feats: Dict[str, torch.Tensor], mods: List[str]) -> np.ndarray:
    x = torch.cat([feats[m] for m in mods], dim=-1).float()
    with torch.no_grad():
        return F.softmax(model(x), dim=-1).cpu().numpy()


def run_learnability_and_probes() -> Dict[str, Any]:
    val_d = load_allowed_dev_split("val")
    cal_d = load_allowed_dev_split("cal")
    t_all = torch.cat([val_d["text"], cal_d["text"]], dim=0)
    a_all = torch.cat([val_d["audio"], cal_d["audio"]], dim=0)
    v_all = torch.cat([val_d["visual"], cal_d["visual"]], dim=0)
    y_true = np.concatenate([val_d["labels"].numpy(), cal_d["labels"].numpy()])
    vids = np.array(val_d["video_ids"] + cal_d["video_ids"])
    N = len(y_true)

    workloads = build_workloads_from_tensors(t_all, a_all, v_all)
    bank = load_predictor_banks(torch.device("cpu"))[42]

    # Use CLEAN_MULTIMODAL + TEXT_EMBEDDING_NOISE + INTERMITTENT_MISSINGNESS on val+cal
    rows_X_p, rows_zT, rows_y, rows_g = [], [], [], []
    probs_clean = {}
    for w_name in ("CLEAN_MULTIMODAL", "TEXT_EMBEDDING_NOISE", "INTERMITTENT_MISSINGNESS"):
        wl = workloads[w_name]
        feats = {"text": wl["text"], "audio": wl["audio"], "visual": wl["visual"]}
        pT = _eval_probs(bank["T"], feats, ["text"])
        pTA = _eval_probs(bank["TA"], feats, ["text", "audio"])
        pTV = _eval_probs(bank["TV"], feats, ["text", "visual"])
        pTAV = _eval_probs(bank["TAV"], feats, ["text", "audio", "visual"])
        if w_name == "CLEAN_MULTIMODAL":
            probs_clean = {"T": pT, "TA": pTA, "TV": pTV, "TAV": pTAV}

        cT = (np.argmax(pT, -1) == y_true)
        cTA = (np.argmax(pTA, -1) == y_true)
        cTV = (np.argmax(pTV, -1) == y_true)
        cTAV = (np.argmax(pTAV, -1) == y_true)

        for i in range(N):
            av_a = bool(wl["modality_mask"]["audio"][i])
            av_v = bool(wl["modality_mask"]["visual"][i])
            av_t = bool(wl["modality_mask"]["text"][i])
            if not av_t:
                continue
            rows_X_p.append(pT[i])
            rows_zT.append(wl["text"][i].numpy())
            rows_g.append(vids[i])
            rows_y.append({
                "T->TA_res": int((not cT[i]) and cTA[i]) if av_a else -1,
                "T->TA_harm": int(cT[i] and (not cTA[i])) if av_a else -1,
                "T->TV_res": int((not cT[i]) and cTV[i]) if av_v else -1,
                "T->TV_harm": int(cT[i] and (not cTV[i])) if av_v else -1,
                "T->TAV_res": int((not cT[i]) and cTAV[i]) if (av_a and av_v) else -1,
                "T->TAV_harm": int(cT[i] and (not cTAV[i])) if (av_a and av_v) else -1,
            })

    P_mat = np.array(rows_X_p)
    Z_mat = np.array(rows_zT)
    G_arr = np.array(rows_g)

    maxp = np.max(P_mat, axis=-1, keepdims=True)
    pred_cls = np.argmax(P_mat, axis=-1)
    onehot_cls = np.eye(3)[pred_cls]
    ent = -np.sum(P_mat * np.log(np.clip(P_mat, 1e-8, 1.0)), axis=-1, keepdims=True)
    sp = np.sort(P_mat, axis=-1)
    margin = sp[:, -1:] - sp[:, -2:-1]

    gkf = GroupKFold(n_splits=5)
    learnability = {}
    for target_key in ("T->TA_res", "T->TA_harm", "T->TV_res", "T->TV_harm", "T->TAV_res", "T->TAV_harm"):
        y_all = np.array([r[target_key] for r in rows_y])
        mask = (y_all >= 0)
        y_t = y_all[mask]
        g_t = G_arr[mask]
        P_t, Z_t = P_mat[mask], Z_mat[mask]
        F1 = maxp[mask]
        F2 = np.hstack([maxp[mask], onehot_cls[mask]])
        F3 = P_t
        F4 = np.hstack([P_t, ent[mask], margin[mask]])

        oof = {k: np.zeros(len(y_t)) for k in ("F0", "F1", "F2", "F3", "F4", "F5_pca4", "NEG_SHUF")}
        rng = np.random.default_rng(1320)
        y_shuf = rng.permutation(y_t)
        for tr, va in gkf.split(F1, y_t, g_t):
            oof["F0"][va] = float(np.mean(y_t[tr]))
            for name, X_feat in (("F1", F1), ("F2", F2), ("F3", F3), ("F4", F4)):
                clf = LogisticRegression(max_iter=500).fit(X_feat[tr], y_t[tr])
                oof[name][va] = clf.predict_proba(X_feat[va])[:, 1]
            pca = PCA(n_components=4, random_state=1320).fit(Z_t[tr])
            F5_tr = np.hstack([F4[tr], pca.transform(Z_t[tr])])
            F5_va = np.hstack([F4[va], pca.transform(Z_t[va])])
            oof["F5_pca4"][va] = LogisticRegression(max_iter=500).fit(F5_tr, y_t[tr]).predict_proba(F5_va)[:, 1]
            oof["NEG_SHUF"][va] = LogisticRegression(max_iter=500).fit(F4[tr], y_shuf[tr]).predict_proba(F4[va])[:, 1]

        res_t = {"pos_count": int(np.sum(y_t)), "total_count": int(len(y_t)), "prevalence": float(np.mean(y_t))}
        for name, preds in oof.items():
            res_t[name] = {
                "auroc": float(roc_auc_score(y_t if name != "NEG_SHUF" else y_shuf, preds)),
                "pr_auc": float(average_precision_score(y_t if name != "NEG_SHUF" else y_shuf, preds)),
                "brier": float(brier_score_loss(y_t if name != "NEG_SHUF" else y_shuf, preds)),
            }
        learnability[target_key] = res_t

    # Bounded Probes P0-P7 on CLEAN_MULTIMODAL (val+cal, N=500, 75 videos, 5-fold GroupKFold)
    pT, pTA, pTV, pTAV = probs_clean["T"], probs_clean["TA"], probs_clean["TV"], probs_clean["TAV"]
    cT = (np.argmax(pT, -1) == y_true).astype(int)
    cTA = (np.argmax(pTA, -1) == y_true).astype(int)
    cTV = (np.argmax(pTV, -1) == y_true).astype(int)
    cTAV = (np.argmax(pTAV, -1) == y_true).astype(int)
    vids_clean = np.array(val_d["video_ids"] + cal_d["video_ids"])

    # Out-of-fold probes P4 (greedy direct gain), P5 (flexible seq), P6 (joint seq-par greedy), P7 (joint + continuation)
    preds_p = {k: np.zeros(N, dtype=int) for k in ("P0_Text", "P1_OneShot_0.55", "P2_Seq_0.55_0.45", "P4_Greedy", "P5_FlexSeq", "P6_JointGreedy", "P7_JointCont")}
    costs_p = {k: np.zeros(N) for k in preds_p}

    preds_p["P0_Text"] = np.argmax(pT, -1)
    costs_p["P0_Text"] = np.ones(N) * 1.0

    for i in range(N):
        confT = float(np.max(pT[i]))
        if confT >= 0.55:
            preds_p["P1_OneShot_0.55"][i] = int(np.argmax(pT[i]))
            costs_p["P1_OneShot_0.55"][i] = 1.0
            preds_p["P2_Seq_0.55_0.45"][i] = int(np.argmax(pT[i]))
            costs_p["P2_Seq_0.55_0.45"][i] = 1.0
        else:
            preds_p["P1_OneShot_0.55"][i] = int(np.argmax(pTAV[i]))
            costs_p["P1_OneShot_0.55"][i] = 3.5
            if float(np.max(pTA[i])) >= 0.45:
                preds_p["P2_Seq_0.55_0.45"][i] = int(np.argmax(pTA[i]))
                costs_p["P2_Seq_0.55_0.45"][i] = 2.2
            else:
                preds_p["P2_Seq_0.55_0.45"][i] = int(np.argmax(pTAV[i]))
                costs_p["P2_Seq_0.55_0.45"][i] = 3.5

    # Out-of-group fitted value estimators for P4-P7 (lambda_c = 0.02 per cost unit)
    lam = 0.02
    X_s0 = np.hstack([pT, -np.sum(pT * np.log(np.clip(pT, 1e-8, 1.0)), axis=-1, keepdims=True)])
    X_ta = np.hstack([pTA, -np.sum(pTA * np.log(np.clip(pTA, 1e-8, 1.0)), axis=-1, keepdims=True)])
    X_tv = np.hstack([pTV, -np.sum(pTV * np.log(np.clip(pTV, 1e-8, 1.0)), axis=-1, keepdims=True)])

    for tr, va in gkf.split(X_s0, y_true, vids_clean):
        # Immediate gain binary targets (>0 net gain) via logistic regression on out-of-fold splits
        m_ta = LogisticRegression(max_iter=500).fit(X_s0[tr], (cTA[tr] > cT[tr]).astype(int))
        m_tv = LogisticRegression(max_iter=500).fit(X_s0[tr], (cTV[tr] > cT[tr]).astype(int))
        m_tav = LogisticRegression(max_iter=500).fit(X_s0[tr], (cTAV[tr] > cT[tr]).astype(int))
        m_ta_h = LogisticRegression(max_iter=500).fit(X_s0[tr], (cTA[tr] < cT[tr]).astype(int))
        m_tv_h = LogisticRegression(max_iter=500).fit(X_s0[tr], (cTV[tr] < cT[tr]).astype(int))
        m_tav_h = LogisticRegression(max_iter=500).fit(X_s0[tr], (cTAV[tr] < cT[tr]).astype(int))

        # Continuation stage models
        m_ta2tav = LogisticRegression(max_iter=500).fit(X_ta[tr], (cTAV[tr] > cTA[tr]).astype(int))
        m_ta2tav_h = LogisticRegression(max_iter=500).fit(X_ta[tr], (cTAV[tr] < cTA[tr]).astype(int))
        m_tv2tav = LogisticRegression(max_iter=500).fit(X_tv[tr], (cTAV[tr] > cTV[tr]).astype(int))
        m_tv2tav_h = LogisticRegression(max_iter=500).fit(X_tv[tr], (cTAV[tr] < cTV[tr]).astype(int))

        # Out-of-fold predicted continuation value from S0 (Stage I requirement: no future features!)
        cont_ta_tr = np.maximum(0.0, (m_ta2tav.predict_proba(X_ta[tr])[:, 1] - m_ta2tav_h.predict_proba(X_ta[tr])[:, 1]) - lam * 1.3)
        cont_tv_tr = np.maximum(0.0, (m_tv2tav.predict_proba(X_tv[tr])[:, 1] - m_tv2tav_h.predict_proba(X_tv[tr])[:, 1]) - lam * 1.2)
        m_cont_ta = Ridge(alpha=1.0).fit(X_s0[tr], cont_ta_tr)
        m_cont_tv = Ridge(alpha=1.0).fit(X_s0[tr], cont_tv_tr)

        g_ta = m_ta.predict_proba(X_s0[va])[:, 1] - m_ta_h.predict_proba(X_s0[va])[:, 1] - lam * 1.2
        g_tv = m_tv.predict_proba(X_s0[va])[:, 1] - m_tv_h.predict_proba(X_s0[va])[:, 1] - lam * 1.3
        g_tav = m_tav.predict_proba(X_s0[va])[:, 1] - m_tav_h.predict_proba(X_s0[va])[:, 1] - lam * 2.5

        g_ta2tav = m_ta2tav.predict_proba(X_ta[va])[:, 1] - m_ta2tav_h.predict_proba(X_ta[va])[:, 1] - lam * 1.3
        g_tv2tav = m_tv2tav.predict_proba(X_tv[va])[:, 1] - m_tv2tav_h.predict_proba(X_tv[va])[:, 1] - lam * 1.2
        e_cont_ta = np.maximum(0.0, m_cont_ta.predict(X_s0[va]))
        e_cont_tv = np.maximum(0.0, m_cont_tv.predict(X_s0[va]))

        for idx_k, i in enumerate(va):
            # P4 Greedy (fixed T->TA)
            if g_ta[idx_k] > 0:
                preds_p["P4_Greedy"][i] = int(np.argmax(pTA[i]))
                costs_p["P4_Greedy"][i] = 2.2
            else:
                preds_p["P4_Greedy"][i] = int(np.argmax(pT[i]))
                costs_p["P4_Greedy"][i] = 1.0

            # P5 FlexSeq (T -> TA or TV -> TAV)
            if max(g_ta[idx_k], g_tv[idx_k]) <= 0:
                preds_p["P5_FlexSeq"][i], costs_p["P5_FlexSeq"][i] = int(np.argmax(pT[i])), 1.0
            elif g_ta[idx_k] >= g_tv[idx_k]:
                if g_ta2tav[idx_k] > 0:
                    preds_p["P5_FlexSeq"][i], costs_p["P5_FlexSeq"][i] = int(np.argmax(pTAV[i])), 3.5
                else:
                    preds_p["P5_FlexSeq"][i], costs_p["P5_FlexSeq"][i] = int(np.argmax(pTA[i])), 2.2
            else:
                if g_tv2tav[idx_k] > 0:
                    preds_p["P5_FlexSeq"][i], costs_p["P5_FlexSeq"][i] = int(np.argmax(pTAV[i])), 3.5
                else:
                    preds_p["P5_FlexSeq"][i], costs_p["P5_FlexSeq"][i] = int(np.argmax(pTV[i])), 2.3

            # P6 JointGreedy (includes TAV_PAR)
            best_g = max(0.0, g_ta[idx_k], g_tv[idx_k], g_tav[idx_k])
            if best_g == 0.0:
                preds_p["P6_JointGreedy"][i], costs_p["P6_JointGreedy"][i] = int(np.argmax(pT[i])), 1.0
            elif best_g == g_tav[idx_k]:
                preds_p["P6_JointGreedy"][i], costs_p["P6_JointGreedy"][i] = int(np.argmax(pTAV[i])), 3.5
            elif best_g == g_ta[idx_k]:
                preds_p["P6_JointGreedy"][i], costs_p["P6_JointGreedy"][i] = (int(np.argmax(pTAV[i])), 3.5) if g_ta2tav[idx_k] > 0 else (int(np.argmax(pTA[i])), 2.2)
            else:
                preds_p["P6_JointGreedy"][i], costs_p["P6_JointGreedy"][i] = (int(np.argmax(pTAV[i])), 3.5) if g_tv2tav[idx_k] > 0 else (int(np.argmax(pTV[i])), 2.3)

            # P7 Joint + Continuation Value
            q_ta = g_ta[idx_k] + e_cont_ta[idx_k]
            q_tv = g_tv[idx_k] + e_cont_tv[idx_k]
            best_q = max(0.0, q_ta, q_tv, g_tav[idx_k])
            if best_q == 0.0:
                preds_p["P7_JointCont"][i], costs_p["P7_JointCont"][i] = int(np.argmax(pT[i])), 1.0
            elif best_q == g_tav[idx_k]:
                preds_p["P7_JointCont"][i], costs_p["P7_JointCont"][i] = int(np.argmax(pTAV[i])), 3.5
            elif best_q == q_ta:
                preds_p["P7_JointCont"][i], costs_p["P7_JointCont"][i] = (int(np.argmax(pTAV[i])), 3.5) if g_ta2tav[idx_k] > 0 else (int(np.argmax(pTA[i])), 2.2)
            else:
                preds_p["P7_JointCont"][i], costs_p["P7_JointCont"][i] = (int(np.argmax(pTAV[i])), 3.5) if g_tv2tav[idx_k] > 0 else (int(np.argmax(pTV[i])), 2.3)

    probe_summary = {}
    for k in preds_p:
        probe_summary[k] = {
            "sq_macro_f1": compute_3class_macro_f1(y_true, preds_p[k]),
            "accuracy": float(np.mean(preds_p[k] == y_true)),
            "mean_nominal_cost": float(np.mean(costs_p[k])),
        }

    out = {"learnability": learnability, "bounded_probes_clean_val_cal": probe_summary}
    with open(os.path.join(OUT_DIR, "stage_hij_learnability_and_probes.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("STAGE_HIJ_OK")
    return out


if __name__ == "__main__":
    run_learnability_and_probes()
