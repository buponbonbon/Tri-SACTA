"""
scripts/v14_3_research/run_milestone4_5_network_policies.py:
Milestones 4 & 5 — Actual Network-Conditioned Learned-Policy Execution through SharedAcquisitionEnv,
Matched-Resource Calibration, and Paired Video-Cluster Bootstrap (B=1,000, 75 videos).
"""

from __future__ import annotations

import os
import sys
import json
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.loader import SUBSET_METADATA
from scripts.v13_2_evaluate_development import load_predictor_banks, compute_3class_macro_f1
from scripts.v13_2_run_phase2_holdout import build_workloads_from_tensors
from scripts.v14_1_research.state_graph_and_oracles import load_allowed_dev_split
from scripts.v14_3_research.shared_env import SharedAcquisitionEnv

OUT_DIR = os.path.join(REPO_ROOT, "results", "v14_3")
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


def run_milestones_4_5():
    val_d = load_allowed_dev_split("val")
    cal_d = load_allowed_dev_split("cal")
    t_all = torch.cat([val_d["text"], cal_d["text"]], dim=0)
    a_all = torch.cat([val_d["audio"], cal_d["audio"]], dim=0)
    v_all = torch.cat([val_d["visual"], cal_d["visual"]], dim=0)
    y_true = np.concatenate([val_d["labels"].numpy(), cal_d["labels"].numpy()])
    vids = np.array(val_d["video_ids"] + cal_d["video_ids"])
    N = len(y_true)

    workloads = build_workloads_from_tensors(t_all, a_all, v_all)
    banks = load_predictor_banks(torch.device("cpu"))
    env = SharedAcquisitionEnv()
    gkf = GroupKFold(n_splits=5)
    inner_gkf = GroupKFold(n_splits=4)

    w_names = ["CLEAN_MULTIMODAL", "TEXT_EMBEDDING_NOISE", "AUDIO_FEATURE_MASKING", "INTERMITTENT_MISSINGNESS", "HETEROGENEOUS_DEADLINE_STRESS"]
    rtts = [0.0, 10.0, 20.0, 30.0, 80.0]
    lam = 0.01

    rows = []
    for seed in (42, 100, 2026):
        bank = banks[seed]
        for w_name in w_names:
            wl = workloads[w_name]
            feats = {"text": wl["text"], "audio": wl["audio"], "visual": wl["visual"]}
            probs = {s: _eval_probs(bank[s], feats, m["mods"]) for s, m in SUBSET_METADATA.items()}
            cT = (np.argmax(probs["T"], -1) == y_true).astype(float)
            cTA = (np.argmax(probs["TA"], -1) == y_true).astype(float)
            cTV = (np.argmax(probs["TV"], -1) == y_true).astype(float)
            cTAV = (np.argmax(probs["TAV"], -1) == y_true).astype(float)

            X_s0, X_ta, X_tv = _feat_vec(probs["T"]), _feat_vec(probs["TA"]), _feat_vec(probs["TV"])
            oof_g_ta, oof_g_tv, oof_g_tav = np.zeros(N), np.zeros(N), np.zeros(N)
            oof_g_ta2, oof_g_tv2 = np.zeros(N), np.zeros(N)
            oof_ec_ta, oof_ec_tv = np.zeros(N), np.zeros(N)

            for tr, va in gkf.split(X_s0, y_true, vids):
                cont_ta_tr, cont_tv_tr = np.zeros(len(tr)), np.zeros(len(tr))
                for itr, iva in inner_gkf.split(X_s0[tr], y_true[tr], vids[tr]):
                    g1 = Ridge(alpha=1.0).fit(X_ta[tr][itr], (cTAV[tr][itr] - cTA[tr][itr]) - lam * 1.3)
                    g2 = Ridge(alpha=1.0).fit(X_tv[tr][itr], (cTAV[tr][itr] - cTV[tr][itr]) - lam * 1.2)
                    cont_ta_tr[iva] = np.maximum(0.0, g1.predict(X_ta[tr][iva]))
                    cont_tv_tr[iva] = np.maximum(0.0, g2.predict(X_tv[tr][iva]))

                mc_ta = Ridge(alpha=1.0).fit(X_s0[tr], cont_ta_tr)
                mc_tv = Ridge(alpha=1.0).fit(X_s0[tr], cont_tv_tr)
                m_ta = Ridge(alpha=1.0).fit(X_s0[tr], (cTA[tr] - cT[tr]) - lam * 1.2)
                m_tv = Ridge(alpha=1.0).fit(X_s0[tr], (cTV[tr] - cT[tr]) - lam * 1.3)
                m_tav = Ridge(alpha=1.0).fit(X_s0[tr], (cTAV[tr] - cT[tr]) - lam * 2.5)
                m_ta2 = Ridge(alpha=1.0).fit(X_ta[tr], (cTAV[tr] - cTA[tr]) - lam * 1.3)
                m_tv2 = Ridge(alpha=1.0).fit(X_tv[tr], (cTAV[tr] - cTV[tr]) - lam * 1.2)

                oof_g_ta[va], oof_g_tv[va], oof_g_tav[va] = m_ta.predict(X_s0[va]), m_tv.predict(X_s0[va]), m_tav.predict(X_s0[va])
                oof_g_ta2[va], oof_g_tv2[va] = m_ta2.predict(X_ta[va]), m_tv2.predict(X_tv[va])
                oof_ec_ta[va], oof_ec_tv[va] = np.maximum(0.0, mc_ta.predict(X_s0[va])), np.maximum(0.0, mc_tv.predict(X_s0[va]))

            for rtt in rtts:
                for pol_name in ("B0_Text", "B2_OneShot_0.55", "B3_Seq_0.55_0.45", "B5_NetHeuristic", "B7_JointGreedy", "B8_JointCont_JOV"):
                    for i in range(N):
                        avail = {m: bool(wl["modality_mask"][m][i]) for m in ("text", "audio", "visual")}
                        p_i = {s: probs[s][i] for s in SUBSET_METADATA}
                        obs = env.reset(p_i, avail, float(wl["deadline_ms"][i]), float(wl["cost_budget"][i]), rtt_ms=rtt)
                        while not obs["done"]:
                            feas = env.feasible_actions()
                            st = obs["acquired_subset"]
                            conf = float(np.max(obs["probs"]))
                            if pol_name == "B0_Text":
                                act = "STOP"
                            elif pol_name == "B2_OneShot_0.55":
                                act = "ACQUIRE_AV_PAR" if (st == "T" and conf < 0.55 and "ACQUIRE_AV_PAR" in feas) else "STOP"
                            elif pol_name == "B3_Seq_0.55_0.45":
                                if st == "T" and conf < 0.55 and "ACQUIRE_A" in feas:
                                    act = "ACQUIRE_A"
                                elif st == "TA" and conf < 0.45 and "ACQUIRE_V" in feas:
                                    act = "ACQUIRE_V"
                                else:
                                    act = "STOP"
                            elif pol_name == "B5_NetHeuristic":
                                if st == "T" and conf < 0.55:
                                    if "ACQUIRE_AV_PAR" in feas and obs["remaining_deadline_ms"] < (13.0 + 2 * rtt):
                                        act = "ACQUIRE_AV_PAR"
                                    elif "ACQUIRE_A" in feas:
                                        act = "ACQUIRE_A"
                                    elif "ACQUIRE_V" in feas:
                                        act = "ACQUIRE_V"
                                    else:
                                        act = "STOP"
                                elif st == "TA" and conf < 0.45 and "ACQUIRE_V" in feas:
                                    act = "ACQUIRE_V"
                                else:
                                    act = "STOP"
                            elif pol_name in ("B7_JointGreedy", "B8_JointCont_JOV"):
                                if st == "T":
                                    scores = {"STOP": 0.0}
                                    if "ACQUIRE_A" in feas:
                                        scores["ACQUIRE_A"] = oof_g_ta[i] + (oof_ec_ta[i] if pol_name == "B8_JointCont_JOV" else 0.0)
                                    if "ACQUIRE_V" in feas:
                                        scores["ACQUIRE_V"] = oof_g_tv[i] + (oof_ec_tv[i] if pol_name == "B8_JointCont_JOV" else 0.0)
                                    if "ACQUIRE_AV_PAR" in feas:
                                        scores["ACQUIRE_AV_PAR"] = oof_g_tav[i]
                                    act = max(scores, key=scores.get)
                                elif st == "TA" and "ACQUIRE_V" in feas and oof_g_ta2[i] > 0:
                                    act = "ACQUIRE_V"
                                elif st == "TV" and "ACQUIRE_A" in feas and oof_g_tv2[i] > 0:
                                    act = "ACQUIRE_A"
                                else:
                                    act = "STOP"
                            obs = env.step(act)

                        fin = env.finalize()
                        sq_pred = fin["prediction"] if fin["on_time"] == 1 else -1
                        rows.append({
                            "sample_idx": i, "video_id": vids[i], "seed": seed, "workload": w_name,
                            "rtt_ms": rtt, "policy": pol_name, "true_label": int(y_true[i]),
                            "sq_pred": sq_pred, "cost": fin["spent_cost"], "elapsed_ms": fin["elapsed_ms"], "on_time": fin["on_time"],
                        })

    df = pd.DataFrame(rows)
    agg = []
    for (rtt, pol), g in df.groupby(["rtt_ms", "policy"]):
        f1s = [compute_3class_macro_f1(wg["true_label"].to_numpy(), wg["sq_pred"].to_numpy()) for _, wg in g.groupby(["workload", "seed"])]
        agg.append({
            "rtt_ms": float(rtt), "policy": pol,
            "sq_macro_f1": float(np.mean(f1s)),
            "mean_cost": float(g["cost"].mean()),
            "mean_elapsed_ms": float(g["elapsed_ms"].mean()),
            "on_time_rate": float(g["on_time"].mean()),
        })
    df_agg = pd.DataFrame(agg)
    df_agg.to_csv(os.path.join(OUT_DIR, "network_policy_metrics.csv"), index=False)

    # Paired video-cluster bootstrap (B=1000, 75 videos) at RTT=20ms: B8_JointCont_JOV vs B7_JointGreedy, B5_NetHeuristic, B3_Seq_0.55_0.45
    df20 = df[df["rtt_ms"] == 20.0]
    u_vids = sorted(df20["video_id"].unique())
    rng_b = np.random.default_rng(1320)
    boot_out = {}
    for comp in ("B7_JointGreedy", "B5_NetHeuristic", "B3_Seq_0.55_0.45"):
        deltas = []
        for _ in range(1000):
            sampled = rng_b.choice(u_vids, size=len(u_vids), replace=True)
            sub_b = pd.concat([df20[df20["video_id"] == v] for v in sampled], ignore_index=True)
            g8 = sub_b[sub_b["policy"] == "B8_JointCont_JOV"]
            gc = sub_b[sub_b["policy"] == comp]
            f8 = compute_3class_macro_f1(g8["true_label"].to_numpy(), g8["sq_pred"].to_numpy())
            fc = compute_3class_macro_f1(gc["true_label"].to_numpy(), gc["sq_pred"].to_numpy())
            deltas.append(f8 - fc)
        boot_out[f"JOV_vs_{comp}_RTT20"] = {
            "mean_delta_sq_f1": float(np.mean(deltas)),
            "ci_95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
        }
    with open(os.path.join(OUT_DIR, "paired_uncertainty.json"), "w", encoding="utf-8") as f:
        json.dump(boot_out, f, indent=2)

    print("MILESTONES_4_5_OK | rows=", len(df))


if __name__ == "__main__":
    run_milestones_4_5()
