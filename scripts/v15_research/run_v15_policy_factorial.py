"""
scripts/v15_research/run_v15_policy_factorial.py:
Milestones 7-10 — Corrected JOV (with I(feasible_V(s_A, d_A, b_A))) and
Controlled Predictor-Policy Factorial on val+cal (500 utterances, 75 videos, RTT=20ms, D=30ms).
"""

from __future__ import annotations

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.loader import load_split, SUBSET_METADATA
from src.models.fusion_backbone import SimpleMLP
from scripts.v13_2_evaluate_development import load_predictor_banks, compute_3class_macro_f1
from scripts.v14_3_research.shared_env import SharedAcquisitionEnv
from scripts.v15_research.shared_predictor import SharedModalityPredictor
from scripts.v15_research.train_v15_predictors import CKPT_DIR, OUT_DIR


def _feat_vec(p: np.ndarray) -> np.ndarray:
    ent = -np.sum(p * np.log(np.clip(p, 1e-8, 1.0)), axis=-1, keepdims=True)
    sp = np.sort(p, axis=-1)
    return np.hstack([p, ent, sp[:, -1:] - sp[:, -2:-1]])


def _load_bank_probs(bank_name: str, feats: dict, seed: int = 42) -> dict:
    if bank_name == "P0_Frozen_V13_2":
        bank = load_predictor_banks(torch.device("cpu"))[seed]
        return {s: F.softmax(bank[s](torch.cat([feats[k] for k in m["mods"]], -1).float()), -1).detach().numpy() for s, m in SUBSET_METADATA.items()}
    elif bank_name == "P2_TrackA_S2":
        out = {}
        for s, m in SUBSET_METADATA.items():
            h = 64 if "text" in m["mods"] else (32 if "audio" in m["mods"] else 16)
            mod = SimpleMLP(m["in_dim"], h, 3)
            mod.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"trackA_S2_{s}_seed{seed}.pt"), weights_only=True, map_location="cpu"))
            mod.eval()
            with torch.no_grad():
                out[s] = F.softmax(mod(torch.cat([feats[k] for k in m["mods"]], -1).float()), -1).numpy()
        return out
    elif bank_name == "P5_TrackC_AcqAware":
        mod = SharedModalityPredictor(64, 3)
        mod.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"TrackC_SharedAcqAware_S2_seed{seed}.pt"), weights_only=True, map_location="cpu"))
        mod.eval()
        N = len(feats["text"])
        o, z = torch.ones(N, dtype=torch.long), torch.zeros(N, dtype=torch.long)
        masks = {
            "T": (o, z, z), "A": (z, o, z), "V": (z, z, o),
            "TA": (o, o, z), "TV": (o, z, o), "AV": (z, o, o), "TAV": (o, o, o),
        }
        with torch.no_grad():
            return {s: F.softmax(mod(feats["text"].float(), feats["audio"].float(), feats["visual"].float(), *masks[s]), -1).numpy() for s in masks}
    raise ValueError(bank_name)


def run_factorial():
    val_d = load_split("val", REPO_ROOT)
    cal_d = load_split("cal", REPO_ROOT)
    feats = {
        "text": torch.cat([val_d["text"], cal_d["text"]], dim=0),
        "audio": torch.cat([val_d["audio"], cal_d["audio"]], dim=0),
        "visual": torch.cat([val_d["visual"], cal_d["visual"]], dim=0),
    }
    y_true = np.concatenate([val_d["labels"].numpy(), cal_d["labels"].numpy()])
    vids = np.array(val_d["video_ids"] + cal_d["video_ids"])
    N = len(y_true)

    env = SharedAcquisitionEnv()
    gkf = GroupKFold(n_splits=5)
    inner_gkf = GroupKFold(n_splits=4)
    lam, rtt, deadline_ms, budget = 0.01, 20.0, 30.0, 3.5

    rows = []
    for bank_name in ("P0_Frozen_V13_2", "P2_TrackA_S2", "P5_TrackC_AcqAware"):
        probs = _load_bank_probs(bank_name, feats, seed=42)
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

        avail = {"text": True, "audio": True, "visual": True}
        for pol in ("A0_Text", "A3_Seq_0.55_0.45", "A7_JointGreedy", "A8_CorrectedJOV"):
            preds, costs = [], []
            for i in range(N):
                obs = env.reset({s: probs[s][i] for s in probs}, avail, deadline_ms, budget, rtt_ms=rtt)
                while not obs["done"]:
                    feas = env.feasible_actions()
                    st = obs["acquired_subset"]
                    conf = float(np.max(obs["probs"]))
                    if pol == "A0_Text":
                        act = "STOP"
                    elif pol == "A3_Seq_0.55_0.45":
                        if st == "T" and conf < 0.55 and "ACQUIRE_A" in feas:
                            act = "ACQUIRE_A"
                        elif st == "TA" and conf < 0.45 and "ACQUIRE_V" in feas:
                            act = "ACQUIRE_V"
                        else:
                            act = "STOP"
                    else:
                        if st == "T":
                            scores = {"STOP": 0.0}
                            # Milestone 8: I(feasible_V(s_A, d_A, b_A))
                            feas_v_after_a = (obs["remaining_deadline_ms"] - (5.0 + rtt) >= (8.0 + rtt)) and (obs["remaining_budget"] - 1.2 >= 1.3)
                            feas_a_after_v = (obs["remaining_deadline_ms"] - (8.0 + rtt) >= (5.0 + rtt)) and (obs["remaining_budget"] - 1.3 >= 1.2)
                            if "ACQUIRE_A" in feas:
                                scores["ACQUIRE_A"] = oof_g_ta[i] + (oof_ec_ta[i] if (pol == "A8_CorrectedJOV" and feas_v_after_a) else 0.0)
                            if "ACQUIRE_V" in feas:
                                scores["ACQUIRE_V"] = oof_g_tv[i] + (oof_ec_tv[i] if (pol == "A8_CorrectedJOV" and feas_a_after_v) else 0.0)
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
                preds.append(fin["prediction"] if fin["on_time"] == 1 else -1)
                costs.append(fin["spent_cost"])
            rows.append({
                "predictor": bank_name, "policy": pol,
                "sq_macro_f1": compute_3class_macro_f1(y_true, np.array(preds)),
                "accuracy": float(np.mean(np.array(preds) == y_true)),
                "mean_cost": float(np.mean(costs)),
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "predictor_policy_factorial.csv"), index=False)
    print("V15_FACTORIAL_OK")
    print(df.to_string(index=False))


if __name__ == "__main__":
    run_factorial()
