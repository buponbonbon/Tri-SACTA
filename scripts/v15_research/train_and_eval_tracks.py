"""
scripts/v15_research/train_and_eval_tracks.py:
Milestones 4 & 5 — Compare Track A (Independent S2), Track B (Late Fusion),
Track C_base (Shared L_base), and Track C_acq (Shared L_base + lam_H * L_harm).
"""

from __future__ import annotations

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.loader import load_split, SUBSET_METADATA
from src.models.fusion_backbone import SimpleMLP
from scripts.v13_2_evaluate_development import compute_3class_macro_f1
from scripts.v15_research.train_v15_predictors import _load_v15_train, CKPT_DIR, OUT_DIR
from scripts.v15_research.shared_predictor import SharedModalityPredictor


def _rh_metrics(pred_s: np.ndarray, pred_d: np.ndarray, y: np.ndarray) -> dict:
    cs = (pred_s == y)
    cd = (pred_d == y)
    r = float(np.mean((~cs) & cd))
    h = float(np.mean(cs & (~cd)))
    return {"rescue": r, "harm": h, "net_delta_acc": r - h}


def main():
    tr_d = _load_v15_train("S2")
    val_d = load_split("val", REPO_ROOT)
    cal_d = load_split("cal", REPO_ROOT)
    val_y, cal_y = val_d["labels"].numpy(), cal_d["labels"].numpy()
    tr_y = tr_d["labels"].numpy()

    counts = np.bincount(tr_y, minlength=3).astype(np.float32)
    weights = torch.tensor(len(tr_y) / (3.0 * np.maximum(counts, 1.0)), dtype=torch.float32)

    rows = []
    for seed in (42, 100, 2026):
        # Track A (S2 independent checkpoints)
        pA = {}
        for s_key in ("T", "A", "V", "TAV"):
            meta = SUBSET_METADATA[s_key]
            h_dim = 64 if "text" in meta["mods"] else (32 if "audio" in meta["mods"] else 16)
            m = SimpleMLP(meta["in_dim"], h_dim, 3)
            m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"trackA_S2_{s_key}_seed{seed}.pt"), weights_only=True, map_location="cpu"))
            m.eval()
            x_c = torch.cat([cal_d[k] for k in meta["mods"]], dim=-1).float()
            with torch.no_grad():
                pA[s_key] = F.softmax(m(x_c), dim=-1).numpy()
        rhA = _rh_metrics(np.argmax(pA["T"], -1), np.argmax(pA["TAV"], -1), cal_y)
        rows.append({"track": "TrackA_Independent_S2", "seed": seed, "T_f1": compute_3class_macro_f1(cal_y, np.argmax(pA["T"], -1)), "TAV_f1": compute_3class_macro_f1(cal_y, np.argmax(pA["TAV"], -1)), **rhA})

        # Track B (Late Fusion of unimodal T, A, V probs fit on val, eval on cal)
        pB_val, pB_cal = {}, {}
        for s_key in ("T", "A", "V"):
            meta = SUBSET_METADATA[s_key]
            h_dim = 64 if "text" in meta["mods"] else (32 if "audio" in meta["mods"] else 16)
            m = SimpleMLP(meta["in_dim"], h_dim, 3)
            m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"trackA_S2_{s_key}_seed{seed}.pt"), weights_only=True, map_location="cpu"))
            m.eval()
            with torch.no_grad():
                pB_val[s_key] = F.softmax(m(val_d[meta["mods"][0]].float()), dim=-1).numpy()
                pB_cal[s_key] = F.softmax(m(cal_d[meta["mods"][0]].float()), dim=-1).numpy()
        X_lf_val = np.hstack([pB_val["T"], pB_val["A"], pB_val["V"]])
        X_lf_cal = np.hstack([pB_cal["T"], pB_cal["A"], pB_cal["V"]])
        lf = LogisticRegression(max_iter=500, C=0.1).fit(X_lf_val, val_y)
        pred_lf = lf.predict(X_lf_cal)
        rhB = _rh_metrics(np.argmax(pB_cal["T"], -1), pred_lf, cal_y)
        rows.append({"track": "TrackB_LateFusion_S2", "seed": seed, "T_f1": compute_3class_macro_f1(cal_y, np.argmax(pB_cal["T"], -1)), "TAV_f1": compute_3class_macro_f1(cal_y, pred_lf), **rhB})

        # Track C_base & Track C_acq (Shared Modality-Aware Predictor)
        for track_name, lam_h in (("TrackC_SharedBase", 0.0), ("TrackC_SharedAcqAware", 0.5)):
            torch.manual_seed(seed)
            model = SharedModalityPredictor(hidden_dim=64, num_classes=3)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            loader = DataLoader(TensorDataset(tr_d["text"].float(), tr_d["audio"].float(), tr_d["visual"].float(), tr_d["labels"]), batch_size=64, shuffle=True)

            best_f1, best_st = -1.0, None
            for _ in range(25):
                model.train()
                for bt, ba, bv, by in loader:
                    opt.zero_grad()
                    ones = torch.ones(len(by), dtype=torch.long)
                    zeros = torch.zeros(len(by), dtype=torch.long)
                    logits_T = model(bt, ba, bv, ones, zeros, zeros)
                    logits_TA = model(bt, ba, bv, ones, ones, zeros)
                    logits_TAV = model(bt, ba, bv, ones, ones, ones)
                    loss = (F.cross_entropy(logits_T, by, weight=weights) + F.cross_entropy(logits_TA, by, weight=weights) + F.cross_entropy(logits_TAV, by, weight=weights)) / 3.0
                    if lam_h > 0.0:
                        lp_T = F.log_softmax(logits_T, dim=-1).gather(1, by.unsqueeze(1)).squeeze(1)
                        lp_TAV = F.log_softmax(logits_TAV, dim=-1).gather(1, by.unsqueeze(1)).squeeze(1)
                        l_harm = torch.mean(F.relu(lp_T - lp_TAV))
                        loss = loss + lam_h * l_harm
                    loss.backward()
                    opt.step()

                model.eval()
                with torch.no_grad():
                    o_v = torch.ones(len(val_y), dtype=torch.long)
                    vf1 = compute_3class_macro_f1(val_y, torch.argmax(model(val_d["text"].float(), val_d["audio"].float(), val_d["visual"].float(), o_v, o_v, o_v), dim=-1).numpy())
                if vf1 > best_f1:
                    best_f1 = vf1
                    best_st = {k: v.clone() for k, v in model.state_dict().items()}

            model.load_state_dict(best_st)
            torch.save(best_st, os.path.join(CKPT_DIR, f"{track_name}_S2_seed{seed}.pt"))
            model.eval()
            with torch.no_grad():
                o_c = torch.ones(len(cal_y), dtype=torch.long)
                z_c = torch.zeros(len(cal_y), dtype=torch.long)
                p_cT = torch.argmax(model(cal_d["text"].float(), cal_d["audio"].float(), cal_d["visual"].float(), o_c, z_c, z_c), dim=-1).numpy()
                p_cTAV = torch.argmax(model(cal_d["text"].float(), cal_d["audio"].float(), cal_d["visual"].float(), o_c, o_c, o_c), dim=-1).numpy()
            rhC = _rh_metrics(p_cT, p_cTAV, cal_y)
            rows.append({"track": track_name, "seed": seed, "T_f1": compute_3class_macro_f1(cal_y, p_cT), "TAV_f1": compute_3class_macro_f1(cal_y, p_cTAV), **rhC})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "architecture_tracks_comparison.csv"), index=False)
    print("V15_M4_M5_OK")
    print(df.groupby("track")[["T_f1", "TAV_f1", "rescue", "harm", "net_delta_acc"]].mean().round(4))


if __name__ == "__main__":
    main()
