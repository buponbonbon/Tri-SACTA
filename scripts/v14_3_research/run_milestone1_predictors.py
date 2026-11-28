"""
scripts/v14_3_research/run_milestone1_predictors.py:
Milestone 1 — Full 7-Subset x 3-Seed Frozen Predictor Evaluation,
Actual Grouped Predictor Learning Curves (20%..100% of train), and Temperature-Scaling Calibration.
"""

from __future__ import annotations

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.loader import SUBSET_METADATA
from src.models.fusion_backbone import SimpleMLP
from scripts.v13_2_evaluate_development import load_predictor_banks, compute_3class_macro_f1
from scripts.v14_1_research.state_graph_and_oracles import load_allowed_dev_split

OUT_DIR = os.path.join(REPO_ROOT, "results", "v14_3")
DIAG_DIR = os.path.join(OUT_DIR, "diagnostic_predictors")
os.makedirs(DIAG_DIR, exist_ok=True)


def _metrics_from_logits(logits: np.ndarray, y: np.ndarray) -> dict:
    probs = F.softmax(torch.tensor(logits), dim=-1).numpy()
    preds = np.argmax(probs, axis=-1)
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-8, 1.0))))
    onehot = np.eye(3)[y]
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=-1)))
    conf = np.max(probs, axis=-1)
    ece = float(abs(np.mean(conf) - np.mean(preds == y)))
    return {
        "accuracy": float(np.mean(preds == y)),
        "macro_f1": compute_3class_macro_f1(y, preds),
        "nll": nll,
        "brier": brier,
        "mean_conf": float(np.mean(conf)),
        "ece_gap": ece,
    }


def run_milestone1():
    banks = load_predictor_banks(torch.device("cpu"))
    splits = {sp: load_allowed_dev_split(sp) for sp in ("train", "val", "cal")}

    # 1. Full 7-subset x 3-seed evaluation
    gen_rows = []
    for seed, bank in banks.items():
        for sp_name, d in splits.items():
            y = d["labels"].numpy()
            feats = {"text": d["text"], "audio": d["audio"], "visual": d["visual"]}
            for s_key, meta in SUBSET_METADATA.items():
                x = torch.cat([feats[m] for m in meta["mods"]], dim=-1).float()
                with torch.no_grad():
                    logits = bank[s_key](x).numpy()
                m = _metrics_from_logits(logits, y)
                gen_rows.append({"seed": seed, "split": sp_name, "subset": s_key, "n_samples": len(y), **m})

    df_gen = pd.DataFrame(gen_rows)
    df_gen.to_csv(os.path.join(OUT_DIR, "predictor_generalization.csv"), index=False)

    # 2. Temperature-scaling calibration (fit T on cal, evaluate on val, seed 42)
    cal_d, val_d = splits["cal"], splits["val"]
    cal_y, val_y = cal_d["labels"].numpy(), val_d["labels"].numpy()
    cal_res = {}
    for s_key in ("T", "TA", "TAV"):
        mods = SUBSET_METADATA[s_key]["mods"]
        x_cal = torch.cat([cal_d[m] for m in mods], dim=-1).float()
        x_val = torch.cat([val_d[m] for m in mods], dim=-1).float()
        with torch.no_grad():
            l_cal = banks[42][s_key](x_cal).numpy()
            l_val = banks[42][s_key](x_val).numpy()
        opt = minimize_scalar(lambda T: _metrics_from_logits(l_cal / max(0.05, T), cal_y)["nll"], bounds=(0.1, 10.0), method="bounded")
        T_opt = float(opt.x)
        cal_res[s_key] = {
            "T_opt": T_opt,
            "val_raw": _metrics_from_logits(l_val, val_y),
            "val_temp_scaled": _metrics_from_logits(l_val / T_opt, val_y),
        }
    with open(os.path.join(OUT_DIR, "calibration_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(cal_res, f, indent=2)

    # 3. Actual grouped predictor learning curves (train 20%..100% -> eval on val+cal)
    tr_d = splits["train"]
    tr_vids = np.array(tr_d["video_ids"])
    unique_tr_vids = sorted(set(tr_vids))
    rng = np.random.default_rng(1320)
    perm_vids = rng.permutation(unique_tr_vids)

    eval_t = torch.cat([val_d["text"], cal_d["text"]], dim=0)
    eval_a = torch.cat([val_d["audio"], cal_d["audio"]], dim=0)
    eval_v = torch.cat([val_d["visual"], cal_d["visual"]], dim=0)
    eval_y = np.concatenate([val_y, cal_y])
    eval_feats = {"text": eval_t, "audio": eval_a, "visual": eval_v}
    tr_feats = {"text": tr_d["text"], "audio": tr_d["audio"], "visual": tr_d["visual"]}
    tr_y = tr_d["labels"].numpy()

    lc_rows = []
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        n_vids = max(1, int(round(frac * len(perm_vids))))
        sel_vids = set(perm_vids[:n_vids].tolist())
        idx = np.array([i for i, v in enumerate(tr_vids) if v in sel_vids])

        for s_key in ("T", "TA", "TV", "TAV"):
            meta = SUBSET_METADATA[s_key]
            in_dim = meta["in_dim"]
            h_dim = 64 if "text" in meta["mods"] else (32 if "audio" in meta["mods"] else 16)
            torch.manual_seed(42)
            model = SimpleMLP(in_dim=in_dim, hidden_dim=h_dim, num_classes=3)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
            x_tr = torch.cat([tr_feats[m][idx] for m in meta["mods"]], dim=-1).float()
            y_tr_t = torch.tensor(tr_y[idx], dtype=torch.long)

            t0 = time.perf_counter()
            model.train()
            for _ in range(40):
                opt.zero_grad()
                loss = F.cross_entropy(model(x_tr), y_tr_t)
                loss.backward()
                opt.step()
            train_s = time.perf_counter() - t0

            model.eval()
            x_ev = torch.cat([eval_feats[m] for m in meta["mods"]], dim=-1).float()
            with torch.no_grad():
                m_tr = _metrics_from_logits(model(x_tr).numpy(), tr_y[idx])
                m_ev = _metrics_from_logits(model(x_ev).numpy(), eval_y)

            ckpt_path = os.path.join(DIAG_DIR, f"diag_{s_key}_frac{int(frac*100)}.pt")
            torch.save(model.state_dict(), ckpt_path)
            lc_rows.append({
                "fraction": frac,
                "train_videos": n_vids,
                "train_samples": len(idx),
                "subset": s_key,
                "train_acc": m_tr["accuracy"],
                "dev_acc": m_ev["accuracy"],
                "dev_macro_f1": m_ev["macro_f1"],
                "dev_nll": m_ev["nll"],
                "train_time_s": round(train_s, 3),
            })

    df_lc = pd.DataFrame(lc_rows)
    df_lc.to_csv(os.path.join(OUT_DIR, "predictor_learning_curves.csv"), index=False)
    print("MILESTONE_1_OK | gen_rows=", len(df_gen), "| lc_rows=", len(df_lc))


if __name__ == "__main__":
    run_milestone1()
