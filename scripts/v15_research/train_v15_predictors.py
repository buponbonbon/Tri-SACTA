"""
scripts/v15_research/train_v15_predictors.py:
Milestones 2 & 3 — Reconstructed Historical SimpleMLP Training Protocol
(batch_size=32, 35 epochs, AdamW lr=1e-3, wd=1e-4, class-weighted loss, val-checkpoint selection)
across S0 (1,000), S1 (2,010), and S2 (4,014) x 3 seeds [42, 100, 2026].
"""

from __future__ import annotations

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.loader import load_split, SUBSET_METADATA
from src.models.fusion_backbone import SimpleMLP
from scripts.v13_2_evaluate_development import compute_3class_macro_f1

CKPT_DIR = os.path.join(REPO_ROOT, "checkpoints", "v15")
OUT_DIR = os.path.join(REPO_ROOT, "results", "v15")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def _load_v15_train(stage: str):
    if stage == "S0":
        return load_split("train", REPO_ROOT)
    s_dir = os.path.join(REPO_ROOT, "data", "processed", "v15", f"train_{stage.lower()}")
    meta = torch.load(os.path.join(s_dir, "meta.pt"), map_location="cpu", weights_only=False)
    rs = np.array([m["raw_sentiment"] for m in meta], dtype=np.float32)
    y = np.zeros(len(rs), dtype=np.int64)
    y[rs < 0.0] = 0
    y[rs == 0.0] = 1
    y[rs > 0.0] = 2
    return {
        "text": torch.load(os.path.join(s_dir, "text.pt"), map_location="cpu", weights_only=False),
        "audio": torch.load(os.path.join(s_dir, "audio.pt"), map_location="cpu", weights_only=False),
        "visual": torch.load(os.path.join(s_dir, "visual.pt"), map_location="cpu", weights_only=False),
        "labels": torch.tensor(y, dtype=torch.long),
        "video_ids": [m["video_id"] for m in meta],
    }


def _binned_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=-1)
    acc = (np.argmax(probs, axis=-1) == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / len(y)) * abs(np.mean(acc[m]) - np.mean(conf[m]))
    return float(ece)


def _eval_model(model: torch.nn.Module, x: torch.Tensor, y: np.ndarray) -> dict:
    model.eval()
    with torch.no_grad():
        logits = model(x.float())
        probs = F.softmax(logits, dim=-1).numpy()
    preds = np.argmax(probs, axis=-1)
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-8, 1.0))))
    brier = float(np.mean(np.sum((probs - np.eye(3)[y]) ** 2, axis=-1)))
    return {
        "accuracy": float(np.mean(preds == y)),
        "macro_f1": compute_3class_macro_f1(y, preds),
        "nll": nll,
        "brier": brier,
        "ece_10bin": _binned_ece(probs, y, 10),
    }


def main():
    val_d = load_split("val", REPO_ROOT)
    cal_d = load_split("cal", REPO_ROOT)
    val_y = val_d["labels"].numpy()
    cal_y = cal_d["labels"].numpy()

    rows = []
    for stage in ("S0", "S1", "S2"):
        tr_d = _load_v15_train(stage)
        tr_y = tr_d["labels"].numpy()
        counts = np.bincount(tr_y, minlength=3).astype(np.float32)
        weights = torch.tensor(len(tr_y) / (3.0 * np.maximum(counts, 1.0)), dtype=torch.float32)

        subsets = list(SUBSET_METADATA.keys()) if stage == "S2" else ["T", "TA", "TV", "TAV"]
        for seed in (42, 100, 2026):
            for s_key in subsets:
                meta = SUBSET_METADATA[s_key]
                mods = meta["mods"]
                x_tr = torch.cat([tr_d[m] for m in mods], dim=-1).float()
                x_val = torch.cat([val_d[m] for m in mods], dim=-1).float()
                x_cal = torch.cat([cal_d[m] for m in mods], dim=-1).float()

                torch.manual_seed(seed)
                h_dim = 64 if "text" in mods else (32 if "audio" in mods else 16)
                model = SimpleMLP(in_dim=meta["in_dim"], hidden_dim=h_dim, num_classes=3)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
                loader = DataLoader(TensorDataset(x_tr, tr_d["labels"]), batch_size=32, shuffle=True)

                best_val_f1, best_state = -1.0, None
                for _ in range(35):
                    model.train()
                    for bx, by in loader:
                        opt.zero_grad()
                        loss = F.cross_entropy(model(bx), by, weight=weights)
                        loss.backward()
                        opt.step()
                    vf1 = _eval_model(model, x_val, val_y)["macro_f1"]
                    if vf1 > best_val_f1:
                        best_val_f1 = vf1
                        best_state = {k: v.clone() for k, v in model.state_dict().items()}

                model.load_state_dict(best_state)
                torch.save(best_state, os.path.join(CKPT_DIR, f"trackA_{stage}_{s_key}_seed{seed}.pt"))
                m_cal = _eval_model(model, x_cal, cal_y)
                rows.append({
                    "stage": stage, "train_samples": len(tr_y), "seed": seed, "subset": s_key,
                    "val_macro_f1": best_val_f1, "cal_accuracy": m_cal["accuracy"],
                    "cal_macro_f1": m_cal["macro_f1"], "cal_nll": m_cal["nll"],
                    "cal_brier": m_cal["brier"], "cal_ece_10bin": m_cal["ece_10bin"],
                })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "data_scaling_curves.csv"), index=False)
    print("V15_M2_M3_OK | rows=", len(df))
    print(df.groupby(["stage", "subset"])[["cal_accuracy", "cal_macro_f1", "cal_ece_10bin"]].mean().round(4))


if __name__ == "__main__":
    main()
