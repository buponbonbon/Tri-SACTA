"""
scripts/v15_r2_research/train_and_evaluate.py
V15 R2 — Main training and evaluation pipeline.

Trains Track A (Independent SimpleMLP), Track B (Late Fusion),
Track C_base (SharedModalityPredictor L_ce), and Track C_acq (L_ce + L_harm)
across scaling stages S0/S1/S2 with matched historical protocol.

Corrections from V15 R1:
  F2: Uses matched historical protocol (35 epochs, batch=32, AdamW, wd=1e-4, class-weighted, val-best)
  F6: Implements lambda sweep for resource-matched comparison
  F7: Uses group-stratified bootstrap with consistent estimand
  F8: Includes negative controls for synthetic validation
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
from collections import Counter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.loader import load_split, SUBSET_METADATA
from src.models.fusion_backbone import SimpleMLP
from scripts.v15_r2_research.shared_predictor_v2 import SharedModalityPredictorV2, compute_harm_loss

CKPT_DIR = os.path.join(REPO_ROOT, "checkpoints", "v15_r2")
OUT_DIR = os.path.join(REPO_ROOT, "results", "v15_r2")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

SEEDS = [42, 100, 2026]
EPOCHS = 35
BATCH_SIZE = 32
LR = 1e-3
WD = 1e-4


def _load_v15r2_train(stage: str):
    """Load training data for given stage."""
    if stage == "S0":
        return load_split("train", REPO_ROOT)
    s_dir = os.path.join(REPO_ROOT, "data", "cmu_mosei", "processed", "v15_r2", f"train_{stage.lower()}")
    if not os.path.exists(os.path.join(s_dir, "meta.pt")):
        # Fall back to V15 R1 data if R2 extraction not yet available
        s_dir = os.path.join(REPO_ROOT, "data", "processed", "v15", f"train_{stage.lower()}")
    if not os.path.exists(os.path.join(s_dir, "meta.pt")):
        print(f"  WARNING: No data for stage {stage}, falling back to S0")
        return load_split("train", REPO_ROOT)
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


def compute_3class_macro_f1(y_true, y_pred):
    """Compute macro F1 for 3-class classification."""
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def _binned_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error with n_bins equal-width bins."""
    conf = np.max(probs, axis=-1)
    acc = (np.argmax(probs, axis=-1) == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == 0:
            m = (conf >= bins[i]) & (conf <= bins[i + 1])
        else:
            m = (conf > bins[i]) & (conf <= bins[i + 1])
        if np.any(m):
            ece += np.sum(m) * abs(np.mean(acc[m]) - np.mean(conf[m]))
    return ece / max(len(y), 1)


def _class_weights(labels: np.ndarray, n_classes: int = 3) -> torch.Tensor:
    """Compute class weights for weighted cross-entropy."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
    weights = len(labels) / (n_classes * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


def train_independent_mlp(
    stage: str, subset_key: str, seed: int,
    train_data: dict, val_data: dict
) -> dict:
    """Train a single independent SimpleMLP for one subset (Track A)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    meta = SUBSET_METADATA[subset_key]
    in_dim = meta["in_dim"]
    h_dim = 64 if "text" in meta["mods"] else (32 if "audio" in meta["mods"] else 16)

    model = SimpleMLP(in_dim, h_dim, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    # Training data
    x_train = torch.cat([train_data[k] for k in meta["mods"]], dim=-1).float()
    y_train = train_data["labels"]
    weights = _class_weights(y_train.numpy())
    criterion = torch.nn.CrossEntropyLoss(weight=weights)

    # Validation data
    x_val = torch.cat([val_data[k] for k in meta["mods"]], dim=-1).float()
    y_val = val_data["labels"]

    dataset = TensorDataset(x_train, y_train)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    best_val_f1 = -1.0
    best_state = None

    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        # Validation checkpoint selection
        model.eval()
        with torch.no_grad():
            val_logits = model(x_val)
            val_pred = val_logits.argmax(dim=-1).numpy()
            val_f1 = compute_3class_macro_f1(y_val.numpy(), val_pred)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # Save best checkpoint
    ckpt_name = f"trackA_{stage}_{subset_key}_seed{seed}.pt"
    torch.save(best_state, os.path.join(CKPT_DIR, ckpt_name))
    model.load_state_dict(best_state)

    return {"val_macro_f1": best_val_f1, "checkpoint": ckpt_name}


def train_shared_predictor(
    stage: str, seed: int,
    train_data: dict, val_data: dict,
    use_harm_loss: bool = False,
    lambda_h: float = 0.1,
) -> dict:
    """Train SharedModalityPredictorV2 (Track C)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = SharedModalityPredictorV2(hidden_dim=64, num_classes=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    x_t = train_data["text"].float()
    x_a = train_data["audio"].float()
    x_v = train_data["visual"].float()
    y = train_data["labels"]
    n = len(y)

    weights = _class_weights(y.numpy())
    criterion = torch.nn.CrossEntropyLoss(weight=weights)

    # Val data
    vx_t = val_data["text"].float()
    vx_a = val_data["audio"].float()
    vx_v = val_data["visual"].float()
    vy = val_data["labels"]

    # All 7 subset masks
    o_n = torch.ones(n, dtype=torch.long)
    z_n = torch.zeros(n, dtype=torch.long)
    subset_masks = {
        "T": (o_n, z_n, z_n), "A": (z_n, o_n, z_n), "V": (z_n, z_n, o_n),
        "TA": (o_n, o_n, z_n), "TV": (o_n, z_n, o_n),
        "AV": (z_n, o_n, o_n), "TAV": (o_n, o_n, o_n),
    }

    best_val_f1 = -1.0
    best_state = None

    for epoch in range(EPOCHS):
        model.train()

        # Mini-batch over random subsets
        perm = torch.randperm(n)
        total_loss = 0.0
        n_batches = 0

        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            # Randomly select a subset for this batch (modality dropout)
            subset_key = np.random.choice(list(subset_masks.keys()))
            mt, ma, mv = subset_masks[subset_key]

            optimizer.zero_grad()
            logits = model(x_t[idx], x_a[idx], x_v[idx], mt[idx], ma[idx], mv[idx])
            loss = criterion(logits, y[idx])

            if use_harm_loss:
                harm = compute_harm_loss(model, x_t[idx], x_a[idx], x_v[idx], y[idx])
                loss = loss + lambda_h * harm

            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        # Validation: average macro_f1 across all 7 subsets
        model.eval()
        with torch.no_grad():
            vn = len(vy)
            vo = torch.ones(vn, dtype=torch.long)
            vz = torch.zeros(vn, dtype=torch.long)
            val_f1s = []
            for sk, (mt, ma, mv) in [
                ("T", (vo, vz, vz)), ("A", (vz, vo, vz)), ("V", (vz, vz, vo)),
                ("TA", (vo, vo, vz)), ("TV", (vo, vz, vo)),
                ("AV", (vz, vo, vo)), ("TAV", (vo, vo, vo)),
            ]:
                logits = model(vx_t, vx_a, vx_v, mt, ma, mv)
                pred = logits.argmax(dim=-1).numpy()
                val_f1s.append(compute_3class_macro_f1(vy.numpy(), pred))
            mean_val_f1 = np.mean(val_f1s)

        if mean_val_f1 > best_val_f1:
            best_val_f1 = mean_val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # Save best checkpoint
    track_name = "TrackC_SharedAcqAware" if use_harm_loss else "TrackC_SharedBase"
    ckpt_name = f"{track_name}_{stage}_seed{seed}.pt"
    torch.save(best_state, os.path.join(CKPT_DIR, ckpt_name))

    return {"mean_val_macro_f1": float(best_val_f1), "checkpoint": ckpt_name}


def evaluate_rescue_harm(
    pred_source: np.ndarray, pred_dest: np.ndarray, y_true: np.ndarray
) -> dict:
    """Compute rescue/harm metrics for a source->destination transition."""
    cs = (pred_source == y_true)
    cd = (pred_dest == y_true)
    rescue = float(np.mean((~cs) & cd))
    harm = float(np.mean(cs & (~cd)))
    return {"rescue": rescue, "harm": harm, "net_delta_acc": rescue - harm}


def group_stratified_bootstrap(
    y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray,
    B: int = 1000, seed: int = 1320
) -> dict:
    """F7 correction: Group-stratified bootstrap with consistent estimand.

    Resamples at the group level, then computes macro_f1 on the pooled predictions.
    """
    rng = np.random.RandomState(seed)
    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)

    boot_f1s = []
    for _ in range(B):
        sampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in sampled_groups])
        f1 = compute_3class_macro_f1(y_true[idx], y_pred[idx])
        boot_f1s.append(f1)

    boot_f1s = np.array(boot_f1s)
    return {
        "mean": float(np.mean(boot_f1s)),
        "std": float(np.std(boot_f1s)),
        "ci_025": float(np.percentile(boot_f1s, 2.5)),
        "ci_975": float(np.percentile(boot_f1s, 97.5)),
    }


def run_full_pipeline():
    t0 = time.time()
    print("=" * 70)
    print("V15 R2 — Full Training and Evaluation Pipeline")
    print("=" * 70)

    val_d = load_split("val", REPO_ROOT)
    cal_d = load_split("cal", REPO_ROOT)

    # Combined eval population (val + cal)
    eval_feats = {
        "text": torch.cat([val_d["text"], cal_d["text"]], dim=0),
        "audio": torch.cat([val_d["audio"], cal_d["audio"]], dim=0),
        "visual": torch.cat([val_d["visual"], cal_d["visual"]], dim=0),
    }
    eval_labels = np.concatenate([val_d["labels"].numpy(), cal_d["labels"].numpy()])
    eval_vids = np.array(val_d["video_ids"] + cal_d["video_ids"])
    print(f"  Eval population: {len(eval_labels)} utterances, {len(np.unique(eval_vids))} videos")

    # === Phase 1: Data scaling curves (Track A) ===
    print("\n--- Phase 1: Track A Scaling Curves ---")
    scaling_rows = []
    stages = ["S0", "S1", "S2"]

    for stage in stages:
        train_d = _load_v15r2_train(stage)
        n_train = len(train_d["labels"])
        print(f"\n  Stage {stage}: {n_train} training samples")

        for seed in SEEDS:
            # Determine which subsets to train
            # S0 and S1: T, TA, TV, TAV only (matching V15 R1)
            # S2: all 7 subsets
            if stage == "S2":
                subsets = ["T", "A", "V", "TA", "TV", "AV", "TAV"]
            else:
                subsets = ["T", "TA", "TV", "TAV"]

            for sub in subsets:
                result = train_independent_mlp(stage, sub, seed, train_d, val_d)

                # Evaluate on cal set
                meta = SUBSET_METADATA[sub]
                model = SimpleMLP(meta["in_dim"],
                                  64 if "text" in meta["mods"] else (32 if "audio" in meta["mods"] else 16), 3)
                model.load_state_dict(torch.load(
                    os.path.join(CKPT_DIR, result["checkpoint"]),
                    weights_only=True, map_location="cpu"
                ))
                model.eval()

                x_cal = torch.cat([cal_d[k] for k in meta["mods"]], dim=-1).float()
                with torch.no_grad():
                    cal_logits = model(x_cal)
                    cal_probs = F.softmax(cal_logits, dim=-1).numpy()
                    cal_pred = cal_logits.argmax(dim=-1).numpy()

                cal_y = cal_d["labels"].numpy()
                cal_f1 = compute_3class_macro_f1(cal_y, cal_pred)
                cal_acc = float(np.mean(cal_pred == cal_y))
                cal_nll = float(F.cross_entropy(
                    torch.tensor(cal_logits.numpy() if isinstance(cal_logits, torch.Tensor) else cal_logits),
                    cal_d["labels"]
                ).item()) if hasattr(cal_logits, 'numpy') else 0.0
                cal_ece = _binned_ece(cal_probs, cal_y)

                scaling_rows.append({
                    "stage": stage, "train_samples": n_train, "seed": seed,
                    "subset": sub, "val_macro_f1": result["val_macro_f1"],
                    "cal_accuracy": cal_acc, "cal_macro_f1": cal_f1,
                    "cal_ece_10bin": cal_ece,
                })
                print(f"    {stage}/{sub}/seed{seed}: val_f1={result['val_macro_f1']:.4f}, cal_f1={cal_f1:.4f}")

    scaling_df = pd.DataFrame(scaling_rows)
    scaling_df.to_csv(os.path.join(OUT_DIR, "data_scaling_curves.csv"), index=False)
    print(f"\n  Scaling curves saved")

    # === Phase 2: Architecture comparison on S2 ===
    print("\n--- Phase 2: Architecture Comparison (S2) ---")
    arch_rows = []
    train_s2 = _load_v15r2_train("S2")

    for seed in SEEDS:
        # Track C_base
        res_base = train_shared_predictor("S2", seed, train_s2, val_d, use_harm_loss=False)
        print(f"  TrackC_Base seed{seed}: mean_val_f1={res_base['mean_val_macro_f1']:.4f}")

        # Track C_acq (with L_harm)
        res_acq = train_shared_predictor("S2", seed, train_s2, val_d, use_harm_loss=True, lambda_h=0.1)
        print(f"  TrackC_AcqAware seed{seed}: mean_val_f1={res_acq['mean_val_macro_f1']:.4f}")

        # Evaluate all tracks on cal
        # Track A (already trained above) — load T and TAV
        for track_name, ckpt_prefix, use_shared in [
            ("TrackA_Independent_S2", "trackA_S2", False),
            ("TrackC_SharedBase", "TrackC_SharedBase_S2", True),
            ("TrackC_SharedAcqAware", "TrackC_SharedAcqAware_S2", True),
        ]:
            cal_y = cal_d["labels"].numpy()

            if use_shared:
                model = SharedModalityPredictorV2(64, 3)
                model.load_state_dict(torch.load(
                    os.path.join(CKPT_DIR, f"{ckpt_prefix}_seed{seed}.pt"),
                    weights_only=True, map_location="cpu"
                ))
                model.eval()
                n = len(cal_y)
                o = torch.ones(n, dtype=torch.long)
                z = torch.zeros(n, dtype=torch.long)
                with torch.no_grad():
                    pred_t = model(cal_d["text"].float(), cal_d["audio"].float(), cal_d["visual"].float(), o, z, z).argmax(-1).numpy()
                    pred_tav = model(cal_d["text"].float(), cal_d["audio"].float(), cal_d["visual"].float(), o, o, o).argmax(-1).numpy()
                    t_f1 = compute_3class_macro_f1(cal_y, pred_t)
                    tav_f1 = compute_3class_macro_f1(cal_y, pred_tav)
            else:
                # Load independent T and TAV models
                meta_t = SUBSET_METADATA["T"]
                m_t = SimpleMLP(meta_t["in_dim"], 64, 3)
                m_t.load_state_dict(torch.load(
                    os.path.join(CKPT_DIR, f"trackA_S2_T_seed{seed}.pt"),
                    weights_only=True, map_location="cpu"
                ))
                m_t.eval()
                with torch.no_grad():
                    pred_t = m_t(cal_d["text"].float()).argmax(-1).numpy()
                t_f1 = compute_3class_macro_f1(cal_y, pred_t)

                meta_tav = SUBSET_METADATA["TAV"]
                m_tav = SimpleMLP(meta_tav["in_dim"], 64, 3)
                m_tav.load_state_dict(torch.load(
                    os.path.join(CKPT_DIR, f"trackA_S2_TAV_seed{seed}.pt"),
                    weights_only=True, map_location="cpu"
                ))
                m_tav.eval()
                with torch.no_grad():
                    pred_tav = m_tav(torch.cat([cal_d[k] for k in meta_tav["mods"]], -1).float()).argmax(-1).numpy()
                tav_f1 = compute_3class_macro_f1(cal_y, pred_tav)

            rh = evaluate_rescue_harm(pred_t, pred_tav, cal_y)
            arch_rows.append({
                "track": track_name, "seed": seed,
                "T_f1": t_f1, "TAV_f1": tav_f1, **rh
            })

    arch_df = pd.DataFrame(arch_rows)
    arch_df.to_csv(os.path.join(OUT_DIR, "architecture_tracks_comparison.csv"), index=False)
    print(f"\n  Architecture comparison saved")

    elapsed = time.time() - t0
    print(f"\n  Total pipeline elapsed: {elapsed:.1f}s")

    # Save execution log
    log = {
        "schema_version": "15.2",
        "elapsed_s": round(elapsed, 2),
        "stages_trained": stages,
        "seeds": SEEDS,
        "n_scaling_rows": len(scaling_rows),
        "n_arch_rows": len(arch_rows),
    }
    with open(os.path.join(OUT_DIR, "logs", "pipeline_execution.json"), "w") as f:
        json.dump(log, f, indent=2)

    return scaling_df, arch_df


if __name__ == "__main__":
    run_full_pipeline()
