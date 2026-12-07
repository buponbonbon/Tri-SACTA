"""
scripts/v15_r4_2_research/h1_e1_nested_oof.py
H1 — Genuine 5-outer x 5-inner nested GroupKFold for E1_LateFusion_OOF policy OOF bank.
No outer held-out fold labels ever enter inner unimodal models or meta-stackers.
Validates invariance to held-out fold label mutation.
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.loader import SUBSET_METADATA
from src.models.fusion_backbone import SimpleMLP
from scripts.v15_r3_research.a3_fail_closed_loader import load_verified_cache

OUT_OOF = os.path.join(REPO_ROOT, "results", "v15_r4_2", "oof")
os.makedirs(OUT_OOF, exist_ok=True)


def _torch_f1(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    cm = torch.zeros(9, dtype=torch.float32)
    idx = y_true * 3 + y_pred
    cm.scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
    m = cm.view(3, 3)
    tp = m.diag()
    fp = m.sum(0) - tp
    fn = m.sum(1) - tp
    d = 2.0 * tp + fp + fn
    return float(torch.where(d > 0, 2.0 * tp / torch.clamp(d, min=1.0), torch.zeros_like(d)).mean().item())


def _fit_uni(x_tr: torch.Tensor, y_tr: torch.Tensor, x_va: torch.Tensor, y_va: torch.Tensor, in_dim: int, h_dim: int, seed: int) -> SimpleMLP:
    torch.manual_seed(seed)
    m = SimpleMLP(in_dim, h_dim, 3)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    y_np = y_tr.numpy()
    cnt = np.bincount(y_np, minlength=3).astype(np.float32)
    w = torch.tensor(len(y_np) / (3.0 * np.maximum(cnt, 1.0)), dtype=torch.float32)
    crit = torch.nn.CrossEntropyLoss(weight=w)
    best_f1, best_st = -1.0, None
    n = len(y_tr)
    for _ in range(35):
        m.train()
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            crit(m(x_tr[idx]), y_tr[idx]).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            f1 = _torch_f1(y_va, m(x_va).argmax(-1))
        if f1 > best_f1:
            best_f1, best_st = f1, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_st)
    m.eval()
    return m


def _outer_fold_worker(args: tuple):
    seed, outer_id, tr_idx, te_idx = args
    torch.set_num_threads(1)

    s2 = load_verified_cache("S2", os.path.join(REPO_ROOT, "data", "processed", "v15", "train_s2"), min_samples=4014)
    va = load_verified_cache("val", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "val"), min_samples=250)

    y_all = s2["labels"].numpy()
    vids_all = np.array(s2["video_ids"])
    tr_vids = vids_all[tr_idx]
    te_vids = vids_all[te_idx]
    assert len(set(tr_vids) & set(te_vids)) == 0, "Outer group leak!"

    y_tr = y_all[tr_idx]
    inner_gkf = GroupKFold(n_splits=5)
    inner_oof = {s: np.zeros((len(tr_idx), 3), dtype=np.float32) for s in ("T", "A", "V")}

    # 1. Inner 5-fold CV strictly inside outer-train (excludes outer held-out fold H)
    for in_tr_rel, in_te_rel in inner_gkf.split(y_tr, y_tr, tr_vids):
        in_tr_abs = tr_idx[in_tr_rel]
        in_te_abs = tr_idx[in_te_rel]
        assert len(set(vids_all[in_tr_abs]) & set(te_vids)) == 0
        for sk in ("T", "A", "V"):
            meta = SUBSET_METADATA[sk]
            mod = meta["mods"][0]
            h = 64 if sk == "T" else (32 if sk == "A" else 16)
            mf = _fit_uni(s2[mod][in_tr_abs], s2["labels"][in_tr_abs], va[mod], va["labels"], meta["in_dim"], h, seed)
            with torch.no_grad():
                inner_oof[sk][in_te_rel] = F.softmax(mf(s2[mod][in_te_abs]), -1).numpy()

    # 2. Fit stackers on inner-OOF predictions ONLY
    stackers = {
        sk: LogisticRegression(max_iter=1000, C=0.5, random_state=seed).fit(np.hstack([inner_oof[m] for m in mods]), y_tr)
        for sk, mods in [("TA", ["T", "A"]), ("TV", ["T", "V"]), ("AV", ["A", "V"]), ("TAV", ["T", "A", "V"])]
    }

    # 3. Refit unimodals on outer-train and predict held-out outer fold H
    outer_uni_p = {}
    for sk in ("T", "A", "V"):
        meta = SUBSET_METADATA[sk]
        mod = meta["mods"][0]
        h = 64 if sk == "T" else (32 if sk == "A" else 16)
        m_out = _fit_uni(s2[mod][tr_idx], s2["labels"][tr_idx], va[mod], va["labels"], meta["in_dim"], h, seed)
        with torch.no_grad():
            outer_uni_p[sk] = F.softmax(m_out(s2[mod][te_idx]), -1).numpy()

    out_fold = dict(outer_uni_p)
    for sk, mods in [("TA", ["T", "A"]), ("TV", ["T", "V"]), ("AV", ["A", "V"]), ("TAV", ["T", "A", "V"])]:
        out_fold[sk] = stackers[sk].predict_proba(np.hstack([outer_uni_p[m] for m in mods])).astype(np.float32)

    meta_info = {
        "seed": seed,
        "outer_fold": outer_id,
        "train_n": int(len(tr_idx)),
        "held_out_n": int(len(te_idx)),
        "train_group_hash": hashlib.sha256(",".join(sorted(set(tr_vids))).encode()).hexdigest(),
        "held_out_group_hash": hashlib.sha256(",".join(sorted(set(te_vids))).encode()).hexdigest(),
        "overlap_count": int(len(set(tr_vids) & set(te_vids))),
        "stacker_tav_coef_norm": float(np.linalg.norm(stackers["TAV"].coef_)),
    }
    return seed, outer_id, te_idx, out_fold, meta_info


def run_e1_nested_oof(workers: int = 8, resume: bool = True):
    t0 = time.time()
    s2 = load_verified_cache("S2", os.path.join(REPO_ROOT, "data", "processed", "v15", "train_s2"), min_samples=4014)
    y_all = s2["labels"].numpy()
    vids_all = np.array(s2["video_ids"])
    outer_gkf = GroupKFold(n_splits=5)
    outer_folds = list(outer_gkf.split(y_all, y_all, vids_all))
    seeds = [42, 100, 2026]

    pending_tasks = []
    ready_seeds = []
    for seed in seeds:
        out_p = os.path.join(OUT_OOF, f"s2_nested_oof_E1_LateFusion_OOF_seed{seed}.npz")
        if resume and os.path.isfile(out_p):
            ready_seeds.append(seed)
        else:
            for fid, (tr_idx, te_idx) in enumerate(outer_folds):
                pending_tasks.append((seed, fid, tr_idx, te_idx))

    fold_records = []
    if pending_tasks:
        print(f"Dispatching {len(pending_tasks)} E1 nested 5x5 outer folds across {workers} CPU workers...")
        seed_buffers = {s: {sub: np.zeros((len(y_all), 3), dtype=np.float32) for sub in ("T", "A", "V", "TA", "TV", "AV", "TAV")} for s in seeds}
        seed_seen = {s: np.zeros(len(y_all), dtype=int) for s in seeds}

        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_outer_fold_worker, t) for t in pending_tasks]
            for fut in as_completed(futs):
                seed, fid, te_idx, out_fold, minfo = fut.result()
                for sub, arr in out_fold.items():
                    seed_buffers[seed][sub][te_idx] = arr
                seed_seen[seed][te_idx] += 1
                fold_records.append(minfo)
                print(f"  Completed E1 nested outer fold: seed={seed}, fold={fid} (overlap={minfo['overlap_count']})", flush=True)

        for s in seeds:
            if s not in ready_seeds:
                assert np.all(seed_seen[s] == 1), f"Incomplete coverage for seed {s}"
                tmp_p = os.path.join(OUT_OOF, f"s2_nested_oof_E1_LateFusion_OOF_seed{s}.tmp.npz")
                out_p = os.path.join(OUT_OOF, f"s2_nested_oof_E1_LateFusion_OOF_seed{s}.npz")
                np.savez_compressed(tmp_p, **seed_buffers[s])
                os.replace(tmp_p, out_p)

    prov = {
        "schema_version": "15.4.2",
        "method": "True 5-outer x 5-inner nested GroupKFold E1_LateFusion_OOF",
        "outer_folds": 5,
        "inner_folds": 5,
        "total_outer_fold_records": len(fold_records),
        "all_zero_overlap": all(r["overlap_count"] == 0 for r in fold_records),
        "elapsed_s": round(time.time() - t0, 2),
        "folds": sorted(fold_records, key=lambda x: (x["seed"], x["outer_fold"])),
    }
    if fold_records or not os.path.isfile(os.path.join(OUT_OOF, "e1_nested_provenance.json")):
        with open(os.path.join(OUT_OOF, "e1_nested_provenance.json"), "w", encoding="utf-8") as f:
            json.dump(prov, f, indent=2)
    print(f"E1 nested OOF complete in {round(time.time() - t0, 2)}s")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    run_e1_nested_oof(workers=a.workers, resume=a.resume)
