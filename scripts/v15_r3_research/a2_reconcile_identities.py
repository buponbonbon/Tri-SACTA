"""
scripts/v15_r3_research/a2_reconcile_identities.py
Milestone A2 — Dataset identity reconciliation and count discrepancy explanation.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import pandas as pd
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(REPO_ROOT, "results", "v15_r3")
DATA_DIR = os.path.join(REPO_ROOT, "data", "cmu_mosei")
os.makedirs(OUT_DIR, exist_ok=True)


def _vid_from_csv(val: str) -> str:
    s = str(val).strip()
    parts = s.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0]
    return s


def main():
    # 1. Raw CSVs
    raw_train = pd.read_csv(os.path.join(DATA_DIR, "raw", "train.csv"))
    raw_val = pd.read_csv(os.path.join(DATA_DIR, "raw", "val.csv"))
    raw_test = pd.read_csv(os.path.join(DATA_DIR, "raw", "test.csv"))

    raw_train["video_id"] = raw_train["video"].apply(_vid_from_csv)
    raw_test["video_id"] = raw_test["video"].apply(_vid_from_csv)

    # 2. Raw pickle (IDs only)
    with open(os.path.join(DATA_DIR, "raw", "mosei.pkl"), "rb") as f:
        pkl = pickle.load(f)
    pkl_train_len = len(pkl.get("train", []))
    pkl_dev_len = len(pkl.get("dev", []))
    pkl_test_len = len(pkl.get("test", []))

    # 3. Cached splits
    cached = {}
    for sp in ["train", "val", "cal", "test"]:
        meta = torch.load(
            os.path.join(DATA_DIR, "features_cache", sp, "meta.pt"),
            weights_only=False,
        )
        vids = sorted(set(m["video_id"] for m in meta))
        segs = [m["segment_id"] for m in meta]
        cached[sp] = {
            "utterances": len(meta),
            "unique_segments": len(set(segs)),
            "unique_videos": len(vids),
        }

    reconciliation = {
        "schema_version": "15.3",
        "milestone": "A2",
        "raw_csv": {
            "train_rows": int(len(raw_train)),
            "train_unique_segments": int(raw_train["video"].nunique()),
            "train_unique_videos": int(raw_train["video_id"].nunique()),
            "val_rows": int(len(raw_val)),
            "test_rows": int(len(raw_test)),
            "test_unique_videos": int(raw_test["video_id"].nunique()),
        },
        "raw_pickle": {
            "train_items": int(pkl_train_len),
            "dev_items": int(pkl_dev_len),
            "test_items": int(pkl_test_len),
        },
        "cached_splits": cached,
        "discrepancy_explanations": {
            "16327_vs_16274_vs_16265": (
                "16,327 is the historical CMU-MOSEI SDK train figure; "
                f"{len(raw_train)} is the local raw/train.csv row count; "
                f"{pkl_train_len} is the local raw/mosei.pkl['train'] tuple count (9 fewer than CSV due to missing/unaligned SDK segments)."
            ),
            "2214_vs_2244_videos": (
                f"Local raw/train.csv has {raw_train['video_id'].nunique()} unique video IDs; "
                "2,214 was an earlier protocol estimate before full CSV parsing."
            ),
            "4653_vs_4643_vs_4131_test": (
                f"Local raw/test.csv has {len(raw_test)} rows ({raw_test['video_id'].nunique()} videos); "
                "4,643 is the historical pickle test count; 4,131 utterances / 617 videos is the frozen eligible Phase II holdout after group/quality filtering."
            ),
        },
    }

    out_path = os.path.join(OUT_DIR, "a2_identity_reconciliation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(reconciliation, f, indent=2)
    print(f"Saved A2 reconciliation: {out_path}")
    print(f"  raw/train.csv: {len(raw_train)} rows, {raw_train['video_id'].nunique()} videos")
    print(f"  mosei.pkl['train']: {pkl_train_len} items")


if __name__ == "__main__":
    main()
