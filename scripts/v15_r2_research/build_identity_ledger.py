"""
scripts/v15_r2_research/build_identity_ledger.py
Milestone 0.1 — Full exposure inventory and identity ledger.

Reconstructs the complete dataset population from actual source files,
existing feature caches, and manifests. Creates a stable machine-readable
identity ledger with utterance/video/exposure/eligibility status.

This is a data-provenance-only script. It does not train models or extract features.
"""

from __future__ import annotations

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd
import torch
from collections import Counter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

OUT_DIR = os.path.join(REPO_ROOT, "results", "v15_r2")
os.makedirs(OUT_DIR, exist_ok=True)


def _load_meta(split: str):
    path = os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", split, "meta.pt")
    return torch.load(path, weights_only=False)


def _video_id_from_csv_row(video_col_val: str) -> str:
    """Extract video_id from raw CSV 'video' column (format: 'VIDEO_ID' or 'VIDEO_ID_SEGMENT')."""
    s = str(video_col_val).strip()
    # CMU-MOSEI segment IDs are VIDEO_ID_SEGMENT where SEGMENT is int
    parts = s.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0]
    return s


def build_ledger():
    print("=" * 70)
    print("V15 R2 — Milestone 0.1: Build Identity Ledger")
    print("=" * 70)

    # 1. Load existing cached splits
    splits_info = {}
    all_cached_videos = set()
    for split_name in ["train", "val", "cal", "test"]:
        meta = _load_meta(split_name)
        utterances = len(meta)
        videos = set(m["video_id"] for m in meta)
        segments = [m["segment_id"] for m in meta]
        sentiments = [m["raw_sentiment"] for m in meta]
        labels = np.zeros(len(sentiments), dtype=int)
        labels[np.array(sentiments) < 0] = 0
        labels[np.array(sentiments) == 0] = 1
        labels[np.array(sentiments) > 0] = 2
        class_dist = dict(Counter(labels))
        splits_info[split_name] = {
            "utterances": utterances,
            "videos": len(videos),
            "video_ids": sorted(videos),
            "class_distribution": {str(k): int(v) for k, v in class_dist.items()},
        }
        all_cached_videos.update(videos)
        print(f"  {split_name}: {utterances} utterances, {len(videos)} videos")

    # 2. Load raw train CSV for full population
    raw_csv_path = os.path.join(REPO_ROOT, "data", "cmu_mosei", "raw", "train.csv")
    raw_df = pd.read_csv(raw_csv_path)
    raw_df["video_id"] = raw_df["video"].apply(_video_id_from_csv_row)
    raw_train_total = len(raw_df)
    raw_train_videos = raw_df["video_id"].nunique()
    print(f"\n  Raw train CSV: {raw_train_total} utterances, {raw_train_videos} unique videos")

    # 3. Identify protected Phase II groups
    # Phase II uses 'test' split with 4131 utterances / 617 videos
    # Since we only have 500/58 in cache, the full Phase II population is in raw test
    raw_test_path = os.path.join(REPO_ROOT, "data", "cmu_mosei", "raw", "test.csv")
    raw_test_df = pd.read_csv(raw_test_path)
    raw_test_df["video_id"] = raw_test_df["video"].apply(_video_id_from_csv_row)
    phase2_videos = set(raw_test_df["video_id"].unique())
    print(f"  Phase II (raw test): {len(raw_test_df)} utterances, {len(phase2_videos)} videos")

    # 4. Identify val groups from raw val CSV
    raw_val_path = os.path.join(REPO_ROOT, "data", "cmu_mosei", "raw", "val.csv")
    raw_val_df = pd.read_csv(raw_val_path)
    raw_val_df["video_id"] = raw_val_df["video"].apply(_video_id_from_csv_row)
    val_csv_videos = set(raw_val_df["video_id"].unique())
    print(f"  Raw val CSV: {len(raw_val_df)} utterances, {len(val_csv_videos)} videos")

    # 5. Build exclusion sets
    # Groups that cannot be used for new training:
    # - Existing val/cal/test groups (already exposed for evaluation)
    # - Phase II groups (protected)
    val_groups = set(splits_info["val"]["video_ids"])
    cal_groups = set(splits_info["cal"]["video_ids"])
    test_groups = set(splits_info["test"]["video_ids"])
    existing_train_groups = set(splits_info["train"]["video_ids"])

    excluded_groups = val_groups | cal_groups | test_groups | phase2_videos
    print(f"\n  Excluded groups (val+cal+test+phase2): {len(excluded_groups)}")

    # 6. Determine eligible raw train groups
    all_raw_train_videos = set(raw_df["video_id"].unique())
    eligible_videos = all_raw_train_videos - excluded_groups
    eligible_df = raw_df[raw_df["video_id"].isin(eligible_videos)]
    print(f"  Eligible new training videos: {len(eligible_videos)}")
    print(f"  Eligible new training utterances: {len(eligible_df)}")

    # 7. Existing train groups overlap check
    train_overlap_with_excluded = existing_train_groups & excluded_groups
    if train_overlap_with_excluded:
        print(f"  WARNING: {len(train_overlap_with_excluded)} existing train groups overlap with excluded set")
    else:
        print(f"  OK: Existing train groups do not overlap with excluded set")

    # 8. Build the ledger
    ledger = {
        "schema_version": "15.2",
        "created_by": "build_identity_ledger.py",
        "source": "CMU-MOSEI",
        "populations": {
            "raw_train": {
                "total_utterances": int(raw_train_total),
                "total_videos": int(raw_train_videos),
            },
            "raw_val": {
                "total_utterances": int(len(raw_val_df)),
                "total_videos": int(len(val_csv_videos)),
            },
            "raw_test_phase2": {
                "total_utterances": int(len(raw_test_df)),
                "total_videos": int(len(phase2_videos)),
                "status": "PROTECTED_NEVER_TOUCH",
            },
        },
        "cached_splits": {
            split_name: {
                "utterances": info["utterances"],
                "videos": info["videos"],
                "class_distribution": info["class_distribution"],
                "exposure_status": "EXPOSED_DEVELOPMENT" if split_name != "train" else "PREDICTOR_TRAINING",
            }
            for split_name, info in splits_info.items()
        },
        "group_partition": {
            "existing_train_groups": sorted(existing_train_groups),
            "val_groups": sorted(val_groups),
            "cal_groups": sorted(cal_groups),
            "test_groups": sorted(test_groups),
            "phase2_groups_count": len(phase2_videos),
            "excluded_from_new_training": len(excluded_groups),
            "eligible_new_training_videos": len(eligible_videos),
            "eligible_new_training_utterances": int(len(eligible_df)),
            "train_excluded_overlap": sorted(train_overlap_with_excluded),
        },
        "feature_dimensions": {
            "text": 768,
            "audio": 74,
            "visual": 35,
            "text_audio": 842,
            "text_visual": 803,
            "audio_visual": 109,
            "text_audio_visual": 877,
        },
        "data_role_separation": {
            "predictor_fitting": "train (S0/S1/S2) — group-disjoint from eval populations",
            "predictor_model_selection": "val (250 utterances, 29 videos)",
            "predictor_calibration": "cal (250 utterances, 46 videos)",
            "acquisition_supervision": "out-of-fold predictor outcomes on train, filtered by feasibility",
            "acquisition_policy_selection": "val subset via inner group k-fold",
            "development_diagnostics": "val + cal combined (500 utterances, 75 videos)",
            "future_independent_confirmation": "DESIGNATED_NEVER_EXAMINE"
        },
    }

    # 9. Compute file hashes for existing caches
    cache_hashes = {}
    for split_name in ["train", "val", "cal", "test"]:
        cache_dir = os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", split_name)
        split_hashes = {}
        for fname in ["text.pt", "audio.pt", "visual.pt", "meta.pt", "labels.pt"]:
            fpath = os.path.join(cache_dir, fname)
            if os.path.exists(fpath):
                with open(fpath, "rb") as f:
                    split_hashes[fname] = hashlib.sha256(f.read()).hexdigest()
        cache_hashes[split_name] = split_hashes
    ledger["cache_hashes"] = cache_hashes

    # Save ledger
    ledger_path = os.path.join(OUT_DIR, "identity_ledger.json")
    with open(ledger_path, "w") as f:
        json.dump(ledger, f, indent=2, default=str)
    print(f"\n  Ledger saved: {ledger_path}")

    # 10. Summary verification
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Cached train (S0): {splits_info['train']['utterances']} utt / {splits_info['train']['videos']} vids")
    print(f"  Val: {splits_info['val']['utterances']} utt / {splits_info['val']['videos']} vids")
    print(f"  Cal: {splits_info['cal']['utterances']} utt / {splits_info['cal']['videos']} vids")
    print(f"  Test: {splits_info['test']['utterances']} utt / {splits_info['test']['videos']} vids")
    print(f"  Raw train total: {raw_train_total} utt / {raw_train_videos} vids")
    print(f"  Phase II (protected): {len(raw_test_df)} utt / {len(phase2_videos)} vids")
    print(f"  Eligible for new training: {len(eligible_df)} utt / {len(eligible_videos)} vids")
    return ledger


if __name__ == "__main__":
    build_ledger()
