"""
scripts/v15_r3_research/a3_verify_caches.py
Milestone A3.3 — Verify S0, R1 S1/S2, val, and cal caches and emit provenance manifest.
"""

from __future__ import annotations

import json
import os
import sys
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.v15_r3_research.a3_fail_closed_loader import load_verified_cache, sha256_file

OUT_DIR = os.path.join(REPO_ROOT, "results", "v15_r3")
os.makedirs(OUT_DIR, exist_ok=True)


def _vid_from_csv(val: str) -> str:
    s = str(val).strip()
    parts = s.rsplit("_", 1)
    return parts[0] if len(parts) == 2 and parts[1].isdigit() else s


def main():
    # Build excluded video set for training caches (val, cal, test, phase2)
    val_d = load_verified_cache("val", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "val"))
    cal_d = load_verified_cache("cal", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "cal"))
    test_d = load_verified_cache("test", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "test"))

    raw_test = pd.read_csv(os.path.join(REPO_ROOT, "data", "cmu_mosei", "raw", "test.csv"))
    phase2_vids = set(raw_test["video"].apply(_vid_from_csv).unique())

    excluded_for_train = set(val_d["video_ids"]) | set(cal_d["video_ids"]) | set(test_d["video_ids"]) | phase2_vids

    stages = {
        "S0": os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "train"),
        "S1": os.path.join(REPO_ROOT, "data", "processed", "v15", "train_s1"),
        "S2": os.path.join(REPO_ROOT, "data", "processed", "v15", "train_s2"),
    }

    manifest = {"schema_version": "15.3", "milestone": "A3", "stages": {}, "eval_splits": {}}
    for sp, d in [("val", val_d), ("cal", cal_d)]:
        manifest["eval_splits"][sp] = {
            "cache_dir": os.path.relpath(d["cache_dir"], REPO_ROOT),
            "utterances": len(d["labels"]),
            "videos": len(set(d["video_ids"])),
        }

    for st, cdir in stages.items():
        d = load_verified_cache(st, cdir, excluded_video_ids=excluded_for_train, min_samples=100)
        hashes = {
            fn: sha256_file(os.path.join(cdir, fn))
            for fn in ["text.pt", "audio.pt", "visual.pt", "meta.pt"]
        }
        manifest["stages"][st] = {
            "cache_dir": os.path.relpath(cdir, REPO_ROOT),
            "utterances": len(d["labels"]),
            "videos": len(set(d["video_ids"])),
            "file_hashes": hashes,
            "disjoint_from_eval_and_phase2": True,
        }
        print(f"Verified {st}: {len(d['labels'])} utterances, {len(set(d['video_ids']))} videos")

    out_path = os.path.join(OUT_DIR, "a3_verified_cache_manifest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved A3 manifest: {out_path}")


if __name__ == "__main__":
    main()
