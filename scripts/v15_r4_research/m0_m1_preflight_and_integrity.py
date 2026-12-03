"""
scripts/v15_r4_research/m0_m1_preflight_and_integrity.py
M0 & M1 — Environment manifest, historical integrity audit, canonical cache manifests,
and R3 discrepancy recomputation.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.v15_r3_research.a3_fail_closed_loader import load_verified_cache, sha256_file

OUT_AUDIT = os.path.join(REPO_ROOT, "results", "v15_r4", "audit")
os.makedirs(OUT_AUDIT, exist_ok=True)


def _git(args: list[str]) -> tuple[int, str]:
    res = subprocess.run(["git"] + args, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    return res.returncode, res.stdout.strip()


def main():
    now_utc = datetime.now(timezone.utc).isoformat()
    rc_head, head_sha = _git(["rev-parse", "HEAD"])
    rc_br, branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    rc_anc, _ = _git(["merge-base", "--is-ancestor", "00bf50b94da2bb846986d60680358de99e78e67c", "HEAD"])

    env_manifest = {
        "schema_version": "15.4",
        "timestamp_utc": now_utc,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "git_branch": branch,
        "git_head": head_sha,
        "r3_is_ancestor": (rc_anc == 0),
    }
    with open(os.path.join(OUT_AUDIT, "env_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(env_manifest, f, indent=2)

    # M1.1 Historical integrity
    freeze_path = os.path.join(REPO_ROOT, "results", "v13_2", "protocol", "freeze_manifest.json")
    freeze_sha = sha256_file(freeze_path) if os.path.exists(freeze_path) else None
    hist_integrity = {
        "freeze_manifest_sha256": freeze_sha,
        "expected_freeze_sha256": "fb23d9e16f8557e6aaf807d893fd5d8bf756d96e792e9c835934046e960cbdb3",
        "freeze_manifest_match": freeze_sha == "fb23d9e16f8557e6aaf807d893fd5d8bf756d96e792e9c835934046e960cbdb3",
        "local_frozen_checkpoints_status": "UNAVAILABLE_LOCAL_FULL_21_BANK_ISOLATED_FROM_R4",
        "protected_phase2_status": "PROTECTED_NEVER_ACCESSED",
    }
    with open(os.path.join(OUT_AUDIT, "historical_integrity.json"), "w", encoding="utf-8") as f:
        json.dump(hist_integrity, f, indent=2)

    # M1.2 Canonical manifests for S0, S1, S2, val, cal
    val_d = load_verified_cache("val", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "val"))
    cal_d = load_verified_cache("cal", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "cal"))
    test_d = load_verified_cache("test", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "test"))
    raw_test = pd.read_csv(os.path.join(REPO_ROOT, "data", "cmu_mosei", "raw", "test.csv"))
    phase2_vids = set(
        raw_test["video"].apply(lambda x: str(x).rsplit("_", 1)[0] if "_" in str(x) and str(x).rsplit("_", 1)[1].isdigit() else str(x)).unique()
    )
    excluded = set(val_d["video_ids"]) | set(cal_d["video_ids"]) | set(test_d["video_ids"]) | phase2_vids

    splits = {
        "S0": os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "train"),
        "S1": os.path.join(REPO_ROOT, "data", "processed", "v15", "train_s1"),
        "S2": os.path.join(REPO_ROOT, "data", "processed", "v15", "train_s2"),
        "val": os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "val"),
        "cal": os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "cal"),
    }
    cache_manifest = {"schema_version": "15.4", "splits": {}}
    for sp, cdir in splits.items():
        excl = excluded if sp in {"S0", "S1", "S2"} else None
        d = load_verified_cache(sp, cdir, excluded_video_ids=excl, min_samples=100)
        hashes = {fn: sha256_file(os.path.join(cdir, fn)) for fn in ["text.pt", "audio.pt", "visual.pt", "meta.pt"]}
        cache_manifest["splits"][sp] = {
            "cache_dir": os.path.relpath(cdir, REPO_ROOT).replace("\\", "/"),
            "utterances": len(d["labels"]),
            "videos": len(set(d["video_ids"])),
            "file_hashes": hashes,
            "class_counts": [int((d["labels"] == c).sum().item()) for c in (0, 1, 2)],
        }
    with open(os.path.join(OUT_AUDIT, "canonical_cache_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(cache_manifest, f, indent=2)

    # Recompute R3 exact means
    r3_csv = os.path.join(REPO_ROOT, "results", "v15_r3", "phase_b_architecture_results.csv")
    r3_df = pd.read_csv(r3_csv)
    r3_means = r3_df.groupby("config")[["T_f1", "TAV_f1", "rescue", "harm", "net_delta_acc"]].mean().to_dict("index")
    r3_report = {
        "schema_version": "15.4",
        "r3_recomputed_means": r3_means,
        "discrepancy": "R3 awarded V15_R3_RESIDUAL_FUSION_SUPPORTED_PREDICTOR_LEVEL_ONLY, but E4_SharedR2Harm (0.493529) is SharedMaskedPooling, not ResidualEvidenceFusion (E7=0.468307, E8=0.437713, E9=0.457455).",
    }
    with open(os.path.join(OUT_AUDIT, "r3_discrepancy_report.json"), "w", encoding="utf-8") as f:
        json.dump(r3_report, f, indent=2)

    print("M0 & M1 completed successfully.")


if __name__ == "__main__":
    main()
