"""
scripts/v15_r3_research/a1_verify_ancestry_and_frozen.py
Milestone A1 — Git ancestry & protected frozen evidence integrity verification.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(REPO_ROOT, "results", "v15_r3")
os.makedirs(OUT_DIR, exist_ok=True)


def _git(args: list[str]) -> str:
    res = subprocess.run(
        ["git"] + args,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip()


def _sha256_file(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    r1_commit = "16fd133a3cfb722ae6fd40a73e1a6df8b2f96ef8"
    r2_commit = "927a571004db3f8745fcb9e8e591787ef570b918"
    v14_3_commit = "fb8a9d50f68453b772b5ba78bfdb7a3f4f7c7dc0"

    head_sha = _git(["rev-parse", "HEAD"])
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    merge_base_r1_r2 = _git(["merge-base", r1_commit, r2_commit])

    # Verify freeze manifest
    freeze_path = os.path.join(REPO_ROOT, "results", "v13_2", "protocol", "freeze_manifest.json")
    freeze_sha_local = _sha256_file(freeze_path)

    frozen_checks = []
    if os.path.exists(freeze_path):
        with open(freeze_path, "r", encoding="utf-8") as f:
            fm = json.load(f)
        # Check any file_hashes or artifacts listed in freeze_manifest
        for section_key in ["artifacts", "checkpoints", "files", "file_hashes"]:
            if section_key in fm and isinstance(fm[section_key], dict):
                for rel_path, expected_sha in fm[section_key].items():
                    abs_path = os.path.join(REPO_ROOT, rel_path)
                    actual_sha = _sha256_file(abs_path)
                    status = (
                        "VERIFIED_LOCAL"
                        if actual_sha == expected_sha
                        else ("UNAVAILABLE_LOCAL" if actual_sha is None else "MISMATCH")
                    )
                    frozen_checks.append({
                        "path": rel_path,
                        "expected_sha256": expected_sha,
                        "actual_sha256": actual_sha,
                        "status": status,
                    })

    # Check 21 original checkpoints in checkpoints/
    ckpt_dir = os.path.join(REPO_ROOT, "checkpoints")
    local_ckpts = sorted(
        f for f in os.listdir(ckpt_dir) if f.endswith(".pt")
    ) if os.path.isdir(ckpt_dir) else []

    report = {
        "schema_version": "15.3",
        "milestone": "A1",
        "git_ancestry": {
            "current_branch": branch,
            "head_sha": head_sha,
            "parent_r2_sha": r2_commit,
            "descends_from_r2": head_sha == r2_commit,
            "r1_sha": r1_commit,
            "r1_r2_merge_base": merge_base_r1_r2,
            "expected_v14_3_ancestor": v14_3_commit,
            "merge_base_matches_v14_3": merge_base_r1_r2 == v14_3_commit,
        },
        "frozen_evidence": {
            "freeze_manifest_path": "results/v13_2/protocol/freeze_manifest.json",
            "freeze_manifest_sha256_local": freeze_sha_local,
            "local_checkpoints_found": len(local_ckpts),
            "local_checkpoint_names": local_ckpts,
            "checked_items": frozen_checks,
            "mismatch_count": sum(1 for c in frozen_checks if c["status"] == "MISMATCH"),
            "unavailable_local_count": sum(1 for c in frozen_checks if c["status"] == "UNAVAILABLE_LOCAL"),
        },
        "selective_r1_recovery": {
            "source_commit": r1_commit,
            "files_to_inspect": [
                "scripts/v15_research/extract_v15_train_features.py"
            ],
            "note": "No blind merge; only verified extraction logic will be selectively recovered in A3.",
        },
    }

    out_path = os.path.join(OUT_DIR, "a1_ancestry_and_frozen_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved A1 report: {out_path}")
    print(f"  Branch: {branch} (HEAD={head_sha[:10]})")
    print(f"  R1/R2 merge-base: {merge_base_r1_r2[:10]} (matches V14.3: {merge_base_r1_r2 == v14_3_commit})")
    print(f"  Freeze manifest SHA256: {freeze_sha_local}")
    print(f"  Checked items: {len(frozen_checks)}, mismatches: {report['frozen_evidence']['mismatch_count']}")


if __name__ == "__main__":
    main()
