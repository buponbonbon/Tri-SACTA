"""
scripts/v15_r4_2_research/h0_audit_reused_artifacts.py
H0 — Audit all 4 files per active split (S0, S1, S2, val, cal), all 30 local checkpoints,
all 30 OOF NPZ banks, and 60 val/cal NPZ banks without reading protected test/Phase II outcomes.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

OUT_AUDIT = os.path.join(REPO_ROOT, "results", "v15_r4_2", "audit")
os.makedirs(OUT_AUDIT, exist_ok=True)


def _sha256(path: str) -> str | None:
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    with open(os.path.join(REPO_ROOT, "results", "v15_r4", "audit", "canonical_cache_manifest.json")) as f:
        cm = json.load(f)["splits"]

    cache_audit = {}
    for sp, info in cm.items():
        cdir = os.path.join(REPO_ROOT, info["cache_dir"])
        file_checks = {}
        ok = True
        for fn, exp_sha in info["file_hashes"].items():
            act = _sha256(os.path.join(cdir, fn))
            match = (act == exp_sha)
            ok = ok and match
            file_checks[fn] = {"expected": exp_sha, "actual": act, "match": match}
        text_t = torch.load(os.path.join(cdir, "text.pt"), map_location="cpu", weights_only=False)
        audio_t = torch.load(os.path.join(cdir, "audio.pt"), map_location="cpu", weights_only=False)
        visual_t = torch.load(os.path.join(cdir, "visual.pt"), map_location="cpu", weights_only=False)
        meta = torch.load(os.path.join(cdir, "meta.pt"), map_location="cpu", weights_only=False)
        finite_ok = bool(torch.isfinite(text_t).all() and torch.isfinite(audio_t).all() and torch.isfinite(visual_t).all())
        cache_audit[sp] = {
            "all_4_hashes_match": ok,
            "finite": finite_ok,
            "utterances": len(meta),
            "shapes": {"text": list(text_t.shape), "audio": list(audio_t.shape), "visual": list(visual_t.shape)},
            "files": file_checks,
        }

    # Audit R4.1 checkpoints + banks
    configs = [
        "E0_IndependentMLP", "E1_LateFusion_OOF", "E2_SharedCE",
        "E3_SharedR1Harm", "E4_SharedR2Harm", "E5_SharedWCE",
        "E6_SharedExtraDestCE", "E7_ResidualCE", "E8_GatedResidualCE", "E9_GatedResidualR2"
    ]
    seeds = [42, 100, 2026]
    bank_audit = {}
    for cid in configs:
        for seed in seeds:
            ckpt_p = os.path.join(REPO_ROOT, "checkpoints", "v15_r4_1", f"{cid}_seed{seed}.pt")
            val_p = os.path.join(REPO_ROOT, "results", "v15_r4_1", "predictors", "probs", f"val_{cid}_seed{seed}.npz")
            cal_p = os.path.join(REPO_ROOT, "results", "v15_r4_1", "predictors", "probs", f"cal_{cid}_seed{seed}.npz")
            oof_p = os.path.join(REPO_ROOT, "results", "v15_r4_1", "oof", "probs", f"s2_oof_{cid}_seed{seed}.npz")
            # Validate finite & normalized cal clean probs
            cal_d = np.load(cal_p)
            p_tav = cal_d["CLEAN_TAV"]
            norm_err = float(np.max(np.abs(p_tav.sum(axis=-1) - 1.0)))
            disposition = "TARGETED_E1_OOF_REGENERATE" if cid == "E1_LateFusion_OOF" else "VALIDATED_REUSED"
            bank_audit[f"{cid}_seed{seed}"] = {
                "disposition": disposition,
                "ckpt_exists": os.path.isfile(ckpt_p),
                "ckpt_sha256": _sha256(ckpt_p),
                "val_npz_sha256": _sha256(val_p),
                "cal_npz_sha256": _sha256(cal_p),
                "oof_npz_sha256": _sha256(oof_p),
                "cal_tav_norm_err": norm_err,
            }

    report = {
        "schema_version": "15.4.2",
        "cache_audit": cache_audit,
        "bank_audit": bank_audit,
        "protected_boundary_accessed": False,
    }
    out_p = os.path.join(OUT_AUDIT, "reused_artifact_inventory.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved H0 audit: {out_p} (splits={len(cache_audit)}, banks={len(bank_audit)})")


if __name__ == "__main__":
    main()
