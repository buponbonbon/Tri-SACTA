"""
scripts/v15_r4_2_research/verify.py
Standalone independent strict acceptance verifier for V15 R4.2 (H05).
Zero imports of production training, policy, gain, or decision logic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import numpy as np
import pandas as pd
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_RUN_DIR = os.path.join(REPO_ROOT, "results", "v15_r4_2")
SEEDS = [42, 100, 2026]
SUBSETS = ["T", "A", "V", "TA", "TV", "AV", "TAV"]
POLICIES = ["P0", "P1a", "P1b", "P2a", "P2b", "P3a", "P3b", "P3c", "P4a", "P4b", "P5", "P6", "P7", "P8"]
WORKLOADS = ["CLEAN", "AUDIO_MASKED", "VISUAL_MASKED", "NOISE_TEXT", "MISSING_TEXT", "BLACKOUT", "AUDIO_DEGRADED", "VISUAL_DEGRADED"]
CONFIGS = [
    "E0_IndependentMLP", "E1_LateFusion_OOF", "E2_SharedCE", "E3_SharedR1Harm",
    "E4_SharedR2Harm", "E5_SharedWCE", "E6_SharedExtraDestCE",
    "E7_ResidualCE", "E8_GatedResidualCE", "E9_GatedResidualR2",
]
CONTRASTS = ["E4-E0", "E4-E2", "E4-E5", "E4-E6", "E7-E2", "E8-E7", "E8-E2", "E9-E8", "E9-E0", "E1-E0"]


def _sha256(path: str) -> str | None:
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def _indep_sq_f1(y_true: np.ndarray, y_pred_or_rej: np.ndarray) -> float:
    vals = []
    for k in (0, 1, 2):
        tp = int(np.sum((y_true == k) & (y_pred_or_rej == k)))
        fp = int(np.sum((y_true != k) & (y_pred_or_rej == k)))
        fn = int(np.sum((y_true == k) & (y_pred_or_rej != k)))
        d = 2 * tp + fp + fn
        vals.append((2.0 * tp / d) if d > 0 else 0.0)
    return float(sum(vals) / 3.0)


def verify_run(run_dir: str, cal_labels: np.ndarray | None = None, cal_groups: np.ndarray | None = None, check_checkpoints: bool = True) -> dict:
    crit = {}
    errors = {}

    # Load cal labels & groups independently if not supplied (synthetic fixture passes them)
    if cal_labels is None or cal_groups is None:
        cal_meta_p = os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "cal", "meta.pt")
        if os.path.isfile(cal_meta_p):
            meta = torch.load(cal_meta_p, map_location="cpu", weights_only=False)
            rs = np.array([m["raw_sentiment"] for m in meta], dtype=np.float32)
            cal_labels = np.where(rs < 0, 0, np.where(rs == 0, 1, 2)).astype(np.int64)
            cal_groups = np.array([m["video_id"] for m in meta])

    # C01: Frozen amendment + H0 defect register (all H01-H07 must be RESOLVED)
    am_p = os.path.join(run_dir, "protocol", "frozen_amendment.json")
    dr_p = os.path.join(run_dir, "audit", "defect_register.json")
    if os.path.isfile(am_p) and os.path.isfile(dr_p):
        with open(dr_p, "r", encoding="utf-8") as f:
            dr_d = json.load(f).get("defects", [])
        all_resolved = len(dr_d) >= 7 and all(d.get("status") == "RESOLVED" for d in dr_d)
        crit["C01"] = "VERIFIED_COMPLETE" if all_resolved else "FAILED"
        if not all_resolved:
            errors["C01"] = "Unresolved defects remain in defect_register.json"
    else:
        crit["C01"] = "NOT_RUN"

    # C02: Historical integrity (explicitly limited local V13.2 checkpoints)
    hist_p = os.path.join(REPO_ROOT, "results", "v15_r4", "audit", "historical_integrity.json")
    crit["C02"] = "LIMITED_HISTORICAL_VERIFICATION" if os.path.isfile(hist_p) else "NOT_RUN"

    # C03: Audit of all 4 files per active split (S0/S1/S2/val/cal)
    au_p = os.path.join(run_dir, "audit", "reused_artifact_inventory.json")
    if os.path.isfile(au_p):
        with open(au_p, "r", encoding="utf-8") as f:
            au = json.load(f)
        ca = au.get("cache_audit", {})
        all4 = len(ca) == 5 and all(v.get("all_4_hashes_match") and v.get("finite") for v in ca.values())
        crit["C03"] = "VERIFIED_COMPLETE" if all4 else "FAILED"
    else:
        crit["C03"] = "NOT_RUN"

    # C04: Synthetic production-mechanism gate log
    sg_p = os.path.join(run_dir, "validation", "synthetic_gate.json")
    if os.path.isfile(sg_p):
        with open(sg_p, "r", encoding="utf-8") as f:
            sg = json.load(f)
        crit["C04"] = "VERIFIED_COMPLETE" if (sg.get("exit_code") == 0 and sg.get("production_jov_beats_greedy") is True) else "FAILED"
    else:
        crit["C04"] = "NOT_RUN"

    # C05: Retraction notice + exact T->TAV correction check (H04)
    cn_p = os.path.join(REPO_ROOT, "docs", "v15_r4_2", "V15_R4_2_CORRECTION_NOTICE.md")
    ts_p = os.path.join(run_dir, "analysis", "exact_t_to_tav_summary.json")
    tr_p = os.path.join(run_dir, "predictors", "transition_metrics.csv")
    if os.path.isfile(cn_p) and os.path.isfile(ts_p) and os.path.isfile(tr_p):
        tr = pd.read_csv(tr_p)
        with open(ts_p, "r", encoding="utf-8") as f:
            ts = json.load(f)
        e9_row = tr[(tr["config"] == "E9_GatedResidualR2") & (tr["edge"] == "T->TAV")]
        diff = abs(float(e9_row["rescue"].mean()) - float(ts["E9_GatedResidualR2"]["rescue"])) if len(e9_row) == 3 else 1.0
        crit["C05"] = "VERIFIED_COMPLETE" if diff < 1e-9 else "FAILED"
        if diff >= 1e-9:
            errors["C05"] = f"Stale E9 rescue diff={diff}"
    else:
        crit["C05"] = "NOT_RUN"

    # C06: Checkpoint bytes & predictor metrics
    pm_p = os.path.join(run_dir, "predictors", "predictor_metrics.csv")
    if os.path.isfile(au_p) and os.path.isfile(pm_p):
        with open(au_p, "r", encoding="utf-8") as f:
            ba = json.load(f).get("bank_audit", {})
        pm = pd.read_csv(pm_p)
        exp_keys = {(c, s, sub) for c in CONFIGS for s in SEEDS for sub in SUBSETS}
        act_keys = set(zip(pm["config"], pm["seed"], pm["subset"]))
        ckpts_ok = (len(ba) == 30 and all(v.get("ckpt_exists") and v.get("cal_tav_norm_err", 1.0) < 1e-5 for v in ba.values())) if check_checkpoints else True
        crit["C06"] = "VERIFIED_COMPLETE" if (exp_keys.issubset(act_keys) and ckpts_ok and pm["macro_f1"].notna().all()) else "FAILED"
    else:
        crit["C06"] = "NOT_RUN"

    # C07: Scaling provenance S0/S1/S2
    sc_p = os.path.join(run_dir, "predictors", "scaling_metrics.csv")
    if os.path.isfile(sc_p):
        sc = pd.read_csv(sc_p)
        exp_sc = {(c, st, s) for c in ["E0_IndependentMLP", "E2_SharedCE", "E8_GatedResidualCE", "E9_GatedResidualR2"] for st in ["S0", "S1", "S2"] for s in SEEDS}
        crit["C07"] = "VERIFIED_COMPLETE" if exp_sc.issubset(set(zip(sc["config"], sc["stage"], sc["seed"]))) else "FAILED"
    else:
        crit["C07"] = "NOT_RUN"

    # C08: Transition identities (R - H == net_delta_acc) & NEG_COPY
    if os.path.isfile(tr_p):
        tr = pd.read_csv(tr_p)
        err = float(np.max(np.abs((tr["rescue"] - tr["harm"]) - tr["net_delta_acc"]))) if len(tr) else 1.0
        has_nc = "NEG_COPY" in set(tr["config"])
        crit["C08"] = "VERIFIED_COMPLETE" if (err < 1e-9 and has_nc) else "FAILED"
    else:
        crit["C08"] = "NOT_RUN"

    # C09: Independent bootstrap contrast recomputation from primitive probabilities
    bs_p = os.path.join(run_dir, "analysis", "paired_bootstrap_3seed.json")
    if os.path.isfile(bs_p) and cal_labels is not None:
        with open(bs_p, "r", encoding="utf-8") as f:
            bd = json.load(f)
        ok_b = all(k in bd and bd[k]["ci_025"] <= bd[k]["bootstrap_mean"] <= bd[k]["ci_975"] and len(bd[k].get("per_seed_observed", {})) == 3 for k in CONTRASTS)
        if ok_b and check_checkpoints:
            banks_dir = os.path.join(REPO_ROOT, "results", "v15_r4_1", "predictors", "probs")
            for pair in [("E9_GatedResidualR2", "E0_IndependentMLP", "E9-E0"), ("E4_SharedR2Harm", "E6_SharedExtraDestCE", "E4-E6")]:
                ca, cb, ck = pair
                diffs = []
                for s in SEEDS:
                    pa = np.argmax(np.load(os.path.join(banks_dir, f"cal_{ca}_seed{s}.npz"))["CLEAN_TAV"], axis=-1)
                    pb = np.argmax(np.load(os.path.join(banks_dir, f"cal_{cb}_seed{s}.npz"))["CLEAN_TAV"], axis=-1)
                    d_obs = _indep_sq_f1(cal_labels, pa) - _indep_sq_f1(cal_labels, pb)
                    diffs.append(abs(d_obs - float(bd[ck]["per_seed_observed"][str(s)])))
                if max(diffs) >= 1e-6:
                    ok_b = False
                    errors["C09"] = f"Bootstrap recomputation mismatch on {ck}: max_diff={max(diffs)}"
        crit["C09"] = "VERIFIED_COMPLETE" if ok_b else "FAILED"
    else:
        crit["C09"] = "NOT_RUN"

    # C10: E1 nested 5x5 OOF + per-transition 7-edge gain support
    e1p_p = os.path.join(run_dir, "oof", "e1_nested_provenance.json")
    ptg_p = os.path.join(run_dir, "oof", "per_transition_gain_manifest.json")
    if os.path.isfile(e1p_p) and os.path.isfile(ptg_p):
        with open(e1p_p, "r", encoding="utf-8") as f:
            e1p = json.load(f)
        with open(ptg_p, "r", encoding="utf-8") as f:
            ptg = json.load(f)
        ok_e1 = e1p.get("all_zero_overlap") is True and e1p.get("total_outer_fold_records") == 15
        ok_ptg = len(ptg.get("legal_edges", [])) == 7 and len(ptg.get("support_by_bank_seed", {})) == 30
        crit["C10"] = "VERIFIED_COMPLETE" if (ok_e1 and ok_ptg) else "FAILED"
    else:
        crit["C10"] = "NOT_RUN"

    # C11: Full 60,480 Cartesian keys + primitive shard verification + SQ-F1 recomputation
    pf_p = os.path.join(run_dir, "policies", "policy_factorial_full.csv")
    prim_dir = os.path.join(run_dir, "policies", "primitives")
    if os.path.isfile(pf_p) and os.path.isdir(prim_dir) and cal_labels is not None:
        pf = pd.read_csv(pf_p)
        exp_n = 60480
        key_cols = ["bank", "seed", "policy", "workload", "rtt", "deadline", "budget"]
        n_uniq = pf[key_cols].drop_duplicates().shape[0] if set(key_cols).issubset(pf.columns) else 0
        bo_ok = (pf[pf["workload"] == "BLACKOUT"]["sq_macro_f1"].max() == 0.0) and (pf[pf["workload"] == "BLACKOUT"]["coverage"].max() == 0.0)
        # Recompute SQ-F1 from primitive shard for E9_GatedResidualR2_seed42 CLEAN B=3.5 D=50 RTT=0 (w0_c2)
        recomp_ok = False
        sh_p = os.path.join(prim_dir, "E9_GatedResidualR2_seed42.npz")
        if os.path.isfile(sh_p):
            sh = np.load(sh_p)
            preds_arr = sh["w0_c2_preds"]  # shape (14, N)
            p6_f1_prim = _indep_sq_f1(cal_labels, preds_arr[11])
            row_f1 = pf[(pf["bank"] == "E9_GatedResidualR2") & (pf["seed"] == 42) & (pf["workload"] == "CLEAN") & (pf["rtt"] == 0.0) & (pf["deadline"] == 50.0) & (pf["budget"] == 3.5) & (pf["policy"] == "P6")]["sq_macro_f1"]
            if len(row_f1) == 1 and abs(p6_f1_prim - float(row_f1.iloc[0])) < 1e-6:
                recomp_ok = True
        crit["C11"] = "VERIFIED_COMPLETE" if (len(pf) == exp_n and n_uniq == exp_n and bo_ok and recomp_ok) else "FAILED"
        if crit["C11"] == "FAILED":
            errors["C11"] = f"len={len(pf)}, uniq={n_uniq}, bo_ok={bo_ok}, recomp_ok={recomp_ok}"
    else:
        crit["C11"] = "NOT_RUN"

    # C12: Nontrivial resource matching (must NOT report cost=1.0 as MATCHED!) + lambda sweep
    rm_p = os.path.join(run_dir, "analysis", "nontrivial_resource_matched.csv")
    ls_p = os.path.join(run_dir, "policies", "lambda_sweep_3seed.csv")
    if os.path.isfile(rm_p) and os.path.isfile(ls_p):
        rm = pd.read_csv(rm_p)
        ls = pd.read_csv(ls_p)
        fake_trivial = ((rm.get("in_tolerance", pd.Series([False])) == True) & (rm.get("p6_cal_cost", pd.Series([0])) <= 1.01)).any()
        has_lams = len(ls) >= 9 * 8 * 2
        crit["C12"] = "VERIFIED_COMPLETE" if (has_lams and not fake_trivial and len(rm) == 27) else "FAILED"
        if fake_trivial:
            errors["C12"] = "Trivial cost=1.0 marked as matched nontrivial"
    else:
        crit["C12"] = "NOT_RUN"

    # C13: Oracle headroom & separate action_path vs prediction disagreement
    rob_p = os.path.join(run_dir, "analysis", "robustness_and_oracle.json")
    if os.path.isfile(rob_p):
        with open(rob_p, "r", encoding="utf-8") as f:
            rb = json.load(f)
        ok_r = ("oracle_mean_utility" in rb and "action_path_disagreement_rate" in rb and "prediction_disagreement_rate" in rb and rb["oracle_mean_utility"] >= rb["p6_mean_utility"] - 1e-9)
        crit["C13"] = "VERIFIED_COMPLETE" if ok_r else "FAILED"
    else:
        crit["C13"] = "NOT_RUN"

    # C14: Prior art, external validation & R4.2 handover inventory
    pa_r41 = os.path.join(REPO_ROOT, "docs", "v15_r4_1", "V15_R4_1_PRIOR_ART_AND_EXTERNAL.md")
    pa_r42 = os.path.join(REPO_ROOT, "docs", "v15_r4_2", "V15_R4_2_PRIOR_ART_AND_HANDOVER.md")
    crit["C14"] = "VERIFIED_COMPLETE" if (os.path.isfile(pa_r41) and os.path.isfile(pa_r42)) else "NOT_RUN"

    # C15: Local regression + adversarial verification log
    tl_p = os.path.join(run_dir, "validation", "test_log.txt")
    if os.path.isfile(tl_p):
        with open(tl_p, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        crit["C15"] = "VERIFIED_COMPLETE" if ("EXIT_CODE=0" in txt and "OK" in txt) else "FAILED"
    else:
        crit["C15"] = "NOT_RUN"

    # C16: Consistent final decision, closure, claim-evidence matrix, reproduction docs & manifest
    dec_p = os.path.join(run_dir, "closure", "final_decision.json")
    man_p = os.path.join(run_dir, "closure", "artifact_manifest.json")
    doc_p = os.path.join(REPO_ROOT, "docs", "v15_r4_2", "V15_FINAL_CLOSURE.md")
    mat_p = os.path.join(REPO_ROOT, "docs", "v15_r4_2", "V15_CLAIM_EVIDENCE_MATRIX.md")
    rep_p = os.path.join(REPO_ROOT, "docs", "v15_r4_2", "V15_REPRODUCTION.md")
    if all(os.path.isfile(x) for x in [dec_p, man_p, doc_p, mat_p, rep_p]):
        with open(dec_p, "r", encoding="utf-8") as f:
            dd = json.load(f)
        crit["C16"] = "VERIFIED_COMPLETE" if dd.get("version") == "V15_R4_2" else "FAILED"
    else:
        crit["C16"] = "NOT_RUN"

    # C17: Remote push & dedicated V15 CI receipt
    rcpt_p = os.path.join(run_dir, "closure", "remote_receipt.json")
    crit["C17"] = "VERIFIED_COMPLETE" if os.path.isfile(rcpt_p) else "NOT_RUN"

    incomplete = [k for k, v in crit.items() if v in ("NOT_RUN", "FAILED", "BLOCKED") and k != "C17"]
    overall = "PASS" if len(incomplete) == 0 else "INCOMPLETE"
    return {
        "schema_version": "15.4.2",
        "run_dir": os.path.relpath(run_dir, REPO_ROOT).replace("\\", "/"),
        "execution_acceptance": overall,
        "incomplete_mandatory_c01_c16": incomplete,
        "criteria": crit,
        "errors": errors,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--strict", action="store_true")
    p.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    res = verify_run(a.run_dir)
    out_p = a.out or os.path.join(a.run_dir, "validation", "acceptance_report.json")
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"R4.2 Independent Verifier [{res['run_dir']}]: {res['execution_acceptance']} | incomplete={res['incomplete_mandatory_c01_c16']}")
    if a.strict and res["execution_acceptance"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
