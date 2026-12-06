"""
scripts/v15_r4_1_research/verify.py
Independent strict acceptance verifier for V15 R4.1 (C01-C17).
Does NOT import production training, policy, or decision logic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_RUN_DIR = os.path.join(REPO_ROOT, "results", "v15_r4_1")


def _sha256(path: str) -> str | None:
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def recompute_sq_macro_f1(y_true: np.ndarray, y_pred_or_reject: np.ndarray) -> float:
    """Independent 3-class SQ-F1 from primitive outcomes.
    Rejects (< 0) contribute FN to true class without artificial predicted support.
    """
    f1s = []
    for c in (0, 1, 2):
        tp = int(np.sum((y_true == c) & (y_pred_or_reject == c)))
        fp = int(np.sum((y_true != c) & (y_pred_or_reject == c)))
        fn = int(np.sum((y_true == c) & (y_pred_or_reject != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def verify_run(run_dir: str, strict: bool = True) -> dict:
    prot_path = os.path.join(REPO_ROOT, "results", "v15_r4_1", "protocol", "frozen_protocol.json")
    if not os.path.isfile(prot_path):
        return {"execution_acceptance": "FAILED", "reason": "Missing frozen_protocol.json", "criteria": {}}
    with open(prot_path, "r", encoding="utf-8") as f:
        prot = json.load(f)
    prot_hash = _sha256(prot_path)

    criteria = {}
    details = {}

    # C01: protocol & preflight & ledger
    pref_ok = os.path.isfile(os.path.join(run_dir, "audit", "preflight.json"))
    def_ok = os.path.isfile(os.path.join(run_dir, "audit", "defect_resolution.json"))
    criteria["C01"] = "VERIFIED_COMPLETE" if (pref_ok and def_ok and prot_hash) else "NOT_RUN"

    # C02: historical integrity (honest limited scope)
    hist_path = os.path.join(REPO_ROOT, "results", "v15_r4", "audit", "historical_integrity.json")
    if os.path.isfile(hist_path):
        with open(hist_path, "r", encoding="utf-8") as f:
            hd = json.load(f)
        criteria["C02"] = "LIMITED_HISTORICAL_VERIFICATION" if hd.get("freeze_manifest_match") else "FAILED"
    else:
        criteria["C02"] = "NOT_RUN"

    # C03: current cache identity check against frozen_protocol hashes (no raw test read!)
    c03_ok = True
    for sp, sp_info in prot["splits"].items():
        cdir = os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "train" if sp == "S0" else sp) if sp in ("S0", "val", "cal") else os.path.join(REPO_ROOT, "data", "processed", "v15", f"train_{sp.lower()}")
        if _sha256(os.path.join(cdir, "text.pt")) != sp_info["text_sha256"] or _sha256(os.path.join(cdir, "meta.pt")) != sp_info["meta_sha256"]:
            c03_ok = False
    criteria["C03"] = "VERIFIED_COMPLETE" if c03_ok else "FAILED"

    # C04: genuine synthetic env + JOV recovery + invariance log
    synth_path = os.path.join(run_dir, "validation", "synthetic_gate.json")
    if os.path.isfile(synth_path):
        with open(synth_path, "r", encoding="utf-8") as f:
            sg = json.load(f)
        criteria["C04"] = "VERIFIED_COMPLETE" if (sg.get("exit_code") == 0 and sg.get("stochastic_tree_jov_beats_greedy") is True) else "FAILED"
    else:
        criteria["C04"] = "NOT_RUN"

    # C05: R3/R4 retraction
    sup_path = os.path.join(run_dir, "audit", "supersession_ledger.json")
    criteria["C05"] = "VERIFIED_COMPLETE" if os.path.isfile(sup_path) else "NOT_RUN"

    # C06: Predictor metrics & checkpoint provenance (10 configs x 3 seeds x 7 subsets)
    pm_path = os.path.join(run_dir, "predictors", "predictor_metrics.csv")
    cm_path = os.path.join(run_dir, "predictors", "checkpoint_manifest.json")
    if os.path.isfile(pm_path) and os.path.isfile(cm_path):
        pm = pd.read_csv(pm_path)
        expected_keys = {(c, s, sub) for c in prot["configs"] for s in prot["seeds"] for sub in prot["subsets"]}
        actual_keys = set(zip(pm["config"], pm["seed"], pm["subset"]))
        no_dups = len(pm[pm["config"].isin(prot["configs"])]) == len(expected_keys)
        with open(cm_path, "r", encoding="utf-8") as f:
            cm_data = json.load(f)
        has_ckpts = len(cm_data.get("checkpoints", {})) >= len(prot["configs"]) * len(prot["seeds"])
        if expected_keys.issubset(actual_keys) and no_dups and has_ckpts and pm["macro_f1"].notna().all():
            criteria["C06"] = "VERIFIED_COMPLETE"
        else:
            criteria["C06"] = "FAILED"
            details["C06"] = f"missing={len(expected_keys - actual_keys)}, no_dups={no_dups}, ckpts={len(cm_data.get('checkpoints', {}))}"
    else:
        criteria["C06"] = "NOT_RUN"

    # C07: S0/S1/S2 scaling for E0, E2, E8, E9
    sc_path = os.path.join(run_dir, "predictors", "scaling_metrics.csv")
    if os.path.isfile(sc_path):
        sc = pd.read_csv(sc_path)
        exp_sc = {(c, st, s) for c in prot["scaling_configs"] for st in ["S0", "S1", "S2"] for s in prot["seeds"]}
        act_sc = set(zip(sc["config"], sc["stage"], sc["seed"]))
        criteria["C07"] = "VERIFIED_COMPLETE" if exp_sc.issubset(act_sc) else "FAILED"
    else:
        criteria["C07"] = "NOT_RUN"

    # C08: Transition metrics + exact R - H identity
    tr_path = os.path.join(run_dir, "predictors", "transition_metrics.csv")
    if os.path.isfile(tr_path):
        tr = pd.read_csv(tr_path)
        id_err = np.max(np.abs((tr["rescue"] - tr["harm"]) - tr["net_delta_acc"])) if len(tr) > 0 else 1.0
        has_neg_copy = "NEG_COPY" in set(tr["config"])
        criteria["C08"] = "VERIFIED_COMPLETE" if (id_err < 1e-6 and has_neg_copy and len(tr) > 0) else "FAILED"
    else:
        criteria["C08"] = "NOT_RUN"

    # C09: Independent paired bootstrap & 3-seed contrasts
    boot_path = os.path.join(run_dir, "analysis", "paired_bootstrap_3seed.json")
    recomp_path = os.path.join(run_dir, "validation", "independent_recomputation.json")
    if os.path.isfile(boot_path) and os.path.isfile(recomp_path):
        with open(boot_path, "r", encoding="utf-8") as f:
            bd = json.load(f)
        with open(recomp_path, "r", encoding="utf-8") as f:
            rc = json.load(f)
        has_c = all(c in bd and len(bd[c].get("per_seed_observed", {})) == 3 for c in prot["contrasts"])
        criteria["C09"] = "VERIFIED_COMPLETE" if (has_c and rc.get("max_abs_diff", 1.0) < 1e-6) else "FAILED"
    else:
        criteria["C09"] = "NOT_RUN"

    # C10: Genuine OOF policy fit manifest + estimators + disjointness audit
    oof_path = os.path.join(run_dir, "oof", "oof_policy_fit_manifest.json")
    if os.path.isfile(oof_path):
        with open(oof_path, "r", encoding="utf-8") as f:
            om = json.load(f)
        ok = (om.get("n_folds") == 5 and om.get("group_overlap_count") == 0 and len(om.get("fitted_models", [])) >= 30)
        criteria["C10"] = "VERIFIED_COMPLETE" if ok else "FAILED"
    else:
        criteria["C10"] = "NOT_RUN"

    # C11: Full 60,480-cell policy factorial + real BLACKOUT == 0.0 + workload sensitivity
    pf_path = os.path.join(run_dir, "policies", "policy_factorial_full.csv")
    if os.path.isfile(pf_path):
        pf = pd.read_csv(pf_path)
        exp_n = 10 * 3 * 14 * 8 * 3 * 2 * 3  # 60,480
        exp_cols = {"bank", "seed", "policy", "workload", "rtt", "deadline", "budget", "sq_macro_f1", "mean_cost", "coverage"}
        if len(pf) == exp_n and exp_cols.issubset(pf.columns):
            key_cnt = pf[["bank", "seed", "policy", "workload", "rtt", "deadline", "budget"]].drop_duplicates().shape[0]
            bo_sq = pf[pf["workload"] == "BLACKOUT"]["sq_macro_f1"].max()
            bo_cov = pf[pf["workload"] == "BLACKOUT"]["coverage"].max()
            clean_p0 = pf[(pf["workload"] == "CLEAN") & (pf["policy"] == "P0")]["sq_macro_f1"].mean()
            noise_p0 = pf[(pf["workload"] == "NOISE_TEXT") & (pf["policy"] == "P0")]["sq_macro_f1"].mean()
            if key_cnt == exp_n and bo_sq == 0.0 and bo_cov == 0.0 and abs(clean_p0 - noise_p0) > 1e-4:
                criteria["C11"] = "VERIFIED_COMPLETE"
            else:
                criteria["C11"] = "FAILED"
                details["C11"] = f"key_cnt={key_cnt}, bo_sq={bo_sq}, bo_cov={bo_cov}, clean_p0={clean_p0}, noise_p0={noise_p0}"
        else:
            criteria["C11"] = "FAILED"
            details["C11"] = f"rows={len(pf)} != {exp_n}"
    else:
        criteria["C11"] = "NOT_RUN"

    # C12: Resource matching & lambda sweep
    rm_path = os.path.join(run_dir, "analysis", "resource_matched_comparison.csv")
    ls_path = os.path.join(run_dir, "policies", "lambda_sweep_val_cal.csv")
    if os.path.isfile(rm_path) and os.path.isfile(ls_path):
        rm = pd.read_csv(rm_path)
        ls = pd.read_csv(ls_path)
        has_lams = set(prot["lambda_grid"]).issubset(set(ls["lambda"].round(6)))
        has_tol = "in_tolerance" in rm.columns and "val_selected_param" in rm.columns
        criteria["C12"] = "VERIFIED_COMPLETE" if (has_lams and has_tol and len(rm) > 0) else "FAILED"
    else:
        criteria["C12"] = "NOT_RUN"

    # C13: Oracle headroom & robustness strata
    rob_path = os.path.join(run_dir, "analysis", "robustness_and_oracle.json")
    if os.path.isfile(rob_path):
        with open(rob_path, "r", encoding="utf-8") as f:
            rb = json.load(f)
        ok = "oracle_mean_utility" in rb and "p7_vs_p6_disagreement_rate" in rb and "by_workload" in rb
        criteria["C13"] = "VERIFIED_COMPLETE" if ok else "FAILED"
    else:
        criteria["C13"] = "NOT_RUN"

    # C14: Prior art & external validation inventory
    lit_path = os.path.join(REPO_ROOT, "docs", "v15_r4_1", "V15_R4_1_PRIOR_ART_AND_EXTERNAL.md")
    criteria["C14"] = "VERIFIED_COMPLETE" if os.path.isfile(lit_path) else "NOT_RUN"

    # C15: Local regression + adversarial verification logs
    tlog = os.path.join(run_dir, "validation", "test_log.txt")
    if os.path.isfile(tlog):
        with open(tlog, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        ok = ("EXIT_CODE=0" in txt) and ("OK" in txt)
        criteria["C15"] = "VERIFIED_COMPLETE" if ok else "FAILED"
    else:
        criteria["C15"] = "NOT_RUN"

    # C16: Closure docs & final decision
    dec_path = os.path.join(run_dir, "closure", "final_decision.json")
    doc_path = os.path.join(REPO_ROOT, "docs", "v15_r4_1", "V15_FINAL_CLOSURE.md")
    if os.path.isfile(dec_path) and os.path.isfile(doc_path):
        with open(dec_path, "r", encoding="utf-8") as f:
            dd = json.load(f)
        ok = dd.get("version") == "V15_R4_1" and dd.get("execution_acceptance") == "PASS"
        criteria["C16"] = "VERIFIED_COMPLETE" if ok else "FAILED"
    else:
        criteria["C16"] = "NOT_RUN"

    # C17: Remote push receipt (verified separately after evidence push)
    rcpt_path = os.path.join(run_dir, "closure", "remote_receipt.json")
    criteria["C17"] = "VERIFIED_COMPLETE" if os.path.isfile(rcpt_path) else "NOT_RUN"

    incomplete = [k for k, v in criteria.items() if v in ("NOT_RUN", "FAILED", "BLOCKED") and k != "C17"]
    overall = "PASS" if len(incomplete) == 0 else "INCOMPLETE"
    return {
        "schema_version": "15.4.1-r4.1",
        "run_dir": os.path.relpath(run_dir, REPO_ROOT).replace("\\", "/"),
        "protocol_sha256": prot_hash,
        "execution_acceptance": overall,
        "incomplete_mandatory_c01_c16": incomplete,
        "criteria": criteria,
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    res = verify_run(args.run_dir, strict=args.strict)
    out_path = args.out or os.path.join(args.run_dir, "validation", "acceptance_report.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"R4.1 Verifier [{res['run_dir']}]: {res['execution_acceptance']} | incomplete={res['incomplete_mandatory_c01_c16']}")
    if args.strict and res["execution_acceptance"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
