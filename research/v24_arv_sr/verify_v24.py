"""
research/v24_arv_sr/verify_v24.py

Gate G5: Independent Strict Verification & Reproducibility Suite for V24 (ARV-SR).
Usage:
    python research/v24_arv_sr/verify_v24.py --strict
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import arv_sr
import test_g1_exact_enumeration


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _binom_mc_upper(n_trials: int, alpha: float = 0.05, conf: float = 0.999) -> float:
    """Exact Clopper/Binomial 99.9% upper envelope for empirical breach rate under true p <= alpha."""
    k_max = int(binom.ppf(conf, n_trials, alpha))
    return (k_max + 1e-9) / n_trials


def check_g0_protocol_lock() -> dict:
    lock_file = HERE / "protocol.sha256"
    if not lock_file.exists():
        return {"pass": False, "error": "protocol.sha256 missing"}
    checked = {}
    ok = True
    for raw in lock_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        expected_hash = parts[0].lower()
        fname = parts[-1].lstrip("*")
        fpath = HERE / fname
        if not fpath.exists():
            checked[fname] = {"match": False, "error": "missing"}
            ok = False
            continue
        actual_hash = _sha256(fpath)
        match = actual_hash == expected_hash
        checked[fname] = {"expected": expected_hash, "actual": actual_hash, "match": match}
        if not match:
            ok = False
    return {"pass": ok, "files": checked}


def check_g1_exact_math() -> dict:
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_g1_exact_enumeration)
    runner = unittest.TextTestRunner(verbosity=0)
    res = runner.run(suite)
    return {
        "pass": res.wasSuccessful() and res.testsRun >= 12,
        "tests_run": res.testsRun,
        "failures": len(res.failures),
        "errors": len(res.errors),
    }


def check_zero_leakage_and_git_boundary() -> dict:
    issues = []
    # 1. Inspect build_pilot_strata signature
    import inspect
    sig = list(inspect.signature(arv_sr.build_pilot_strata).parameters.keys())
    if "target_diffs" in sig or "target_labels" in sig:
        issues.append(f"build_pilot_strata signature contains target labels: {sig}")

    # 2. Verify G3 separates predicted weights (w_hat from pilot) from eval_weights (t_w) and enforces SST-2 val-only
    g3_src = (HERE / "g3_gpu_transformer_cascade.py").read_text(encoding="utf-8")
    if "eval_weights=t_w" not in g3_src or "weights=w_hat" not in g3_src:
        issues.append("g3_gpu_transformer_cascade.py does not strictly separate pilot-predicted weights from realized eval_weights")
    if "_sst2_validation_only" not in g3_src:
        issues.append("g3_gpu_transformer_cascade.py missing strict unseen SST-2 validation-only slice")

    # 3. Verify zero .tex or .pdf manuscript files inside research/v24_arv_sr
    bad_ext = [str(p.relative_to(HERE)) for p in HERE.rglob("*") if p.suffix.lower() in {".tex", ".pdf", ".aux", ".bbl", ".log"}]
    if bad_ext:
        issues.append(f"Manuscript artifacts found inside git directory research/v24_arv_sr: {bad_ext}")

    return {"pass": len(issues) == 0, "issues": issues, "build_pilot_strata_sig": sig}


def check_g2_results() -> dict:
    p = HERE / "results_g2_algorithm_strength.json"
    if not p.exists():
        return {"pass": False, "error": f"{p.name} missing"}
    d = json.loads(p.read_text(encoding="utf-8"))
    clean = d["clean"]
    shift = d["shift"]
    issues = []
    if len(clean) != 16:
        issues.append(f"Expected 16 clean batches, got {len(clean)}")
    if len(shift) != 10:
        issues.append(f"Expected 10 shift batches, got {len(shift)}")

    mc_ub = _binom_mc_upper(40, 0.05, 0.999)
    for tag, rows in [("clean", clean), ("shift", shift)]:
        for mname in ["ARV_SR_Anytime", "ARV_SR_Exact"]:
            mean_br = float(np.mean([r["methods"][mname]["breach_rate"] for r in rows]))
            max_br = float(np.max([r["methods"][mname]["breach_rate"] for r in rows]))
            if mean_br > 0.055:
                issues.append(f"G2 {tag} {mname} macro mean_breach={mean_br:.4f} > 0.055")
            if max_br > mc_ub:
                issues.append(f"G2 {tag} {mname} max_breach={max_br:.4f} > 99.9% MC envelope {mc_ub:.4f}")

    ppr_clean = float(np.mean([r["methods"]["Uniform_PPR"]["saved_pct"] for r in clean]))
    arv_ex_clean = float(np.mean([r["methods"]["ARV_SR_Exact"]["saved_pct"] for r in clean]))
    v21_shift = float(np.mean([r["methods"]["V21_StaticRanked"]["saved_pct"] for r in shift]))
    arv_ex_shift = float(np.mean([r["methods"]["ARV_SR_Exact"]["saved_pct"] for r in shift]))

    if (arv_ex_clean - ppr_clean) < 15.0:
        issues.append(f"G2.2 fail: ARV_SR_Exact - Uniform_PPR = {arv_ex_clean - ppr_clean:.2f} pp < 15.0 pp")
    if (arv_ex_shift - v21_shift) < 4.0:
        issues.append(f"G2.3 fail: Shift gain over V21 = {arv_ex_shift - v21_shift:.2f} pp < 4.0 pp")

    return {
        "pass": len(issues) == 0,
        "issues": issues,
        "clean_arv_exact_pct": round(arv_ex_clean, 2),
        "clean_ppr_pct": round(ppr_clean, 2),
        "clean_gain_over_ppr_pp": round(arv_ex_clean - ppr_clean, 2),
        "shift_arv_exact_pct": round(arv_ex_shift, 2),
        "shift_v21_pct": round(v21_shift, 2),
        "shift_gain_over_v21_pp": round(arv_ex_shift - v21_shift, 2),
    }


def check_g3_results() -> dict:
    p = HERE / "results_g3_gpu_transformer.json"
    if not p.exists():
        return {"pass": False, "error": f"{p.name} missing"}
    d = json.loads(p.read_text(encoding="utf-8"))
    issues = []
    if d["meta"].get("device") != "cuda":
        issues.append(f"G3 device is not cuda: {d['meta'].get('device')}")

    scens = d["scenarios"]
    phase = d["phase_transition"]
    if len(scens) < 5:
        issues.append(f"Expected >=5 GPU scenarios, got {len(scens)}")

    # Check small-batch collapse at N=20
    n20_rows = [r for r in phase if r["N"] == 20]
    for r in n20_rows:
        if abs(r["ceiling_pct"] - 5.0) > 0.05:
            issues.append(f"N=20 ceiling_pct={r['ceiling_pct']} != 5.0")
        if r["ARV_SR_Exact_calls"] > 10.0:
            issues.append(f"N=20 unexpected savings {r['ARV_SR_Exact_calls']}% > 10%")

    # Check >= 30% end-to-end verified GPU wall-time savings at N >= 500 (at least on in-domain NLP)
    large_in = [r for r in phase if r["N"] >= 1000]
    max_wall_sav = max((r["ARV_SR_Exact_wall"] for r in large_in), default=0.0)
    if max_wall_sav < 30.0:
        issues.append(f"G3 max end-to-end GPU wall-time savings at N>=1000 is {max_wall_sav:.2f}% < 30.0%")

    # Check strict unseen SST-2 validation split (N=600 from 872 validation-only items)
    sst_scens = [s for s in scens if s["scenario"] == "SST2_InDomain"]
    if sst_scens and sst_scens[0]["N"] != 600:
        issues.append(f"G3 SST2_InDomain N={sst_scens[0]['N']} != 600 (expected strict unseen validation-only slice)")

    # Check ARV-SR validity across all 5 GPU scenarios using exact per-method trial count
    for s in scens:
        for mname in ["ARV_SR_Anytime", "ARV_SR_Exact"]:
            nt = int(s["methods"][mname].get("n_trials", 80))
            mc_ub = _binom_mc_upper(nt, 0.05, 0.999)
            br = s["methods"][mname]["breach_rate"]
            if br > mc_ub:
                issues.append(f"G3 {s['scenario']} {mname} breach={br:.4f} > 99.9% MC envelope {mc_ub:.4f} (n={nt})")

    return {
        "pass": len(issues) == 0,
        "issues": issues,
        "gpu_name": d["meta"].get("gpu_name"),
        "max_wall_sav_pct_N_ge_1000": round(max_wall_sav, 2),
        "n_scenarios": len(scens),
    }


def check_g3b_vlm_results() -> dict:
    p = HERE / "results_g3b_vlm_multimodal.json"
    if not p.exists():
        return {"pass": False, "error": f"{p.name} missing"}
    d = json.loads(p.read_text(encoding="utf-8"))
    issues = []
    if d["meta"].get("device") != "cuda":
        issues.append(f"G3b VLM device is not cuda: {d['meta'].get('device')}")
    scens = d["scenarios"]
    if len(scens) != 5:
        issues.append(f"Expected 5 VLM scenarios, got {len(scens)}")

    for mname in ["ARV_SR_Anytime", "ARV_SR_Exact"]:
        mbr = float(np.mean([s["methods"][mname]["breach_rate"] for s in scens]))
        if mbr > 0.052:
            issues.append(f"G3b {mname} macro mean_breach={mbr:.4f} > 0.052")
        for s in scens:
            nt = int(s["methods"][mname].get("n_trials", 80))
            mc_ub = _binom_mc_upper(nt, 0.05, 0.999)
            br = s["methods"][mname]["breach_rate"]
            if br > mc_ub:
                issues.append(f"G3b {s['scenario']} {mname} breach={br:.4f} > 99.9% MC envelope {mc_ub:.4f} (n={nt})")

    mean_wall = float(np.mean([s["methods"]["ARV_SR_Exact"]["end2end_wall_sav_pct"] for s in scens]))
    any_wall = float(np.mean([s["methods"]["ARV_SR_Anytime"]["end2end_wall_sav_pct"] for s in scens]))
    ppr_wall = float(np.mean([s["methods"]["Uniform_PPR"]["end2end_wall_sav_pct"] for s in scens]))
    ss_wall = float(np.mean([s["methods"]["SpertusStark_GlobalSM"]["end2end_wall_sav_pct"] for s in scens]))
    if mean_wall < 55.0:
        issues.append(f"G3b ARV_SR_Exact mean wall savings={mean_wall:.2f}% < 55%")
    if any_wall <= ss_wall:
        issues.append(f"G3b ARV_SR_Anytime ({any_wall:.2f}%) did not beat SpertusStark ({ss_wall:.2f}%)")

    return {
        "pass": len(issues) == 0,
        "issues": issues,
        "gpu_name": d["meta"].get("gpu_name"),
        "arv_exact_macro_wall_pct": round(mean_wall, 2),
        "ppr_macro_wall_pct": round(ppr_wall, 2),
        "spertus_stark_macro_wall_pct": round(ss_wall, 2),
        "arv_exact_macro_breach": round(float(np.mean([s["methods"]["ARV_SR_Exact"]["breach_rate"] for s in scens])), 4),
    }


def check_g3c_generative_llm_results() -> dict:
    p = HERE / "results_g3c_generative_llm.json"
    if not p.exists():
        return {"pass": False, "error": f"{p.name} missing"}
    d = json.loads(p.read_text(encoding="utf-8"))
    issues = []
    if d["meta"].get("device") != "cuda":
        issues.append(f"G3c device is not cuda: {d['meta'].get('device')}")
    scens = d["scenarios"]
    if len(scens) < 4:
        issues.append(f"Expected >=4 G3c scenarios, got {len(scens)}")

    for s in scens:
        for mname in ("ARV_SR_Anytime_Cont", "ARV_SR_Exact_Cont"):
            nt = int(s["methods"][mname]["n_trials"])
            mc_ub = _binom_mc_upper(nt, 0.05, 0.999)
            br = s["methods"][mname]["breach_rate"]
            if br > mc_ub:
                issues.append(f"G3c {s['scenario']} {mname} breach={br:.4f} > 99.9% MC envelope {mc_ub:.4f}")
        ex = s["theorem4_expected_excess_beta010"]
        if ex["mean_excess"] > ex["beta"] + 1e-9:
            issues.append(f"G3c {s['scenario']} Thm 4 excess={ex['mean_excess']} > beta={ex['beta']}")

    # Check continuous ARV-SR-Exact-Cont beats Binary_Naive and Cont_SpertusStark on macro calls
    m_ex = float(np.mean([s["methods"]["ARV_SR_Exact_Cont"]["saved_calls_pct"] for s in scens]))
    m_bin = float(np.mean([s["methods"]["Binary_Naive_ARV_Exact"]["saved_calls_pct"] for s in scens]))
    m_an = float(np.mean([s["methods"]["ARV_SR_Anytime_Cont"]["saved_calls_pct"] for s in scens]))
    m_ss = float(np.mean([s["methods"]["Cont_SpertusStark_Global"]["saved_calls_pct"] for s in scens]))
    if m_ex <= m_bin:
        issues.append(f"G3c ARV_SR_Exact_Cont ({m_ex:.2f}%) did not beat Binary_Naive ({m_bin:.2f}%)")
    if m_an <= m_ss:
        issues.append(f"G3c ARV_SR_Anytime_Cont ({m_an:.2f}%) did not beat Cont_SpertusStark ({m_ss:.2f}%)")

    return {
        "pass": len(issues) == 0,
        "issues": issues,
        "gpu_name": d["meta"].get("gpu_name"),
        "macro_exact_cont_calls_pct": round(m_ex, 2),
        "macro_binary_naive_calls_pct": round(m_bin, 2),
        "macro_anytime_cont_calls_pct": round(m_an, 2),
        "macro_spertus_stark_cont_calls_pct": round(m_ss, 2),
    }


def check_g4_results() -> dict:
    p_sota = HERE / "results_g4_sota_showdown.json"
    p_abl = HERE / "results_g4_excess_and_ablation.json"
    if not p_sota.exists() or not p_abl.exists():
        return {"pass": False, "error": "G4 JSON outputs missing"}

    sota = json.loads(p_sota.read_text(encoding="utf-8"))
    abl = json.loads(p_abl.read_text(encoding="utf-8"))
    issues = []

    req_methods = {
        "Uniform_PPR", "SpertusStark_GlobalSM", "V21_StaticRanked",
        "LTT_Calibration", "SUPG_IS", "BARGAIN_Search",
        "ARV_SR_Anytime", "ARV_SR_Exact",
    }
    if set(sota["clean_macro"].keys()) != req_methods:
        issues.append(f"G4 methods mismatch: {set(sota['clean_macro'].keys())}")

    # Check ARV-SR validity across 50-trial clean & shift suites
    for tag in ("clean_macro", "shift_macro"):
        for mname in ("ARV_SR_Anytime", "ARV_SR_Exact"):
            mbr = sota[tag][mname]["mean_breach"]
            if mbr > 0.052:
                issues.append(f"G4 {tag} {mname} mean_breach={mbr:.4f} > 0.052")

    # Check ARV_SR_Exact dominates all distribution-free finite-batch comparators under shift
    df_comps = ["Uniform_PPR", "SpertusStark_GlobalSM", "V21_StaticRanked"]
    arv_sh = sota["shift_macro"]["ARV_SR_Exact"]["mean_saved_pct"]
    best_df_sh = max(sota["shift_macro"][c]["mean_saved_pct"] for c in df_comps)
    if arv_sh <= best_df_sh:
        issues.append(f"G4 shift ARV_SR_Exact ({arv_sh}%) did not beat best distribution-free comparator ({best_df_sh}%)")

    # Check ARV_SR_Anytime beats Spertus-Stark Global SM on BOTH clean and shift regimes
    for tag in ("clean_macro", "shift_macro"):
        an_sav = sota[tag]["ARV_SR_Anytime"]["mean_saved_pct"]
        ss_sav = sota[tag]["SpertusStark_GlobalSM"]["mean_saved_pct"]
        if an_sav <= ss_sav:
            issues.append(f"G4 {tag} ARV_SR_Anytime ({an_sav}%) did not beat SpertusStark ({ss_sav}%)")

    if "exp4d_budget_sensitivity" not in abl:
        issues.append("Exp 4D budget sensitivity ablation missing from results_g4_excess_and_ablation.json")

    # Check Exp 4A Expected Excess macro <= 0.05
    exc_rows = abl["exp4a_expected_excess"]
    macro_exc = float(np.mean([r["mean_excess"] for r in exc_rows]))
    if macro_exc > 0.05:
        issues.append(f"Exp 4A macro mean_excess={macro_exc:.4f} > beta=0.05")

    # Check Exp 4B Cost-Aware gain > 0 on macro average
    cost_rows = abl["exp4b_heterogeneous_cost"]
    mean_cost_gain = float(np.mean([r["gain_cost_aware_pp"] for r in cost_rows]))
    if mean_cost_gain <= 0.0:
        issues.append(f"Exp 4B cost-aware mean gain={mean_cost_gain:.2f} pp <= 0")

    return {
        "pass": len(issues) == 0,
        "issues": issues,
        "clean_arv_exact_pct": sota["clean_macro"]["ARV_SR_Exact"]["mean_saved_pct"],
        "shift_arv_exact_pct": arv_sh,
        "shift_best_df_comp_pct": best_df_sh,
        "exp4a_macro_excess": round(macro_exc, 4),
        "exp4b_mean_cost_gain_pp": round(mean_cost_gain, 2),
    }


def check_deterministic_replay() -> dict:
    rng_data = np.random.default_rng(12345)
    N = 400
    p_scores = rng_data.uniform(0.5, 1.0, 200)
    p_diffs = (rng_data.random(200) < (1.0 - p_scores) * 0.2).astype(np.int8)
    t_scores = rng_data.uniform(0.5, 1.0, N)
    t_diffs = (rng_data.random(N) < (1.0 - t_scores) * 0.25).astype(np.int8)

    r1 = arv_sr.run_arv_sr_exact(t_scores, t_diffs, p_scores, p_diffs, m=8, alpha=0.05, rng=np.random.default_rng(999))
    r2 = arv_sr.run_arv_sr_exact(t_scores, t_diffs, p_scores, p_diffs, m=8, alpha=0.05, rng=np.random.default_rng(999))
    exact_match = (
        r1.saved_calls == r2.saved_calls
        and r1.audit_calls == r2.audit_calls
        and r1.residual_errors == r2.residual_errors
        and r1.audit_calls + r1.escalated_calls + r1.saved_calls == N
    )
    return {"pass": exact_match, "saved_calls": r1.saved_calls, "audit_calls": r1.audit_calls, "residual_errors": r1.residual_errors}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true", help="Fail with exit code 1 if any gate fails")
    args = parser.parse_args()

    report = {
        "G0_protocol_lock": check_g0_protocol_lock(),
        "G1_exact_math": check_g1_exact_math(),
        "zero_leakage_and_git_boundary": check_zero_leakage_and_git_boundary(),
        "G2_algorithm_strength": check_g2_results(),
        "G3_gpu_transformer": check_g3_results(),
        "G3b_vlm_multimodal": check_g3b_vlm_results(),
        "G3c_generative_llm_continuous": check_g3c_generative_llm_results(),
        "G4_sota_showdown": check_g4_results(),
        "deterministic_replay": check_deterministic_replay(),
    }
    all_pass = all(v["pass"] for v in report.values())
    out = {"status": "PASS" if all_pass else "FAIL", "checks": report}

    out_p = HERE / "v24_verification_report.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"=== V24 STRICT VERIFICATION REPORT: {out['status']} ===")
    for k, v in report.items():
        print(f"  [{'PASS' if v['pass'] else 'FAIL'}] {k}")
        if not v["pass"]:
            print(f"       details: {v}")
    print(f"Saved {out_p}")

    if args.strict and not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
