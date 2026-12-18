"""
research/v24_arv_sr/g4_sota_showdown.py

Gate G4: Full SOTA Baseline Showdown + Theorem 2 Expected-Excess & Ablation Suite.
Unlocked ONLY after Gate G2 (Algorithm Strength) and Gate G3 (Real GPU Transformer Cascade) PASS.

Evaluates ALL 8 methods on identical splits, identical oracle costs, and both clean & shifted regimes:
  1. Uniform_PPR            (Waudby-Smith & Ramdas, WoR PPR)
  2. SpertusStark_GlobalSM  (Spertus & Stark 2022/2024, stratified product supermartingale, global release)
  3. V21_StaticRanked       (Static pilot-planned prefix & hypergeometric quota)
  4. LTT_Calibration        (Angelopoulos et al. 2025, calibration-split fixed-sequence thresholding)
  5. SUPG_IS                (Kang et al. 2020, importance-sampled threshold estimation)
  6. BARGAIN_Search         (Rectifying collection-wide threshold search)
  7. ARV_SR_Anytime         (Ours — Theorem 2: Simultaneous Kelly ALPHA-WoR + O(K*m) DP Certifier)
  8. ARV_SR_Exact           (Ours — Theorem 3: Two-Stage Conditional Exact Selective Release)

Also runs:
  - Exp 4A: Theorem 2 Generalized Penalty Integration (Expected Excess E[(R-m)_+] <= beta=0.05) scaling N=50..2000
  - Exp 4B: Heterogeneous Cost-Weighted Ordering Ablation (cost-aware vs cost-blind ARV-SR-Exact)
  - Exp 4C: Sensitivity Sweep across eps in {0.01, 0.02, 0.05} and alpha in {0.01, 0.05, 0.10}
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

N_WORKERS = min(8, os.cpu_count() or 8)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from arv_sr import build_pilot_strata, run_arv_sr, run_arv_sr_exact, sharp_ceiling_pct
from baselines_v24 import (
    run_bargain_cascade,
    run_ltt_calibration,
    run_spertus_stark_global,
    run_supg_cascade,
    run_uniform_ppr,
    run_v21_static_ranked,
)
from datasets_v24 import build_all_benchmarks
from g2_benchmark import _make_shift_batch

DATA_CACHE = Path(r"C:\Users\ASUS\.gemini\antigravity\brain\4ab14ebf-5f3d-4351-8940-1fe736ce0927\scratch\v24_data")

ALL_METHODS = [
    "Uniform_PPR",
    "SpertusStark_GlobalSM",
    "V21_StaticRanked",
    "LTT_Calibration",
    "SUPG_IS",
    "BARGAIN_Search",
    "ARV_SR_Anytime",
    "ARV_SR_Exact",
]


def _eval_full_sota_batch(args: tuple[dict, float, float, int, int]) -> dict:
    batch, eps, alpha, n_trials, K = args
    N = len(batch["target_diffs"])
    m = int(math.floor(eps * N))
    ceil_pct = sharp_ceiling_pct(N, m, alpha)
    bstep = max(1, N // 150)

    s_ids, p_rates, _ = build_pilot_strata(
        batch["pilot_scores"],
        batch["pilot_diffs"],
        batch["target_scores"],
        max_strata=K,
        min_stratum_size=max(25, N // 15),
    )

    acc = {k: {"saved": [], "breach": [], "excess": [], "audit": [], "ms": []} for k in ALL_METHODS}

    for tr in range(n_trials):
        rng_b = np.random.default_rng(40000 + tr * 43)
        runners = [
            ("Uniform_PPR", lambda r: run_uniform_ppr(batch["target_diffs"], batch["pilot_diff_rate"], m, alpha, rng=r, batch_step=bstep)),
            ("SpertusStark_GlobalSM", lambda r: run_spertus_stark_global(batch["target_diffs"], s_ids, p_rates, m, alpha, rng=r, batch_step=bstep)),
            ("V21_StaticRanked", lambda r: run_v21_static_ranked(batch["pilot_scores"], batch["pilot_diffs"], batch["target_scores"], batch["target_diffs"], m, alpha, rng=r)),
            ("LTT_Calibration", lambda r: run_ltt_calibration(batch["pilot_scores"], batch["pilot_diffs"], batch["target_scores"], batch["target_diffs"], m, alpha)),
            ("SUPG_IS", lambda r: run_supg_cascade(batch["target_scores"], batch["target_diffs"], m, alpha, rng=r)),
            ("BARGAIN_Search", lambda r: run_bargain_cascade(batch["target_scores"], batch["target_diffs"], m, alpha, rng=r)),
            ("ARV_SR_Anytime", lambda r: run_arv_sr(batch["target_diffs"], s_ids, p_rates, m, alpha, mode="sim", rng=r, batch_step=bstep)),
            ("ARV_SR_Exact", lambda r: run_arv_sr_exact(batch["target_scores"], batch["target_diffs"], batch["pilot_scores"], batch["pilot_diffs"], m, alpha, max_strata=10, rng=r)),
        ]
        for key, fn in runners:
            sub_r = np.random.default_rng(int(rng_b.integers(1e9)))
            t0 = time.perf_counter()
            res = fn(sub_r)
            ms = (time.perf_counter() - t0) * 1000.0
            acc[key]["saved"].append(res.saved_calls_pct)
            acc[key]["breach"].append(1.0 if res.breached else 0.0)
            acc[key]["excess"].append(float(res.excess))
            acc[key]["audit"].append(100.0 * res.audit_calls / N)
            acc[key]["ms"].append(ms)

    summary = {
        "name": batch["name"],
        "domain": batch["domain"],
        "N": N,
        "m": m,
        "eps": eps,
        "alpha": alpha,
        "pilot_diff_rate": round(batch["pilot_diff_rate"], 4),
        "target_diff_rate": round(batch["target_diff_rate"], 4),
        "ceiling_pct": round(ceil_pct, 2),
        "methods": {},
    }
    for key in ALL_METHODS:
        summary["methods"][key] = {
            "saved_pct": round(float(np.mean(acc[key]["saved"])), 2),
            "saved_std": round(float(np.std(acc[key]["saved"])), 2),
            "breach_rate": round(float(np.mean(acc[key]["breach"])), 4),
            "mean_excess": round(float(np.mean(acc[key]["excess"])), 4),
            "audit_pct": round(float(np.mean(acc[key]["audit"])), 2),
            "runtime_ms": round(float(np.mean(acc[key]["ms"])), 2),
        }
    return summary


def _exp4a_worker(args: tuple[dict, int, float, int]) -> dict:
    b, N_sub, beta, n_trials = args
    t_sc = b["target_scores"][:N_sub]
    t_df = b["target_diffs"][:N_sub]
    m = max(1, int(math.floor(0.02 * N_sub)))
    K = min(6, max(2, N_sub // 50))
    bstep = max(1, N_sub // 120)
    s_ids, p_rates, _ = build_pilot_strata(b["pilot_scores"], b["pilot_diffs"], t_sc, max_strata=K, min_stratum_size=max(10, N_sub // 12))

    savs, excs, brs, mss = [], [], [], []
    for tr in range(n_trials):
        rng = np.random.default_rng(70000 + tr * 19 + N_sub)
        t0 = time.perf_counter()
        res = run_arv_sr(
            t_df, s_ids, p_rates, m, alpha=0.05, mode="sim",
            risk_type="excess", beta=beta, rng=rng, batch_step=bstep,
        )
        mss.append((time.perf_counter() - t0) * 1000.0)
        savs.append(res.saved_calls_pct)
        excs.append(float(res.excess))
        brs.append(1.0 if res.breached else 0.0)

    return {
        "dataset": b["name"],
        "N": N_sub,
        "m": m,
        "K": len(p_rates),
        "beta": beta,
        "saved_pct": round(float(np.mean(savs)), 2),
        "mean_excess": round(float(np.mean(excs)), 4),
        "max_excess": int(np.max(excs)),
        "breach_rate": round(float(np.mean(brs)), 4),
        "runtime_ms": round(float(np.mean(mss)), 2),
    }


def run_exp4a_expected_excess(batches: list[dict], beta: float = 0.05, n_trials: int = 40) -> list[dict]:
    """
    Exp 4A: Theorem 2 Generalized Penalty Integration — Expected Excess E[(R_tau - m)_+] <= beta.
    Parallelized across all 8 workers.
    """
    target_names = ["DryBean", "Occupancy_1", "Covertype"]
    by_name = {b["name"]: b for b in batches}
    tasks = [
        (by_name[bname], N_sub, beta, n_trials)
        for bname in target_names
        for N_sub in [50, 200, 500, 1000, 2000]
        if N_sub <= len(by_name[bname]["target_diffs"])
    ]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        return list(ex.map(_exp4a_worker, tasks))


def _exp4b_worker(args: tuple[dict, float, float, int]) -> dict:
    b, eps, alpha, n_trials = args
    N = len(b["target_diffs"])
    m = int(math.floor(eps * N))
    rng_w = np.random.default_rng(88800 + N)
    w_true = np.clip(rng_w.lognormal(mean=0.0, sigma=0.75, size=N), 0.3, 12.0)
    w_ones = np.ones(N, dtype=np.float64)

    acc = {k: {"cost_sav": [], "call_sav": [], "breach": []} for k in ["ARV_CostAware", "ARV_CostBlind", "V21_Static", "Uniform_PPR"]}
    for tr in range(n_trials):
        r_seed = 90000 + tr * 29
        r_aw = run_arv_sr_exact(b["target_scores"], b["target_diffs"], b["pilot_scores"], b["pilot_diffs"], m, alpha, weights=w_true, eval_weights=w_true, rng=np.random.default_rng(r_seed))
        r_bl = run_arv_sr_exact(b["target_scores"], b["target_diffs"], b["pilot_scores"], b["pilot_diffs"], m, alpha, weights=w_ones, eval_weights=w_true, rng=np.random.default_rng(r_seed))
        r_v21 = run_v21_static_ranked(b["pilot_scores"], b["pilot_diffs"], b["target_scores"], b["target_diffs"], m, alpha, weights=w_true, rng=np.random.default_rng(r_seed))
        r_ppr = run_uniform_ppr(b["target_diffs"], b["pilot_diff_rate"], m, alpha, weights=w_true, rng=np.random.default_rng(r_seed), batch_step=max(1, N // 150))
        for k, res in [("ARV_CostAware", r_aw), ("ARV_CostBlind", r_bl), ("V21_Static", r_v21), ("Uniform_PPR", r_ppr)]:
            acc[k]["cost_sav"].append(res.saved_cost_pct)
            acc[k]["call_sav"].append(res.saved_calls_pct)
            acc[k]["breach"].append(1.0 if res.breached else 0.0)

    return {
        "dataset": b["name"],
        "N": N,
        "m": m,
        "cost_cv": round(float(np.std(w_true) / np.mean(w_true)), 2),
        "ARV_CostAware_cost_pct": round(float(np.mean(acc["ARV_CostAware"]["cost_sav"])), 2),
        "ARV_CostBlind_cost_pct": round(float(np.mean(acc["ARV_CostBlind"]["cost_sav"])), 2),
        "gain_cost_aware_pp": round(float(np.mean(acc["ARV_CostAware"]["cost_sav"]) - np.mean(acc["ARV_CostBlind"]["cost_sav"])), 2),
        "ARV_CostAware_calls_pct": round(float(np.mean(acc["ARV_CostAware"]["call_sav"])), 2),
        "ARV_CostAware_breach": round(float(np.mean(acc["ARV_CostAware"]["breach"])), 4),
        "V21_cost_pct": round(float(np.mean(acc["V21_Static"]["cost_sav"])), 2),
        "PPR_cost_pct": round(float(np.mean(acc["Uniform_PPR"]["cost_sav"])), 2),
    }


def run_exp4b_heterogeneous_cost_ablation(batches: list[dict], eps: float = 0.02, alpha: float = 0.05, n_trials: int = 50) -> list[dict]:
    chosen = [b for b in batches if b["name"] in ("DryBean", "Occupancy_1", "AReM_1", "Spambase", "PageBlocks", "Covertype")]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        return list(ex.map(_exp4b_worker, [(b, eps, alpha, n_trials) for b in chosen]))


def run_exp4c_sensitivity_sweep(batches: list[dict], n_trials: int = 30) -> list[dict]:
    """Exp 4C: Sensitivity sweep over eps in {0.01, 0.02, 0.05} and alpha in {0.01, 0.05, 0.10}."""
    chosen = [b for b in batches if b["name"] in ("DryBean", "Occupancy_1", "AReM_1", "Covertype")]
    configs = [
        (0.01, 0.05),
        (0.02, 0.01),
        (0.02, 0.05),
        (0.02, 0.10),
        (0.05, 0.05),
    ]
    tasks = [(b, eps, alpha, n_trials, 6) for (eps, alpha) in configs for b in chosen]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        results = list(ex.map(_eval_full_sota_batch, tasks))
    return results


def main():
    t0 = time.time()
    batches = build_all_benchmarks(DATA_CACHE)
    out_sota = HERE / "results_g4_sota_showdown.json"
    if "--ablations-only" in sys.argv and out_sota.exists():
        print(f"Skipping main SOTA showdown (using existing {out_sota.name}); running ablations on {N_WORKERS} workers...", flush=True)
    else:
        print(f"=== G4: FULL 8-METHOD SOTA SHOWDOWN ({len(batches)} clean + 10 shift batches, 50 trials, {N_WORKERS} workers) ===", flush=True)
        clean_tasks = [(b, 0.02, 0.05, 50, 6) for b in batches]
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            clean_res = list(ex.map(_eval_full_sota_batch, clean_tasks))

        shift_targets = [b for b in batches if b["name"] in ("DryBean", "Occupancy_1", "AReM_1", "Spambase", "PageBlocks")]
        shift_batches = [_make_shift_batch(b, stype) for b in shift_targets for stype in ("mid_stratum_corrupt", "adversarial_top_poison")]
        shift_tasks = [(b, 0.02, 0.05, 50, 6) for b in shift_batches]
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            shift_res = list(ex.map(_eval_full_sota_batch, shift_tasks))

        print("\n--- CLEAN MACRO SUMMARY (16 real corpora, 800 trials/method) ---", flush=True)
        clean_macro = {}
        for k in ALL_METHODS:
            msav = float(np.mean([r["methods"][k]["saved_pct"] for r in clean_res]))
            mbr = float(np.mean([r["methods"][k]["breach_rate"] for r in clean_res]))
            mxbr = float(np.max([r["methods"][k]["breach_rate"] for r in clean_res]))
            mexc = float(np.mean([r["methods"][k]["mean_excess"] for r in clean_res]))
            clean_macro[k] = {"mean_saved_pct": round(msav, 2), "mean_breach": round(mbr, 4), "max_breach": round(mxbr, 4), "mean_excess": round(mexc, 4)}
            print(f"  {k:22s} | saved={msav:6.2f}% | mean_br={mbr:.4f} | max_br={mxbr:.4f} | mean_exc={mexc:.4f}", flush=True)

        print("\n--- SHIFT STRESS MACRO SUMMARY (10 shifted batches, 500 trials/method) ---", flush=True)
        shift_macro = {}
        for k in ALL_METHODS:
            msav = float(np.mean([r["methods"][k]["saved_pct"] for r in shift_res]))
            mbr = float(np.mean([r["methods"][k]["breach_rate"] for r in shift_res]))
            mxbr = float(np.max([r["methods"][k]["breach_rate"] for r in shift_res]))
            mexc = float(np.mean([r["methods"][k]["mean_excess"] for r in shift_res]))
            shift_macro[k] = {"mean_saved_pct": round(msav, 2), "mean_breach": round(mbr, 4), "max_breach": round(mxbr, 4), "mean_excess": round(mexc, 4)}
            print(f"  {k:22s} | saved={msav:6.2f}% | mean_br={mbr:.4f} | max_br={mxbr:.4f} | mean_exc={mexc:.4f}", flush=True)

        out_sota.write_text(
            json.dumps({
                "clean": clean_res,
                "shift": shift_res,
                "clean_macro": clean_macro,
                "shift_macro": shift_macro,
                "n_trials": 50,
                "elapsed_s": round(time.time() - t0, 2),
            }, indent=2),
            encoding="utf-8",
        )
        print(f"\nSaved {out_sota} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Exp 4A (Expected Excess), 4B (Heterogeneous Cost), 4C (Sensitivity Sweep)
    t1 = time.time()
    print("\n=== EXP 4A: EXPECTED EXCESS (E[(R-m)_+] <= 0.05) SCALING ===", flush=True)
    exp4a = run_exp4a_expected_excess(batches, beta=0.05, n_trials=40)
    for row in exp4a:
        print(f"  {row['dataset']:12s} N={row['N']:4d} m={row['m']:2d} | saved={row['saved_pct']:5.2f}% | mean_exc={row['mean_excess']:.4f} (<=0.05) | br={row['breach_rate']:.3f} | {row['runtime_ms']:.1f}ms", flush=True)

    print("\n=== EXP 4B: HETEROGENEOUS ORACLE COST ABLATION ===", flush=True)
    exp4b = run_exp4b_heterogeneous_cost_ablation(batches, eps=0.02, alpha=0.05, n_trials=50)
    for row in exp4b:
        print(f"  {row['dataset']:12s} | CostAware={row['ARV_CostAware_cost_pct']:5.2f}% vs CostBlind={row['ARV_CostBlind_cost_pct']:5.2f}% (gain={row['gain_cost_aware_pp']:+5.2f} pp) | V21={row['V21_cost_pct']:5.2f}% | PPR={row['PPR_cost_pct']:5.2f}% | br={row['ARV_CostAware_breach']:.3f}", flush=True)

    print("\n=== EXP 4C: SENSITIVITY SWEEP (eps x alpha) ===", flush=True)
    exp4c = run_exp4c_sensitivity_sweep(batches, n_trials=30)
    for cfg in [(0.01, 0.05), (0.02, 0.01), (0.02, 0.05), (0.02, 0.10), (0.05, 0.05)]:
        sub = [r for r in exp4c if (r["eps"], r["alpha"]) == cfg]
        s_ex = float(np.mean([r["methods"]["ARV_SR_Exact"]["saved_pct"] for r in sub]))
        b_ex = float(np.mean([r["methods"]["ARV_SR_Exact"]["breach_rate"] for r in sub]))
        s_an = float(np.mean([r["methods"]["ARV_SR_Anytime"]["saved_pct"] for r in sub]))
        s_ppr = float(np.mean([r["methods"]["Uniform_PPR"]["saved_pct"] for r in sub]))
        s_v21 = float(np.mean([r["methods"]["V21_StaticRanked"]["saved_pct"] for r in sub]))
        s_ltt = float(np.mean([r["methods"]["LTT_Calibration"]["saved_pct"] for r in sub]))
        b_ltt = float(np.mean([r["methods"]["LTT_Calibration"]["breach_rate"] for r in sub]))
        print(f"  eps={cfg[0]:.2f} alpha={cfg[1]:.2f} | ARV-Ex={s_ex:5.2f}% (br={b_ex:.3f}) | ARV-An={s_an:5.2f}% | V21={s_v21:5.2f}% | PPR={s_ppr:5.2f}% | LTT={s_ltt:5.2f}% (br={b_ltt:.3f})", flush=True)

    out_abl = HERE / "results_g4_excess_and_ablation.json"
    out_abl.write_text(
        json.dumps({
            "exp4a_expected_excess": exp4a,
            "exp4b_heterogeneous_cost": exp4b,
            "exp4c_sensitivity": exp4c,
            "elapsed_s": round(time.time() - t1, 2),
        }, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved {out_abl} in {time.time()-t1:.1f}s (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
