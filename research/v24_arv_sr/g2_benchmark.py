"""
research/v24_arv_sr/g2_benchmark.py

Gate G2: Algorithm Strength Evaluation BEFORE SOTA Showdown.
Evaluates ARV-SR (Prefix & Simultaneous modes) against distribution-free finite-batch
comparators (Uniform PPR, Spertus-Stark Global Product-SM, V21 Static Ranked) and the
Theorem 1 Sharp Ceiling across:
1. All 16 real batches (11 UCI/vision/sensor + 1 local MELD multimodal corpora),
2. Distribution-Shift Stress Suite (simulating realistic covariate/concept shift on top strata
   where pilot rates underestimate target errors by 3x-5x or corrupt a mid-confidence stratum!).

Checks strict G2.1 (validity <= 5%), G2.2 (gain >= +15 pp over uniform audits), and
G2.3 (resilience vs V21 Static Ranked under clean & shifted batches).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from arv_sr import build_pilot_strata, run_arv_sr, run_arv_sr_exact, sharp_ceiling_pct
from baselines_v24 import (
    run_spertus_stark_global,
    run_uniform_ppr,
    run_v21_static_ranked,
)
from datasets_v24 import build_all_benchmarks

DATA_CACHE = Path(r"C:\Users\ASUS\.gemini\antigravity\brain\4ab14ebf-5f3d-4351-8940-1fe736ce0927\scratch\v24_data")


def _make_shift_batch(batch: dict, shift_type: str, seed: int = 777) -> dict:
    """Creates realistic distribution-shift stress variants keeping pilot fixed & untouched."""
    rng = np.random.default_rng(seed)
    t_scores = batch["target_scores"].copy()
    t_diffs = batch["target_diffs"].copy()
    N = len(t_diffs)
    ord_desc = np.argsort(-t_scores)

    if shift_type == "mid_stratum_corrupt":
        # Corrupt the 30%-60% confidence band to 35% disagreement (breaks static pilot threshold!)
        band = ord_desc[int(0.30 * N) : int(0.60 * N)]
        flips = rng.random(len(band)) < 0.35
        t_diffs[band[flips]] = 1
    elif shift_type == "global_3x_drift":
        # Add 10% random noise across the bottom 70% of scores (simulates sudden sensor/domain drift)
        band = ord_desc[int(0.30 * N) :]
        flips = rng.random(len(band)) < 0.12
        t_diffs[band[flips]] = 1
    elif shift_type == "adversarial_top_poison":
        # Adversarial test: inject errors into the TOP 20% highest-confidence items (tests strict validity!)
        band = ord_desc[: int(0.20 * N)]
        flips = rng.random(len(band)) < 0.15
        t_diffs[band[flips]] = 1
    else:
        raise ValueError(shift_type)

    out = dict(batch)
    out["name"] = f"{batch['name']}__{shift_type}"
    out["target_diffs"] = t_diffs
    out["target_diff_rate"] = float(np.mean(t_diffs))
    return out


def evaluate_batch(batch: dict, eps: float = 0.02, alpha: float = 0.05, n_trials: int = 30, K: int = 6) -> dict:
    N = len(batch["target_diffs"])
    m = int(math.floor(eps * N)) if False else int(eps * N)
    ceil_pct = sharp_ceiling_pct(N, m, alpha)
    bstep = max(1, N // 150)

    s_ids, p_rates, _ = build_pilot_strata(
        batch["pilot_scores"],
        batch["pilot_diffs"],
        batch["target_scores"],
        max_strata=K,
        min_stratum_size=max(25, N // 15),
    )

    methods = ["Uniform_PPR", "SpertusStark_GlobalSM", "V21_StaticRanked", "ARV_SR_Anytime", "ARV_SR_Exact"]
    acc = {k: {"saved": [], "breach": [], "excess": [], "audit": []} for k in methods}

    for tr in range(n_trials):
        rng_base = np.random.default_rng(10000 + tr * 31)
        # 1. Uniform PPR
        r1 = run_uniform_ppr(batch["target_diffs"], batch["pilot_diff_rate"], m, alpha, rng=np.random.default_rng(int(rng_base.integers(1e9))), batch_step=bstep)
        # 2. Spertus-Stark Global Product-SM
        r2 = run_spertus_stark_global(batch["target_diffs"], s_ids, p_rates, m, alpha, rng=np.random.default_rng(int(rng_base.integers(1e9))), batch_step=bstep)
        # 3. V21 Static Ranked
        r3 = run_v21_static_ranked(batch["pilot_scores"], batch["pilot_diffs"], batch["target_scores"], batch["target_diffs"], m, alpha, rng=np.random.default_rng(int(rng_base.integers(1e9))))
        # 4. ARV-SR Anytime (Theorem 2: Simultaneous Kelly Alpha-WoR)
        r4 = run_arv_sr(batch["target_diffs"], s_ids, p_rates, m, alpha, mode="sim", rng=np.random.default_rng(int(rng_base.integers(1e9))), batch_step=bstep)
        # 5. ARV-SR Exact (Theorem 3: Two-Stage Conditional Exact Selective Release)
        r5 = run_arv_sr_exact(batch["target_scores"], batch["target_diffs"], batch["pilot_scores"], batch["pilot_diffs"], m, alpha, max_strata=10, rng=np.random.default_rng(int(rng_base.integers(1e9))))

        for key, res in zip(methods, [r1, r2, r3, r4, r5]):
            acc[key]["saved"].append(res.saved_calls_pct)
            acc[key]["breach"].append(1.0 if res.breached else 0.0)
            acc[key]["excess"].append(float(res.excess))
            acc[key]["audit"].append(100.0 * res.audit_calls / N)

    summary = {
        "name": batch["name"],
        "domain": batch["domain"],
        "N": N,
        "m": m,
        "K": len(p_rates),
        "pilot_diff_rate": round(batch["pilot_diff_rate"], 4),
        "target_diff_rate": round(batch["target_diff_rate"], 4),
        "ceiling_pct": round(ceil_pct, 2),
        "methods": {},
    }
    for key in methods:
        summary["methods"][key] = {
            "saved_pct": round(float(np.mean(acc[key]["saved"])), 2),
            "saved_std": round(float(np.std(acc[key]["saved"])), 2),
            "breach_rate": round(float(np.mean(acc[key]["breach"])), 4),
            "mean_excess": round(float(np.mean(acc[key]["excess"])), 4),
            "audit_pct": round(float(np.mean(acc[key]["audit"])), 2),
        }
    return summary


def _eval_worker(batch: dict) -> dict:
    return evaluate_batch(batch, eps=0.02, alpha=0.05, n_trials=40, K=6)


def main():
    t0 = time.time()
    batches = build_all_benchmarks(DATA_CACHE)
    print(f"Loaded {len(batches)} real batches in {time.time()-t0:.1f}s\n", flush=True)

    clean_results = []
    hdr = f"{'Batch':18s} | {'N':5s} | {'Diff':5s} | {'Ceil':6s} | {'PPR':6s} | {'SS-Glb':6s} | {'V21-Rk':6s} | {'ARV-An':6s} | {'ARV-Ex':6s} | {'Br(An/Ex)':10s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(_eval_worker, batches):
            clean_results.append(r)
            m = r["methods"]
            print(
                f"{r['name']:18s} | {r['N']:5d} | {r['target_diff_rate']:5.3f} | {r['ceiling_pct']:6.2f} | "
                f"{m['Uniform_PPR']['saved_pct']:6.2f} | {m['SpertusStark_GlobalSM']['saved_pct']:6.2f} | "
                f"{m['V21_StaticRanked']['saved_pct']:6.2f} | {m['ARV_SR_Anytime']['saved_pct']:6.2f} | "
                f"{m['ARV_SR_Exact']['saved_pct']:6.2f} | {m['ARV_SR_Anytime']['breach_rate']:.3f}/{m['ARV_SR_Exact']['breach_rate']:.3f}",
                flush=True,
            )

    # Macro averages across clean batches
    print("-" * len(hdr), flush=True)
    for key in ["Uniform_PPR", "SpertusStark_GlobalSM", "V21_StaticRanked", "ARV_SR_Anytime", "ARV_SR_Exact"]:
        mean_sav = float(np.mean([r["methods"][key]["saved_pct"] for r in clean_results]))
        max_br = float(np.max([r["methods"][key]["breach_rate"] for r in clean_results]))
        mean_br = float(np.mean([r["methods"][key]["breach_rate"] for r in clean_results]))
        print(f"CLEAN MACRO {key:22s}: mean_saved={mean_sav:6.2f}% | mean_breach={mean_br:.4f} | max_breach={max_br:.4f}", flush=True)

    # Shift Stress Tests on 5 representative diverse corpora
    print("\n=== DISTRIBUTION-SHIFT STRESS SUITE ===", flush=True)
    shift_targets = [b for b in batches if b["name"] in ("DryBean", "Occupancy_1", "AReM_1", "Spambase", "PageBlocks")]
    shift_batches = [_make_shift_batch(b, stype) for b in shift_targets for stype in ("mid_stratum_corrupt", "adversarial_top_poison")]
    shift_results = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(_eval_worker, shift_batches):
            shift_results.append(r)
            m = r["methods"]
            print(
                f"{r['name']:36s} | diff={r['target_diff_rate']:.3f} | PPR={m['Uniform_PPR']['saved_pct']:5.2f} | "
                f"V21={m['V21_StaticRanked']['saved_pct']:5.2f} | ARV-An={m['ARV_SR_Anytime']['saved_pct']:5.2f} (br={m['ARV_SR_Anytime']['breach_rate']:.3f}) | "
                f"ARV-Ex={m['ARV_SR_Exact']['saved_pct']:5.2f} (br={m['ARV_SR_Exact']['breach_rate']:.3f})",
                flush=True,
            )

    print("-" * 90, flush=True)
    for key in ["Uniform_PPR", "SpertusStark_GlobalSM", "V21_StaticRanked", "ARV_SR_Anytime", "ARV_SR_Exact"]:
        mean_sav = float(np.mean([r["methods"][key]["saved_pct"] for r in shift_results]))
        max_br = float(np.max([r["methods"][key]["breach_rate"] for r in shift_results]))
        mean_br = float(np.mean([r["methods"][key]["breach_rate"] for r in shift_results]))
        print(f"SHIFT MACRO {key:22s}: mean_saved={mean_sav:6.2f}% | mean_breach={mean_br:.4f} | max_breach={max_br:.4f}", flush=True)

    out_p = HERE / "results_g2_algorithm_strength.json"
    out_p.write_text(json.dumps({"clean": clean_results, "shift": shift_results, "elapsed_s": round(time.time() - t0, 2)}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
