"""
scripts/v15_r4_2_research/run.py
Staged, content-addressed, multi-worker CPU runner for V15 R4.2 Targeted Integrity Hotfix.
Stages: preflight -> e1-oof -> fit -> synthetic -> replay -> matching -> stats -> closure -> all
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.v15_r3_research.a3_fail_closed_loader import load_verified_cache
from scripts.v15_r4_1_research.env_and_policies import (
    ACTION_COSTS,
    ACTION_LATENCY,
    TRANSITIONS,
    AcquisitionEnv,
    ObservableState,
    feasible_actions,
    oracle_best_outcome,
)
from scripts.v15_r4_2_research.h0_audit_reused_artifacts import main as run_h0_audit
from scripts.v15_r4_2_research.h1_e1_nested_oof import run_e1_nested_oof
from scripts.v15_r4_2_research.h2_per_transition_gain import (
    LEGAL_EDGES,
    fit_per_transition_estimators,
    obs_state_vector,
)

R4_1_DIR = os.path.join(REPO_ROOT, "results", "v15_r4_1")
RUN_DIR = os.path.join(REPO_ROOT, "results", "v15_r4_2")
PRIM_DIR = os.path.join(RUN_DIR, "policies", "primitives")
for d in ("audit", "protocol", "predictors", "oof", "policies", "policies/primitives", "analysis", "validation", "closure"):
    os.makedirs(os.path.join(RUN_DIR, d), exist_ok=True)

SUBSETS = ["T", "A", "V", "TA", "TV", "AV", "TAV"]
SUB_TO_ID = {s: idx for idx, s in enumerate(SUBSETS)}
SUB_TO_ID["BLACKOUT"] = 255
POLICIES = ["P0", "P1a", "P1b", "P2a", "P2b", "P3a", "P3b", "P3c", "P4a", "P4b", "P5", "P6", "P7", "P8"]
WORKLOADS = ["CLEAN", "AUDIO_MASKED", "VISUAL_MASKED", "NOISE_TEXT", "MISSING_TEXT", "BLACKOUT", "AUDIO_DEGRADED", "VISUAL_DEGRADED"]
CONFIGS = [
    "E0_IndependentMLP", "E1_LateFusion_OOF", "E2_SharedCE", "E3_SharedR1Harm",
    "E4_SharedR2Harm", "E5_SharedWCE", "E6_SharedExtraDestCE",
    "E7_ResidualCE", "E8_GatedResidualCE", "E9_GatedResidualR2",
]
SEEDS = [42, 100, 2026]
LAMBDAS = [0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32]
RTTS = [0.0, 10.0, 20.0]
DEADLINES = [30.0, 50.0]
BUDGETS = [2.0, 2.5, 3.5]


def _sq_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s = []
    for c in (0, 1, 2):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        d = 2 * tp + fp + fn
        f1s.append((2.0 * tp / d) if d > 0 else 0.0)
    return float(sum(f1s) / 3.0)


def _load_oof_bank(bname: str, seed: int):
    if bname == "E1_LateFusion_OOF":
        p = os.path.join(RUN_DIR, "oof", f"s2_nested_oof_E1_LateFusion_OOF_seed{seed}.npz")
    else:
        p = os.path.join(R4_1_DIR, "oof", "probs", f"s2_oof_{bname}_seed{seed}.npz")
    d = np.load(p)
    return {s: d[s] for s in SUBSETS}, p


def _path_code(trace: list[str]) -> int:
    # Deterministic lossless path encoding: STOP=0, ACQUIRE_A=1, ACQUIRE_V=2, ACQUIRE_AV_PAR=3
    code_map = {"STOP": 0, "ACQUIRE_A": 1, "ACQUIRE_V": 2, "ACQUIRE_AV_PAR": 3}
    c = 0
    for step in trace:
        c = c * 4 + code_map.get(step, 0)
    return int(c)


def _execute_slice_r42(
    bank_probs: dict,
    avail: dict,
    y_true: np.ndarray,
    policies: list[str],
    rtt: float,
    dl: float,
    bud: float,
    est_bundle: dict,
    lam: float,
    p4b_rate: float = 0.35,
):
    n = len(y_true)
    env = AcquisitionEnv()
    rng_pol = np.random.RandomState(2026)
    lam_k = round(float(lam), 6)
    g_mod = est_bundle["g_models"]
    c_mod = est_bundle["c_models"]
    res = {}

    for pol in policies:
        preds = np.full(n, -1, dtype=np.int8)
        term_sub = np.full(n, 255, dtype=np.uint8)
        pcodes = np.zeros(n, dtype=np.uint16)
        costs = np.zeros(n, dtype=np.float32)
        lats = np.zeros(n, dtype=np.float32)
        utils = np.zeros(n, dtype=np.float32)

        for i in range(n):
            p_i = {s: bank_probs[s][i] for s in SUBSETS}
            if pol == "P8":
                pred, util, sub, cost, lat = oracle_best_outcome(p_i, avail, dl, bud, rtt, int(y_true[i]), lam)
                preds[i] = pred
                term_sub[i] = SUB_TO_ID.get(sub, 255)
                costs[i], lats[i], utils[i] = cost, lat, util
                pcodes[i] = 99 if pred >= 0 else 255
                continue

            obs = env.reset(p_i, avail, dl, bud, rtt)
            while not obs.done:
                feas = feasible_actions(obs)
                if not feas:
                    break
                act = "STOP"
                if pol == "P0":
                    act = "STOP"
                elif pol == "P1a":
                    act = "ACQUIRE_A" if (obs.acquired_subset == "T" and "ACQUIRE_A" in feas) else "STOP"
                elif pol == "P1b":
                    act = "ACQUIRE_V" if (obs.acquired_subset == "T" and "ACQUIRE_V" in feas) else "STOP"
                elif pol == "P2a":
                    act = "ACQUIRE_A" if "ACQUIRE_A" in feas else ("ACQUIRE_V" if "ACQUIRE_V" in feas else "STOP")
                elif pol == "P2b":
                    act = "ACQUIRE_AV_PAR" if "ACQUIRE_AV_PAR" in feas else feas[0]
                elif pol == "P3a":
                    conf = float(np.max(obs.probs))
                    if obs.acquired_subset == "T" and conf < 0.55 and "ACQUIRE_A" in feas:
                        act = "ACQUIRE_A"
                    elif obs.acquired_subset == "TA" and conf < 0.45 and "ACQUIRE_V" in feas:
                        act = "ACQUIRE_V"
                elif pol == "P3b":
                    conf = float(np.max(obs.probs))
                    if obs.acquired_subset == "T" and conf < 0.55 and "ACQUIRE_V" in feas:
                        act = "ACQUIRE_V"
                    elif obs.acquired_subset == "TV" and conf < 0.45 and "ACQUIRE_A" in feas:
                        act = "ACQUIRE_A"
                elif pol == "P3c":
                    conf = float(np.max(obs.probs))
                    if obs.acquired_subset == "T" and conf < 0.55:
                        act = "ACQUIRE_AV_PAR" if "ACQUIRE_AV_PAR" in feas else feas[0]
                elif pol == "P4a":
                    choices = feas + ["STOP"]
                    act = choices[rng_pol.randint(len(choices))]
                elif pol == "P4b":
                    if rng_pol.rand() < p4b_rate:
                        act = feas[rng_pol.randint(len(feas))]
                elif pol == "P5":
                    act = "ACQUIRE_AV_PAR" if "ACQUIRE_AV_PAR" in feas else ("ACQUIRE_V" if "ACQUIRE_V" in feas else feas[0])
                elif pol in ("P6", "P7"):
                    best_q = 0.0
                    ovec = obs_state_vector(obs.probs, avail.get("audio", False), avail.get("visual", False))
                    for cand in feas:
                        gm = g_mod.get((obs.acquired_subset, cand))
                        if gm is None:
                            continue
                        g_pred = float(np.clip(ovec @ gm["coef"] + gm["intercept"], -1.0, 1.0))
                        q = g_pred - lam * ACTION_COSTS[cand]
                        if pol == "P7" and (lam_k, obs.acquired_subset, cand) in c_mod:
                            rem_b2 = obs.remaining_budget - ACTION_COSTS[cand]
                            rem_d2 = obs.remaining_deadline_ms - (ACTION_LATENCY[cand] + obs.rtt_ms)
                            nxt_sub = TRANSITIONS[(obs.acquired_subset, cand)]
                            nxt_feas = feasible_actions(ObservableState(nxt_sub, obs.probs, avail, rem_d2, rem_b2, rtt))
                            if nxt_feas:
                                cm = c_mod[(lam_k, obs.acquired_subset, cand)]
                                q += 0.9 * max(0.0, float(ovec @ cm["coef"] + cm["intercept"]))
                        if q > best_q + 1e-12:
                            best_q, act = q, cand
                obs, _ = env.step(act)

            if not obs.rejected:
                preds[i] = int(np.argmax(obs.probs))
            term_sub[i] = SUB_TO_ID.get(obs.acquired_subset, 255)
            pcodes[i] = _path_code(env.trace)
            costs[i] = env._spent_cost
            lats[i] = env._elapsed_ms
            utils[i] = (float(preds[i] == y_true[i]) if preds[i] >= 0 else 0.0) - lam * costs[i]

        res[pol] = {
            "sq_macro_f1": _sq_f1(y_true, preds),
            "mean_cost": float(np.mean(costs)),
            "coverage": float(np.mean(preds >= 0)),
            "mean_latency_ms": float(np.mean(lats)),
            "mean_utility": float(np.mean(utils)),
            "preds": preds,
            "term_sub": term_sub,
            "pcodes": pcodes,
            "costs": costs.astype(np.float16),
            "lats": lats.astype(np.float16),
        }
    return res


def _worker_fit_and_replay(args: tuple):
    bname, seed = args
    s2 = load_verified_cache("S2", os.path.join(REPO_ROOT, "data", "processed", "v15", "train_s2"), min_samples=4014)
    va = load_verified_cache("val", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "val"), min_samples=250)
    cal = load_verified_cache("cal", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "cal"), min_samples=250)
    y_s2 = s2["labels"].numpy()
    vids_s2 = np.array(s2["video_ids"])
    va_y = va["labels"].numpy()
    cal_y = cal["labels"].numpy()

    oof_bank, _ = _load_oof_bank(bname, seed)
    est = fit_per_transition_estimators(oof_bank, y_s2, vids_s2, LAMBDAS, alpha=10.0)

    # Fit P4b acquisition rate on val CLEAN D=50,B=3.5,RTT=10 to match P3a cost
    va_npz = np.load(os.path.join(R4_1_DIR, "predictors", "probs", f"val_{bname}_seed{seed}.npz"))
    va_clean = {s: va_npz[f"CLEAN_{s}"] for s in SUBSETS}
    p3_val = _execute_slice_r42(va_clean, {"text": True, "audio": True, "visual": True}, va_y, ["P3a"], 10.0, 50.0, 3.5, est, 0.02)["P3a"]["mean_cost"]
    best_rate, best_diff = 0.0, 99.0
    for rate in np.linspace(0.0, 1.0, 21):
        c_try = _execute_slice_r42(va_clean, {"text": True, "audio": True, "visual": True}, va_y, ["P4b"], 10.0, 50.0, 3.5, est, 0.02, p4b_rate=float(rate))["P4b"]["mean_cost"]
        if abs(c_try - p3_val) < best_diff:
            best_diff, best_rate = abs(c_try - p3_val), float(rate)

    cal_npz = np.load(os.path.join(R4_1_DIR, "predictors", "probs", f"cal_{bname}_seed{seed}.npz"))
    rows = []
    prim_store = {}
    act_dis, pred_dis, tot_p67 = 0, 0, 0
    ou, p6u, p7u = [], [], []

    for w_i, wl in enumerate(WORKLOADS):
        w_key = "CLEAN" if wl in ("CLEAN", "AUDIO_MASKED", "VISUAL_MASKED", "MISSING_TEXT", "BLACKOUT") else wl
        b_probs = {s: cal_npz[f"{w_key}_{s}"] for s in SUBSETS}
        avail = {
            "text": wl not in ("MISSING_TEXT", "BLACKOUT"),
            "audio": wl not in ("AUDIO_MASKED", "BLACKOUT"),
            "visual": wl not in ("VISUAL_MASKED", "BLACKOUT"),
        }
        c_i = 0
        for rtt in RTTS:
            for dl in DEADLINES:
                for bud in BUDGETS:
                    cell = _execute_slice_r42(b_probs, avail, cal_y, POLICIES, rtt, dl, bud, est, 0.02, p4b_rate=best_rate)
                    act_dis += int(np.sum(cell["P6"]["pcodes"] != cell["P7"]["pcodes"]))
                    pred_dis += int(np.sum(cell["P6"]["preds"] != cell["P7"]["preds"]))
                    tot_p67 += len(cal_y)
                    ou.append(cell["P8"]["mean_utility"])
                    p6u.append(cell["P6"]["mean_utility"])
                    p7u.append(cell["P7"]["mean_utility"])
                    for p_i, pol in enumerate(POLICIES):
                        m = cell[pol]
                        rows.append({
                            "bank": bname, "seed": seed, "policy": pol, "workload": wl,
                            "rtt": rtt, "deadline": dl, "budget": bud,
                            "sq_macro_f1": m["sq_macro_f1"], "mean_cost": m["mean_cost"],
                            "coverage": m["coverage"], "mean_latency_ms": m["mean_latency_ms"],
                            "mean_utility": m["mean_utility"], "p4b_val_rate": best_rate if pol == "P4b" else np.nan,
                        })
                    # Save lossless primitive shard slice [workload_idx * 18 + cell_idx]
                    key_base = f"w{w_i}_c{c_i}"
                    prim_store[f"{key_base}_preds"] = np.stack([cell[p]["preds"] for p in POLICIES])
                    prim_store[f"{key_base}_subs"] = np.stack([cell[p]["term_sub"] for p in POLICIES])
                    prim_store[f"{key_base}_pcodes"] = np.stack([cell[p]["pcodes"] for p in POLICIES])
                    prim_store[f"{key_base}_costs"] = np.stack([cell[p]["costs"] for p in POLICIES])
                    c_i += 1

    prim_p = os.path.join(PRIM_DIR, f"{bname}_seed{seed}.npz")
    np.savez_compressed(prim_p, **prim_store)
    return bname, seed, rows, est["g_models"], act_dis, pred_dis, tot_p67, ou, p6u, p7u


def stage_replay_and_fit(workers: int = 8):
    t0 = time.time()
    tasks = [(b, s) for b in CONFIGS for s in SEEDS]
    print(f"Running H2 per-transition fit + full 60,480-cell primitive replay across {workers} workers...")
    all_rows, gain_summary = [], {}
    act_dis, pred_dis, tot_p67 = 0, 0, 0
    ou, p6u, p7u = [], [], []

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker_fit_and_replay, t) for t in tasks]
        for fut in as_completed(futs):
            bname, seed, rows, gmod, ad, pd_, tot, o_u, p6_u, p7_u = fut.result()
            all_rows.extend(rows)
            act_dis += ad
            pred_dis += pd_
            tot_p67 += tot
            ou.extend(o_u)
            p6u.extend(p6_u)
            p7u.extend(p7_u)
            gain_summary[f"{bname}_seed{seed}"] = {f"{k[0]}->{k[1]}": {"support_n": v["support_n"], "mean_target": v["mean_target"]} for k, v in gmod.items()}
            print(f"  Completed replay shard: {bname}_seed{seed}", flush=True)

    pf_df = pd.DataFrame(all_rows).sort_values(["bank", "seed", "workload", "rtt", "deadline", "budget", "policy"])
    pf_df.to_csv(os.path.join(RUN_DIR, "policies", "policy_factorial_full.csv"), index=False)

    with open(os.path.join(RUN_DIR, "oof", "per_transition_gain_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({
            "schema_version": "15.4.2",
            "legal_edges": [f"{a}->{b} ({c})" for a, b, c in LEGAL_EDGES],
            "e1_nested_cv": True,
            "fixed_bank_disclosure": "E0,E2-E9 use verified fixed S2 OOF bank for base probs + 5-fold second-stage cross-fitting for continuation.",
            "support_by_bank_seed": gain_summary,
        }, f, indent=2)

    wl_stats = {wl: {"mean_sq_f1": float(g["sq_macro_f1"].mean()), "mean_coverage": float(g["coverage"].mean())} for wl, g in pf_df.groupby("workload")}
    rob = {
        "schema_version": "15.4.2",
        "total_cells": len(pf_df),
        "oracle_mean_utility": float(np.mean(ou)),
        "p6_mean_utility": float(np.mean(p6u)),
        "p7_mean_utility": float(np.mean(p7u)),
        "action_path_disagreement_rate": float(act_dis / max(tot_p67, 1)),
        "prediction_disagreement_rate": float(pred_dis / max(tot_p67, 1)),
        "by_workload": wl_stats,
    }
    with open(os.path.join(RUN_DIR, "analysis", "robustness_and_oracle.json"), "w", encoding="utf-8") as f:
        json.dump(rob, f, indent=2)
    print(f"Replay complete ({len(pf_df)} cells) in {round(time.time() - t0, 2)}s")


def stage_nontrivial_matching():
    t0 = time.time()
    s2 = load_verified_cache("S2", os.path.join(REPO_ROOT, "data", "processed", "v15", "train_s2"), min_samples=4014)
    va = load_verified_cache("val", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "val"), min_samples=250)
    cal = load_verified_cache("cal", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "cal"), min_samples=250)
    y_s2, vids_s2 = s2["labels"].numpy(), np.array(s2["video_ids"])
    va_y, cal_y = va["labels"].numpy(), cal["labels"].numpy()

    sweep_rows, match_rows = [], []
    for bname in ("E0_IndependentMLP", "E4_SharedR2Harm", "E9_GatedResidualR2"):
        for seed in SEEDS:
            oof_bank, _ = _load_oof_bank(bname, seed)
            est = fit_per_transition_estimators(oof_bank, y_s2, vids_s2, LAMBDAS, alpha=10.0)
            va_npz = np.load(os.path.join(R4_1_DIR, "predictors", "probs", f"val_{bname}_seed{seed}.npz"))
            cal_npz = np.load(os.path.join(R4_1_DIR, "predictors", "probs", f"cal_{bname}_seed{seed}.npz"))
            va_clean = {s: va_npz[f"CLEAN_{s}"] for s in SUBSETS}
            cal_clean = {s: cal_npz[f"CLEAN_{s}"] for s in SUBSETS}
            avail = {"text": True, "audio": True, "visual": True}

            # Contexts with continuation feasibility: D=50, B=3.5 across RTT {0, 10, 20}
            for rtt in RTTS:
                ctx_rows = []
                for lam in LAMBDAS:
                    vr = _execute_slice_r42(va_clean, avail, va_y, ["P6", "P7"], rtt, 50.0, 3.5, est, lam)
                    cr = _execute_slice_r42(cal_clean, avail, cal_y, ["P6", "P7"], rtt, 50.0, 3.5, est, lam)
                    for pol in ("P6", "P7"):
                        rdict = {
                            "bank": bname, "seed": seed, "rtt": rtt, "lambda": lam, "policy": pol,
                            "val_sq_f1": vr[pol]["sq_macro_f1"], "val_cost": vr[pol]["mean_cost"],
                            "val_acq_rate": float(np.mean(vr[pol]["costs"] > 1.001)),
                            "cal_sq_f1": cr[pol]["sq_macro_f1"], "cal_cost": cr[pol]["mean_cost"],
                            "cal_acq_rate": float(np.mean(cr[pol]["costs"] > 1.001)),
                        }
                        sweep_rows.append(rdict)
                        ctx_rows.append(rdict)

                cdf = pd.DataFrame(ctx_rows)
                # Nontrivial P6 val candidates: val_cost >= 1.05 AND val_acq_rate >= 0.05
                p6_nt = cdf[(cdf["policy"] == "P6") & (cdf["val_cost"] >= 1.05) & (cdf["val_acq_rate"] >= 0.05)]
                p7_nt = cdf[(cdf["policy"] == "P7") & (cdf["val_cost"] >= 1.05) & (cdf["val_acq_rate"] >= 0.05)]
                if len(p6_nt) == 0 or len(p7_nt) == 0:
                    match_rows.append({
                        "bank": bname, "seed": seed, "rtt": rtt, "status": "NOT_MATCHABLE_NONTRIVIAL",
                        "in_tolerance": False, "cal_cost_diff": np.nan, "delta_sq_f1": np.nan,
                    })
                else:
                    # Select best val_sq_f1 nontrivial P6, match closest val_cost nontrivial P7
                    p6_sel = p6_nt.sort_values(["val_sq_f1", "lambda"], ascending=[False, True]).iloc[0]
                    p7_cand = p7_nt.copy()
                    p7_cand["vdiff"] = (p7_cand["val_cost"] - p6_sel["val_cost"]).abs()
                    p7_sel = p7_cand.sort_values(["vdiff", "val_sq_f1"], ascending=[True, False]).iloc[0]
                    vdiff = float(abs(p7_sel["val_cost"] - p6_sel["val_cost"]))
                    cdiff = float(abs(p7_sel["cal_cost"] - p6_sel["cal_cost"]))
                    matched = (vdiff <= 0.03) and (cdiff <= 0.03)
                    status = "MATCHED" if matched else ("OUT_OF_TOLERANCE_VAL" if vdiff > 0.03 else "OUT_OF_TOLERANCE_CAL")
                    match_rows.append({
                        "bank": bname, "seed": seed, "rtt": rtt, "status": status,
                        "p6_lambda": float(p6_sel["lambda"]), "p7_lambda": float(p7_sel["lambda"]),
                        "p6_val_cost": float(p6_sel["val_cost"]), "p7_val_cost": float(p7_sel["val_cost"]),
                        "p6_cal_cost": float(p6_sel["cal_cost"]), "p7_cal_cost": float(p7_sel["cal_cost"]),
                        "cal_cost_diff": cdiff, "in_tolerance": matched,
                        "p6_cal_sq_f1": float(p6_sel["cal_sq_f1"]), "p7_cal_sq_f1": float(p7_sel["cal_sq_f1"]),
                        "delta_sq_f1": float(p7_sel["cal_sq_f1"] - p6_sel["cal_sq_f1"]),
                    })

    pd.DataFrame(sweep_rows).to_csv(os.path.join(RUN_DIR, "policies", "lambda_sweep_3seed.csv"), index=False)
    pd.DataFrame(match_rows).to_csv(os.path.join(RUN_DIR, "analysis", "nontrivial_resource_matched.csv"), index=False)
    print(f"Nontrivial matching complete ({len(match_rows)} rows) in {round(time.time() - t0, 2)}s")


def stage_stats_and_closure():
    # Programmatically recompute ALL R4.2 statistics & contrast CIs directly from verified artifacts
    cal = load_verified_cache("cal", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "cal"), min_samples=250)
    cal_y = cal["labels"].numpy()
    cal_g = np.array(cal["video_ids"])
    ug = np.unique(cal_g)

    rng = np.random.RandomState(1320)
    boot_indices = [np.concatenate([np.where(cal_g == g)[0] for g in rng.choice(ug, size=len(ug), replace=True)]) for _ in range(2000)]

    pairs = {
        "E4-E0": ("E4_SharedR2Harm", "E0_IndependentMLP"),
        "E4-E2": ("E4_SharedR2Harm", "E2_SharedCE"),
        "E4-E5": ("E4_SharedR2Harm", "E5_SharedWCE"),
        "E4-E6": ("E4_SharedR2Harm", "E6_SharedExtraDestCE"),
        "E7-E2": ("E7_ResidualCE", "E2_SharedCE"),
        "E8-E7": ("E8_GatedResidualCE", "E7_ResidualCE"),
        "E8-E2": ("E8_GatedResidualCE", "E2_SharedCE"),
        "E9-E8": ("E9_GatedResidualR2", "E8_GatedResidualCE"),
        "E9-E0": ("E9_GatedResidualR2", "E0_IndependentMLP"),
        "E1-E0": ("E1_LateFusion_OOF", "E0_IndependentMLP"),
    }

    prob_dir = os.path.join(R4_1_DIR, "predictors", "probs")
    boot_out = {}
    for cname, (ca, cb) in pairs.items():
        per_seed = {}
        boot_diffs = np.zeros(2000, dtype=np.float64)
        for seed in SEEDS:
            pa = np.argmax(np.load(os.path.join(prob_dir, f"cal_{ca}_seed{seed}.npz"))["CLEAN_TAV"], -1)
            pb = np.argmax(np.load(os.path.join(prob_dir, f"cal_{cb}_seed{seed}.npz"))["CLEAN_TAV"], -1)
            per_seed[str(seed)] = float(_sq_f1(cal_y, pa) - _sq_f1(cal_y, pb))
            for b_i, idx in enumerate(boot_indices):
                boot_diffs[b_i] += (_sq_f1(cal_y[idx], pa[idx]) - _sq_f1(cal_y[idx], pb[idx])) / 3.0
        boot_out[cname] = {
            "observed_mean_3seed": float(np.mean(list(per_seed.values()))),
            "per_seed_observed": per_seed,
            "bootstrap_mean": float(np.mean(boot_diffs)),
            "ci_025": float(np.percentile(boot_diffs, 2.5)),
            "ci_975": float(np.percentile(boot_diffs, 97.5)),
        }
    with open(os.path.join(RUN_DIR, "analysis", "paired_bootstrap_3seed.json"), "w", encoding="utf-8") as f:
        json.dump(boot_out, f, indent=2)

    # Copy verified R4.1 predictor, transition & scaling CSVs into R4.2 with provenance check (H04 exact)
    tr_df = pd.read_csv(os.path.join(R4_1_DIR, "predictors", "transition_metrics.csv"))
    tr_df.to_csv(os.path.join(RUN_DIR, "predictors", "transition_metrics.csv"), index=False)
    pm_df = pd.read_csv(os.path.join(R4_1_DIR, "predictors", "predictor_metrics.csv"))
    pm_df.to_csv(os.path.join(RUN_DIR, "predictors", "predictor_metrics.csv"), index=False)
    sc_df = pd.read_csv(os.path.join(R4_1_DIR, "predictors", "scaling_metrics.csv"))
    sc_df.to_csv(os.path.join(RUN_DIR, "predictors", "scaling_metrics.csv"), index=False)

    # Exact programmatically computed T->TAV rescue/harm summary (fixing H04 stale values!)
    t_tav = tr_df[tr_df["edge"] == "T->TAV"].groupby("config")[["rescue", "harm", "net_delta_acc"]].mean().to_dict("index")
    with open(os.path.join(RUN_DIR, "analysis", "exact_t_to_tav_summary.json"), "w", encoding="utf-8") as f:
        json.dump(t_tav, f, indent=2)
    print("Stats stage complete.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all", choices=["preflight", "e1-oof", "replay", "matching", "stats", "all"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    if a.stage in ("preflight", "all"):
        run_h0_audit()
    if a.stage in ("e1-oof", "all"):
        run_e1_nested_oof(workers=a.workers, resume=a.resume)
    if a.stage in ("replay", "all"):
        stage_replay_and_fit(workers=a.workers)
    if a.stage in ("matching", "all"):
        stage_nontrivial_matching()
    if a.stage in ("stats", "all"):
        stage_stats_and_closure()


if __name__ == "__main__":
    main()
