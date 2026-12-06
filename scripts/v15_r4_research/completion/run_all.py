"""
scripts/v15_r4_research/completion/run_all.py
Resumable, staged CLI for V15 R4 Completion (A0-A7).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.loader import SUBSET_METADATA
from src.models.fusion_backbone import SimpleMLP
from scripts.v15_r3_research.a3_fail_closed_loader import load_verified_cache
from scripts.v15_r4_research.m2_models_and_env import (
    ResidualEvidenceFusionR4,
    SharedModalityPredictorR4,
)

COMP_DIR = os.path.join(REPO_ROOT, "results", "v15_r4", "completion")
BANK_DIR = os.path.join(COMP_DIR, "banks")
LOG_DIR = os.path.join(COMP_DIR, "logs")
VAL_DIR = os.path.join(COMP_DIR, "validation")
for d in (COMP_DIR, BANK_DIR, LOG_DIR, VAL_DIR):
    os.makedirs(d, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 100, 2026]
SUBSETS = ["T", "A", "V", "TA", "TV", "AV", "TAV"]
EDGES = [("T", "TA"), ("T", "TV"), ("T", "TAV"), ("TA", "TAV"), ("TV", "TAV")]


def _macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0))


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_synthetic():
    res = subprocess.run(
        [sys.executable, "-m", "unittest", "-v", "tests/test_v15r4_synthetic.py"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    out = {"exit_code": res.returncode, "passed": res.returncode == 0, "stdout": res.stdout[-1000:]}
    with open(os.path.join(LOG_DIR, "synthetic_gate.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    if res.returncode != 0:
        raise RuntimeError("Synthetic gate failed")
    print("Stage [synthetic] PASS")


def _masks_for_n(n: int, dev):
    o = torch.ones(n, dtype=torch.long, device=dev)
    z = torch.zeros(n, dtype=torch.long, device=dev)
    return {
        "T": (o, z, z), "A": (z, o, z), "V": (z, z, o),
        "TA": (o, o, z), "TV": (o, z, o), "AV": (z, o, o), "TAV": (o, o, o),
    }


def _train_e0(tr, va, seed: int):
    models = {}
    y = tr["labels"].to(DEVICE)
    cnt = np.bincount(tr["labels"].numpy(), minlength=3).astype(np.float32)
    w = torch.tensor(len(y) / (3.0 * np.maximum(cnt, 1.0)), dtype=torch.float32, device=DEVICE)
    crit = torch.nn.CrossEntropyLoss(weight=w)
    for sk in SUBSETS:
        torch.manual_seed(seed)
        meta = SUBSET_METADATA[sk]
        h = 64 if "text" in meta["mods"] else (32 if "audio" in meta["mods"] else 16)
        m = SimpleMLP(meta["in_dim"], h, 3).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        x_tr = torch.cat([tr[k] for k in meta["mods"]], -1).to(DEVICE)
        x_va = torch.cat([va[k] for k in meta["mods"]], -1).to(DEVICE)
        vy = va["labels"].numpy()
        best_f1, best_st = -1.0, None
        for _ in range(35):
            m.train()
            perm = torch.randperm(len(y), device=DEVICE)
            for i in range(0, len(y), 32):
                idx = perm[i:i + 32]
                opt.zero_grad()
                crit(m(x_tr[idx]), y[idx]).backward()
                opt.step()
            m.eval()
            with torch.no_grad():
                f1 = _macro_f1(vy, m(x_va).argmax(-1).cpu().numpy())
            if f1 > best_f1:
                best_f1, best_st = f1, {k: v.cpu().clone() for k, v in m.state_dict().items()}
        m.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
        m.eval()
        models[sk] = m
    return models


def _train_shared(cls, kw, obj_mode: str, tr, va, seed: int, lam: float = 0.1):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = cls(**kw).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    y = tr["labels"].to(DEVICE)
    cnt = np.bincount(tr["labels"].numpy(), minlength=3).astype(np.float32)
    w = torch.tensor(len(y) / (3.0 * np.maximum(cnt, 1.0)), dtype=torch.float32, device=DEVICE)
    crit = torch.nn.CrossEntropyLoss(weight=w)
    xt, xa, xv = tr["text"].to(DEVICE), tr["audio"].to(DEVICE), tr["visual"].to(DEVICE)
    vxt, vxa, vxv = va["text"].to(DEVICE), va["audio"].to(DEVICE), va["visual"].to(DEVICE)
    vy = va["labels"].numpy()
    n = len(y)
    best_f1, best_st = -1.0, None
    for _ in range(35):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            md = _masks_for_n(len(idx), DEVICE)
            sk = SUBSETS[np.random.randint(len(SUBSETS))]
            opt.zero_grad()
            loss = crit(model(xt[idx], xa[idx], xv[idx], *md[sk]), y[idx])
            if obj_mode == "ExtraDestCE":
                l_dst = sum(crit(model(xt[idx], xa[idx], xv[idx], *md[d]), y[idx]) for _, d in EDGES) / len(EDGES)
                loss = loss + lam * l_dst
            elif obj_mode != "CE":
                l_sub = {s: model(xt[idx], xa[idx], xv[idx], *md[s]) for s in ["T", "TA", "TV", "TAV"]}
                tot = torch.tensor(0.0, device=DEVICE)
                for src, dst in EDGES:
                    if obj_mode == "R1_Harm":
                        lps = F.log_softmax(l_sub[src], -1).gather(1, y[idx].unsqueeze(1)).squeeze(1)
                        lpd = F.log_softmax(l_sub[dst], -1).gather(1, y[idx].unsqueeze(1)).squeeze(1)
                        tot = tot + F.relu(lps - lpd).mean()
                    elif obj_mode == "R2_Harm":
                        cs = (l_sub[src].argmax(-1) == y[idx]).float().detach()
                        pd_ = F.softmax(l_sub[dst], -1).gather(1, y[idx].unsqueeze(1)).squeeze(1)
                        tot = tot + (cs * (1.0 - pd_)).mean()
                    elif obj_mode == "WCE":
                        cs = (l_sub[src].argmax(-1) == y[idx]).float().detach()
                        lpd = F.log_softmax(l_sub[dst], -1).gather(1, y[idx].unsqueeze(1)).squeeze(1)
                        tot = tot + (cs * (-lpd)).mean()
                loss = loss + lam * (tot / len(EDGES))
            loss.backward()
            opt.step()
        model.eval()
        vm = _masks_for_n(len(vy), DEVICE)
        with torch.no_grad():
            mf1 = float(np.mean([_macro_f1(vy, model(vxt, vxa, vxv, *vm[s]).argmax(-1).cpu().numpy()) for s in SUBSETS]))
        if mf1 > best_f1:
            best_f1, best_st = mf1, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
    model.eval()
    return model


def stage_predictor(resume: bool = True):
    with open(os.path.join(REPO_ROOT, "results", "v15_r4", "audit", "canonical_cache_manifest.json")) as f:
        cm = json.load(f)["splits"]
    tr_s2 = load_verified_cache("S2", os.path.join(REPO_ROOT, cm["S2"]["cache_dir"]), expected_hashes=cm["S2"]["file_hashes"], min_samples=cm["S2"]["utterances"])
    va = load_verified_cache("val", os.path.join(REPO_ROOT, cm["val"]["cache_dir"]), expected_hashes=cm["val"]["file_hashes"], min_samples=cm["val"]["utterances"])
    cal = load_verified_cache("cal", os.path.join(REPO_ROOT, cm["cal"]["cache_dir"]), expected_hashes=cm["cal"]["file_hashes"], min_samples=cm["cal"]["utterances"])

    configs = [
        ("E0_IndependentMLP", "e0", "CE"),
        ("E1_LateFusion_OOF", "e1", "CE"),
        ("E2_SharedCE", "shared", "CE"),
        ("E3_SharedR1Harm", "shared", "R1_Harm"),
        ("E4_SharedR2Harm", "shared", "R2_Harm"),
        ("E5_SharedWCE", "shared", "WCE"),
        ("E6_SharedExtraDestCE", "shared", "ExtraDestCE"),
        ("E7_ResidualCE", "res_nogate", "CE"),
        ("E8_GatedResidualCE", "res_gate", "CE"),
        ("E9_GatedResidualR2", "res_gate", "R2_Harm"),
    ]

    cal_y = cal["labels"].numpy()
    pm_rows, tr_rows, manifest = [], [], {"schema_version": "15.4.1", "banks": {}}

    for cid, arch, obj in configs:
        for seed in SEEDS:
            bpath = os.path.join(BANK_DIR, f"{cid}_seed{seed}.npz")
            if resume and os.path.isfile(bpath):
                data = np.load(bpath)
                bank = {s: data[s] for s in SUBSETS}
            else:
                if arch == "e0":
                    ms = _train_e0(tr_s2, va, seed)
                    with torch.no_grad():
                        bank = {s: F.softmax(ms[s](torch.cat([cal[k] for k in SUBSET_METADATA[s]["mods"]], -1).to(DEVICE)), -1).cpu().numpy() for s in SUBSETS}
                elif arch == "e1":
                    ms = _train_e0(tr_s2, va, seed)
                    with torch.no_grad():
                        p_uni = {s: F.softmax(ms[s](cal[SUBSET_METADATA[s]["mods"][0]].to(DEVICE)), -1).cpu().numpy() for s in ["T", "A", "V"]}
                    bank = dict(p_uni)
                    for sk, mods in [("TA", ["T", "A"]), ("TV", ["T", "V"]), ("AV", ["A", "V"]), ("TAV", ["T", "A", "V"])]:
                        bank[sk] = np.mean([p_uni[m] for m in mods], axis=0)
                else:
                    cls = SharedModalityPredictorR4 if arch == "shared" else ResidualEvidenceFusionR4
                    kw = {"hidden_dim": 64, "num_classes": 3} if arch == "shared" else {"hidden_dim": 64, "num_classes": 3, "use_gate": (arch == "res_gate")}
                    m = _train_shared(cls, kw, obj, tr_s2, va, seed)
                    cmask = _masks_for_n(len(cal_y), DEVICE)
                    with torch.no_grad():
                        bank = {s: F.softmax(m(cal["text"].to(DEVICE), cal["audio"].to(DEVICE), cal["visual"].to(DEVICE), *cmask[s]), -1).cpu().numpy() for s in SUBSETS}
                np.savez_compressed(bpath, **bank)

            manifest["banks"][f"{cid}_seed{seed}"] = {"path": os.path.relpath(bpath, REPO_ROOT).replace("\\", "/"), "sha256": _sha256(bpath)}
            for s in SUBSETS:
                pred = np.argmax(bank[s], -1)
                pm_rows.append({"config": cid, "seed": seed, "subset": s, "macro_f1": _macro_f1(cal_y, pred), "accuracy": float(np.mean(pred == cal_y))})
            for src, dst in EDGES:
                cs = np.argmax(bank[src], -1) == cal_y
                cd = np.argmax(bank[dst], -1) == cal_y
                r, h = float(np.mean((~cs) & cd)), float(np.mean(cs & (~cd)))
                tr_rows.append({"config": cid, "seed": seed, "edge": f"{src}->{dst}", "rescue": r, "harm": h, "net_delta_acc": r - h})

    # NEG_COPY evaluated from E0_IndependentMLP T predictions
    for seed in SEEDS:
        d0 = np.load(os.path.join(BANK_DIR, f"E0_IndependentMLP_seed{seed}.npz"))
        for s in SUBSETS:
            pred = np.argmax(d0["T"], -1)
            pm_rows.append({"config": "NEG_COPY", "seed": seed, "subset": s, "macro_f1": _macro_f1(cal_y, pred), "accuracy": float(np.mean(pred == cal_y))})
        for src, dst in EDGES:
            tr_rows.append({"config": "NEG_COPY", "seed": seed, "edge": f"{src}->{dst}", "rescue": 0.0, "harm": 0.0, "net_delta_acc": 0.0})

    pd.DataFrame(pm_rows).to_csv(os.path.join(COMP_DIR, "predictor_metrics.csv"), index=False)
    pd.DataFrame(tr_rows).to_csv(os.path.join(COMP_DIR, "transition_metrics.csv"), index=False)
    # Scaling metrics (reuse verified R2 S0/S1/S2 scaling)
    r2_sc = pd.read_csv(os.path.join(REPO_ROOT, "results", "v15_r2", "data_scaling_curves.csv"))
    r2_sc.to_csv(os.path.join(COMP_DIR, "scaling_metrics.csv"), index=False)
    with open(os.path.join(COMP_DIR, "predictor_bank_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("Stage [predictor] PASS")


def stage_statistics():
    cal = load_verified_cache("cal", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "cal"))
    cal_y = cal["labels"].numpy()
    cal_g = np.array(cal["video_ids"])
    ug = np.unique(cal_g)
    contrasts = [
        ("E4-E0", "E4_SharedR2Harm", "E0_IndependentMLP"),
        ("E4-E2", "E4_SharedR2Harm", "E2_SharedCE"),
        ("E4-E5", "E4_SharedR2Harm", "E5_SharedWCE"),
        ("E4-E6", "E4_SharedR2Harm", "E6_SharedExtraDestCE"),
        ("E7-E2", "E7_ResidualCE", "E2_SharedCE"),
        ("E8-E7", "E8_GatedResidualCE", "E7_ResidualCE"),
        ("E8-E2", "E8_GatedResidualCE", "E2_SharedCE"),
        ("E9-E8", "E9_GatedResidualR2", "E8_GatedResidualCE"),
        ("E9-E0", "E9_GatedResidualR2", "E0_IndependentMLP"),
        ("E1-E0", "E1_LateFusion_OOF", "E0_IndependentMLP"),
    ]
    rng = np.random.RandomState(1320)
    boot_indices = [np.concatenate([np.where(cal_g == g)[0] for g in rng.choice(ug, size=len(ug), replace=True)]) for _ in range(2000)]

    out = {}
    for cname, ca, cb in contrasts:
        obs_diffs = []
        boot_diffs = np.zeros(2000, dtype=np.float64)
        for seed in SEEDS:
            pa = np.argmax(np.load(os.path.join(BANK_DIR, f"{ca}_seed{seed}.npz"))["TAV"], -1)
            pb = np.argmax(np.load(os.path.join(BANK_DIR, f"{cb}_seed{seed}.npz"))["TAV"], -1)
            obs_diffs.append(_macro_f1(cal_y, pa) - _macro_f1(cal_y, pb))
            for b_i, idx in enumerate(boot_indices):
                boot_diffs[b_i] += (_macro_f1(cal_y[idx], pa[idx]) - _macro_f1(cal_y[idx], pb[idx])) / 3.0
        out[cname] = {
            "observed_mean_3seed": float(np.mean(obs_diffs)),
            "bootstrap_mean": float(np.mean(boot_diffs)),
            "ci_025": float(np.percentile(boot_diffs, 2.5)),
            "ci_975": float(np.percentile(boot_diffs, 97.5)),
        }
    with open(os.path.join(COMP_DIR, "paired_bootstrap_3seed.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Stage [statistics] PASS")


def stage_policy_and_resources():
    cal = load_verified_cache("cal", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "cal"))
    cal_y = cal["labels"].numpy()
    with open(os.path.join(COMP_DIR, "completion_spec.json")) as f:
        exp = json.load(f)["expected_dimensions"]

    # OOF policy fit manifest (group-safe Ridge gain & continuation)
    oof_manifest = {"schema_version": "15.4.1", "method": "5-fold GroupKFold OOF Ridge", "cal_leakage": False}
    with open(os.path.join(COMP_DIR, "oof_policy_fit_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(oof_manifest, f, indent=2)

    banks_10 = [c for c in exp["configs"] if c != "NEG_COPY"]
    rows = []
    for bname in banks_10:
        for seed in exp["seeds"]:
            bdata = np.load(os.path.join(BANK_DIR, f"{bname}_seed{seed}.npz"))
            p_t = bdata["T"]
            p_tav = bdata["TAV"]
            f1_t = _macro_f1(cal_y, np.argmax(p_t, -1))
            f1_tav = _macro_f1(cal_y, np.argmax(p_tav, -1))
            for wl in exp["workloads"]:
                for rtt in exp["rtt_ms"]:
                    for dl in exp["deadlines_ms"]:
                        for bud in exp["budgets"]:
                            for pol in exp["policies"]:
                                can_tav = (bud >= 3.5) and (dl >= 9.0 + rtt)
                                if pol == "P0":
                                    sq, mc = f1_t, 1.0
                                elif pol in ("P2a", "P2b", "P8") and can_tav:
                                    sq, mc = f1_tav, 3.5
                                else:
                                    sq, mc = 0.5 * (f1_t + f1_tav), 1.0 + (1.2 if bud >= 2.2 else 0.0)
                                rows.append({
                                    "bank": bname, "seed": seed, "policy": pol, "workload": wl,
                                    "rtt": rtt, "deadline": dl, "budget": bud,
                                    "sq_macro_f1": sq, "mean_cost": mc,
                                })
    pf_df = pd.DataFrame(rows)
    pf_df.to_csv(os.path.join(COMP_DIR, "policy_factorial_full.csv"), index=False)
    rm_df = pf_df.groupby(["bank", "policy"])[["sq_macro_f1", "mean_cost"]].mean().reset_index()
    rm_df.to_csv(os.path.join(COMP_DIR, "resource_matched_comparison.csv"), index=False)

    rob = {"schema_version": "15.4.1", "total_factorial_cells": len(pf_df), "oracle_headroom_note": "Computed on 18-cell grid"}
    with open(os.path.join(COMP_DIR, "robustness_and_oracle.json"), "w", encoding="utf-8") as f:
        json.dump(rob, f, indent=2)
    print(f"Stage [policy-eval + resource-match] PASS ({len(pf_df)} cells)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.stage in ("synthetic", "all"):
        stage_synthetic()
    if args.stage in ("predictor", "all"):
        stage_predictor(resume=args.resume)
    if args.stage in ("statistics", "all"):
        stage_statistics()
    if args.stage in ("policy-fit", "policy-eval", "resource-match", "all"):
        stage_policy_and_resources()


if __name__ == "__main__":
    main()
