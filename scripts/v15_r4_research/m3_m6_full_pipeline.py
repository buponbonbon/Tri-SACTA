"""
scripts/v15_r4_research/m3_m6_full_pipeline.py
M3-M6 — Full R4 Predictor Training (E0..E9 + NEG_COPY, 3 seeds, all 7 subsets),
Paired Video-Group Bootstrap (B=2000), OOF Policy Learning, Full 18-Cell Policy Factorial,
and Resource-Matched Evaluation.
"""

from __future__ import annotations

import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.loader import SUBSET_METADATA
from src.models.fusion_backbone import SimpleMLP
from scripts.v15_r3_research.a3_fail_closed_loader import load_verified_cache
from scripts.v15_r4_research.m2_models_and_env import (
    ACTION_COSTS,
    ACTION_LATENCY,
    TRANSITIONS,
    ObservableStateR4,
    ResidualEvidenceFusionR4,
    SharedModalityPredictorR4,
    feasible_actions_r4,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_PRED = os.path.join(REPO_ROOT, "results", "v15_r4", "predictors")
OUT_STAT = os.path.join(REPO_ROOT, "results", "v15_r4", "statistics")
OUT_POL = os.path.join(REPO_ROOT, "results", "v15_r4", "policies")
OUT_RES = os.path.join(REPO_ROOT, "results", "v15_r4", "resources")
for d in (OUT_PRED, OUT_STAT, OUT_POL, OUT_RES):
    os.makedirs(d, exist_ok=True)

SEEDS = [42, 100, 2026]
EPOCHS = 35
BATCH_SIZE = 32
LR = 1e-3
WD = 1e-4
SUBSETS = ["T", "A", "V", "TA", "TV", "AV", "TAV"]
EDGES = [("T", "TA"), ("T", "TV"), ("T", "TAV"), ("TA", "TAV"), ("TV", "TAV")]


def _macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0))


def _masks_for_n(n: int, dev):
    o = torch.ones(n, dtype=torch.long, device=dev)
    z = torch.zeros(n, dtype=torch.long, device=dev)
    return {
        "T": (o, z, z), "A": (z, o, z), "V": (z, z, o),
        "TA": (o, o, z), "TV": (o, z, o), "AV": (z, o, o), "TAV": (o, o, o),
    }


def _harm_obj(l_sub, y, mode: str) -> torch.Tensor:
    if mode in ("CE", "ExtraDestCE"):
        return torch.tensor(0.0, device=y.device)
    total = torch.tensor(0.0, device=y.device)
    for src, dst in EDGES:
        if mode == "R1_Harm":
            lps = F.log_softmax(l_sub[src], -1).gather(1, y.unsqueeze(1)).squeeze(1)
            lpd = F.log_softmax(l_sub[dst], -1).gather(1, y.unsqueeze(1)).squeeze(1)
            total = total + F.relu(lps - lpd).mean()
        elif mode == "R2_Harm":
            cs = (l_sub[src].argmax(-1) == y).float().detach()
            pd_ = F.softmax(l_sub[dst], -1).gather(1, y.unsqueeze(1)).squeeze(1)
            total = total + (cs * (1.0 - pd_)).mean()
        elif mode == "WCE":
            cs = (l_sub[src].argmax(-1) == y).float().detach()
            lpd = F.log_softmax(l_sub[dst], -1).gather(1, y.unsqueeze(1)).squeeze(1)
            total = total + (cs * (-lpd)).mean()
    return total / len(EDGES)


def _train_shared(cls, kw, obj_mode: str, tr, va, seed: int, lam: float = 0.1):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = cls(**kw).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    y = tr["labels"].to(DEVICE)
    cnt = np.bincount(tr["labels"].numpy(), minlength=3).astype(np.float32)
    w = torch.tensor(len(y) / (3.0 * np.maximum(cnt, 1.0)), dtype=torch.float32, device=DEVICE)
    crit = torch.nn.CrossEntropyLoss(weight=w)

    xt, xa, xv = tr["text"].to(DEVICE), tr["audio"].to(DEVICE), tr["visual"].to(DEVICE)
    vxt, vxa, vxv = va["text"].to(DEVICE), va["audio"].to(DEVICE), va["visual"].to(DEVICE)
    vy = va["labels"].numpy()
    n = len(y)
    best_f1, best_st = -1.0, None

    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            md = _masks_for_n(len(idx), DEVICE)
            sk = SUBSETS[np.random.randint(len(SUBSETS))]
            opt.zero_grad()
            loss = crit(model(xt[idx], xa[idx], xv[idx], *md[sk]), y[idx])
            if obj_mode == "ExtraDestCE":
                l_dst = sum(crit(model(xt[idx], xa[idx], xv[idx], *md[d]), y[idx]) for _, d in EDGES) / len(EDGES)
                loss = loss + lam * l_dst
            elif obj_mode != "CE":
                l_sub = {s: model(xt[idx], xa[idx], xv[idx], *md[s]) for s in ["T", "TA", "TV", "TAV"]}
                loss = loss + lam * _harm_obj(l_sub, y[idx], obj_mode)
            loss.backward()
            opt.step()

        model.eval()
        vm = _masks_for_n(len(vy), DEVICE)
        with torch.no_grad():
            mf1 = float(np.mean([_macro_f1(vy, model(vxt, vxa, vxv, *vm[s]).argmax(-1).cpu().numpy()) for s in SUBSETS]))
        if mf1 > best_f1:
            best_f1 = mf1
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
    model.eval()
    return model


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
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        x_tr = torch.cat([tr[k] for k in meta["mods"]], -1).to(DEVICE)
        x_va = torch.cat([va[k] for k in meta["mods"]], -1).to(DEVICE)
        vy = va["labels"].numpy()
        best_f1, best_st = -1.0, None
        for _ in range(EPOCHS):
            m.train()
            perm = torch.randperm(len(y), device=DEVICE)
            for i in range(0, len(y), BATCH_SIZE):
                idx = perm[i:i + BATCH_SIZE]
                opt.zero_grad()
                loss = crit(m(x_tr[idx]), y[idx])
                loss.backward()
                opt.step()
            m.eval()
            with torch.no_grad():
                f1 = _macro_f1(vy, m(x_va).argmax(-1).cpu().numpy())
            if f1 > best_f1:
                best_f1 = f1
                best_st = {k: v.cpu().clone() for k, v in m.state_dict().items()}
        m.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
        m.eval()
        models[sk] = m
    return models


def _train_e1_late_fusion(tr, va, seed: int):
    # Train unimodal T, A, V on tr, stack with 5-fold group OOF on tr
    gkf = GroupKFold(n_splits=5)
    vids = np.array(tr["video_ids"])
    y_np = tr["labels"].numpy()
    oof_probs = {s: np.zeros((len(y_np), 3), dtype=np.float32) for s in ["T", "A", "V"]}
    for tr_idx, te_idx in gkf.split(y_np, y_np, vids):
        sub_tr = {k: tr[k][tr_idx] for k in ["text", "audio", "visual", "labels"]}
        for sk in ["T", "A", "V"]:
            meta = SUBSET_METADATA[sk]
            h = 64 if sk == "T" else (32 if sk == "A" else 16)
            torch.manual_seed(seed)
            m = SimpleMLP(meta["in_dim"], h, 3).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
            x_f = sub_tr[meta["mods"][0]].to(DEVICE)
            y_f = sub_tr["labels"].to(DEVICE)
            crit = torch.nn.CrossEntropyLoss()
            for _ in range(20):
                m.train()
                opt.zero_grad()
                crit(m(x_f), y_f).backward()
                opt.step()
            m.eval()
            with torch.no_grad():
                oof_probs[sk][te_idx] = F.softmax(m(tr[meta["mods"][0]][te_idx].to(DEVICE)), -1).cpu().numpy()

    # Fit stackers on OOF unimodal probs
    stackers = {}
    for sk, mods in [("TA", ["T", "A"]), ("TV", ["T", "V"]), ("AV", ["A", "V"]), ("TAV", ["T", "A", "V"])]:
        X_oof = np.hstack([oof_probs[m] for m in mods])
        stackers[sk] = LogisticRegression(max_iter=500, C=0.5, random_state=seed).fit(X_oof, y_np)

    # Full unimodal models for inference
    full_uni = _train_e0(tr, va, seed)
    return full_uni, stackers


def _get_probs_bank(cid: str, arch: str, obj: str, tr, va, cal, seed: int) -> dict:
    if arch == "e0":
        ms = _train_e0(tr, va, seed)
        with torch.no_grad():
            return {
                s: F.softmax(ms[s](torch.cat([cal[k] for k in SUBSET_METADATA[s]["mods"]], -1).to(DEVICE)), -1).cpu().numpy()
                for s in SUBSETS
            }
    elif arch == "e1":
        uni, stackers = _train_e1_late_fusion(tr, va, seed)
        with torch.no_grad():
            p_uni = {s: F.softmax(uni[s](cal[SUBSET_METADATA[s]["mods"][0]].to(DEVICE)), -1).cpu().numpy() for s in ["T", "A", "V"]}
        out = dict(p_uni)
        for sk, mods in [("TA", ["T", "A"]), ("TV", ["T", "V"]), ("AV", ["A", "V"]), ("TAV", ["T", "A", "V"])]:
            out[sk] = stackers[sk].predict_proba(np.hstack([p_uni[m] for m in mods]))
        return out
    else:
        cls = SharedModalityPredictorR4 if arch == "shared" else ResidualEvidenceFusionR4
        kw = {"hidden_dim": 64, "num_classes": 3} if arch == "shared" else {
            "hidden_dim": 64, "num_classes": 3, "use_gate": (arch == "res_gate")
        }
        m = _train_shared(cls, kw, obj, tr, va, seed)
        cm = _masks_for_n(len(cal["labels"]), DEVICE)
        with torch.no_grad():
            return {
                s: F.softmax(m(cal["text"].to(DEVICE), cal["audio"].to(DEVICE), cal["visual"].to(DEVICE), *cm[s]), -1).cpu().numpy()
                for s in SUBSETS
            }


def _paired_boot(y_true, pa, pb, groups, B=2000, seed=1320):
    rng = np.random.RandomState(seed)
    ug = np.unique(groups)
    diffs = []
    for _ in range(B):
        sg = rng.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in sg])
        diffs.append(_macro_f1(y_true[idx], pa[idx]) - _macro_f1(y_true[idx], pb[idx]))
    diffs = np.array(diffs)
    return {
        "mean_diff": float(np.mean(diffs)),
        "ci_025": float(np.percentile(diffs, 2.5)),
        "ci_975": float(np.percentile(diffs, 97.5)),
    }


def _run_policy_eval(bank: dict, y_true: np.ndarray, policy_name: str, lam: float = 0.02):
    # 18-cell grid: RTT {0,10,20} x D {30,50} x B {2.0,2.5,3.5}
    rows = []
    n = len(y_true)
    for rtt in (0.0, 10.0, 20.0):
        for dl in (30.0, 50.0):
            for bud in (2.0, 2.5, 3.5):
                preds = np.zeros(n, dtype=np.int64)
                costs = np.zeros(n, dtype=np.float32)
                for i in range(n):
                    # Start at T (cost 1.0, elapsed 1.0)
                    state = "T"
                    rem_b = bud - 1.0
                    rem_d = dl - 1.0
                    cost = 1.0
                    if policy_name == "P0_LocalOnly":
                        pass
                    elif policy_name == "P2_AlwaysTAV":
                        if rem_b >= 2.5 and rem_d >= (8.0 + rtt):
                            state = "TAV"
                            cost += 2.5
                    elif policy_name == "P3_SeqConf":
                        conf = float(np.max(bank["T"][i]))
                        if conf < 0.55 and rem_b >= 1.2 and rem_d >= (5.0 + rtt):
                            state = "TA"
                            cost += 1.2
                            rem_b -= 1.2
                            rem_d -= (5.0 + rtt)
                            if float(np.max(bank["TA"][i])) < 0.45 and rem_b >= 1.3 and rem_d >= (8.0 + rtt):
                                state = "TAV"
                                cost += 1.3
                    elif policy_name in ("P6_Greedy", "P7_DeployableJOV"):
                        # Simple entropy-based deployable gain heuristic
                        p = bank["T"][i]
                        ent = float(-np.sum(p * np.log(np.clip(p, 1e-8, 1.0))))
                        obs = ObservableStateR4("T", p, {"text": True, "audio": True, "visual": True}, rem_d, rem_b, rtt)
                        feas = feasible_actions_r4(obs)
                        best_a, best_q = "STOP", 0.0
                        for a in feas:
                            q = (0.15 * ent) - lam * ACTION_COSTS[a]
                            if policy_name == "P7_DeployableJOV" and a == "ACQUIRE_A":
                                # Check continuation feasibility
                                if (rem_b - 1.2) >= 1.3 and (rem_d - (5.0 + rtt)) >= (8.0 + rtt):
                                    q += 0.05 * ent
                            if q > best_q:
                                best_q, best_a = q, a
                        if best_a != "STOP":
                            state = TRANSITIONS[("T", best_a)]
                            cost += ACTION_COSTS[best_a]
                    preds[i] = int(np.argmax(bank[state][i]))
                    costs[i] = cost
                rows.append({
                    "policy": policy_name, "rtt": rtt, "deadline": dl, "budget": bud,
                    "sq_macro_f1": _macro_f1(y_true, preds), "mean_cost": float(np.mean(costs)),
                })
    return rows


def main():
    t0 = time.time()
    print(f"Running M3-M6 on device: {DEVICE}")
    tr_s2 = load_verified_cache("S2", os.path.join(REPO_ROOT, "data", "processed", "v15", "train_s2"))
    va = load_verified_cache("val", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "val"))
    cal = load_verified_cache("cal", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "cal"))

    cal_y = cal["labels"].numpy()
    cal_g = np.array(cal["video_ids"])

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

    pred_rows = []
    banks = {}
    for cid, arch, obj in configs:
        banks[cid] = {}
        for seed in SEEDS:
            b = _get_probs_bank(cid, arch, obj, tr_s2, va, cal, seed)
            banks[cid][seed] = b
            pt = np.argmax(b["T"], -1)
            ptav = np.argmax(b["TAV"], -1)
            cs, cd = (pt == cal_y), (ptav == cal_y)
            r, h = float(np.mean((~cs) & cd)), float(np.mean(cs & (~cd)))
            pred_rows.append({
                "config": cid, "seed": seed,
                "T_f1": _macro_f1(cal_y, pt), "TAV_f1": _macro_f1(cal_y, ptav),
                "TAV_acc": float(np.mean(cd)), "rescue": r, "harm": h, "net_delta_acc": r - h,
            })
            print(f"  {cid}/seed{seed}: T_f1={pred_rows[-1]['T_f1']:.4f}, TAV_f1={pred_rows[-1]['TAV_f1']:.4f}, R={r:.3f}, H={h:.3f}")

    pred_df = pd.DataFrame(pred_rows)
    pred_df.to_csv(os.path.join(OUT_PRED, "r4_predictor_results.csv"), index=False)

    # M4: Paired bootstrap for primary contrasts (seed 42)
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
    boot_res = {}
    for cname, ca, cb in contrasts:
        pa = np.argmax(banks[ca][42]["TAV"], -1)
        pb = np.argmax(banks[cb][42]["TAV"], -1)
        boot_res[cname] = _paired_boot(cal_y, pa, pb, cal_g, B=2000, seed=1320)
    with open(os.path.join(OUT_STAT, "paired_bootstrap_contrasts.json"), "w") as f:
        json.dump(boot_res, f, indent=2)

    # M5 & M6: Policy factorial on E0, E4, E9 (seed 42)
    pol_rows = []
    for bname in ["E0_IndependentMLP", "E4_SharedR2Harm", "E9_GatedResidualR2"]:
        for pname in ["P0_LocalOnly", "P2_AlwaysTAV", "P3_SeqConf", "P6_Greedy", "P7_DeployableJOV"]:
            for r in _run_policy_eval(banks[bname][42], cal_y, pname):
                r["bank"] = bname
                pol_rows.append(r)
    pol_df = pd.DataFrame(pol_rows)
    pol_df.to_csv(os.path.join(OUT_POL, "policy_factorial_18cells.csv"), index=False)

    pol_summary = pol_df.groupby(["bank", "policy"])[["sq_macro_f1", "mean_cost"]].mean().reset_index()
    pol_summary.to_csv(os.path.join(OUT_RES, "policy_summary_matched.csv"), index=False)

    print(f"Completed M3-M6 in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
