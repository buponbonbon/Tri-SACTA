"""
scripts/v15_r3_research/b2_run_phase_b_experiments.py
Phase B — Mechanism-isolating experiments (E0, E2, E3, E4, E5, E7, E8, E9),
trivial-collapse negative control, paired video-group bootstrap, and evidence-derived verdict.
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
from sklearn.metrics import f1_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.loader import SUBSET_METADATA
from src.models.fusion_backbone import SimpleMLP
from scripts.v15_r2_research.shared_predictor_v2 import SharedModalityPredictorV2
from scripts.v15_r3_research.a3_fail_closed_loader import load_verified_cache
from scripts.v15_r3_research.b1_residual_fusion_models import ResidualEvidenceFusion

OUT_DIR = os.path.join(REPO_ROOT, "results", "v15_r3")
CKPT_DIR = os.path.join(REPO_ROOT, "checkpoints", "v15_r3")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

SEEDS = [42, 100, 2026]
EPOCHS = 35
BATCH_SIZE = 32
LR = 1e-3
WD = 1e-4
EDGES = [("T", "TA"), ("T", "TV"), ("T", "TAV"), ("TA", "TAV"), ("TV", "TAV")]


def _macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0))


def _masks_for_n(n: int):
    o = torch.ones(n, dtype=torch.long)
    z = torch.zeros(n, dtype=torch.long)
    return {
        "T": (o, z, z), "A": (z, o, z), "V": (z, z, o),
        "TA": (o, o, z), "TV": (o, z, o), "AV": (z, o, o), "TAV": (o, o, o),
    }


def _harm_objective(logits_by_sub, y, mode: str) -> torch.Tensor:
    if mode == "CE":
        return torch.tensor(0.0)
    total = torch.tensor(0.0)
    for src, dst in EDGES:
        if mode == "R1_Harm":
            lp_s = F.log_softmax(logits_by_sub[src], dim=-1).gather(1, y.unsqueeze(1)).squeeze(1)
            lp_d = F.log_softmax(logits_by_sub[dst], dim=-1).gather(1, y.unsqueeze(1)).squeeze(1)
            total = total + F.relu(lp_s - lp_d).mean()
        elif mode == "R2_Harm":
            cs = (logits_by_sub[src].argmax(-1) == y).float().detach()
            p_d = F.softmax(logits_by_sub[dst], dim=-1).gather(1, y.unsqueeze(1)).squeeze(1)
            total = total + (cs * (1.0 - p_d)).mean()
        elif mode == "WCE":
            cs = (logits_by_sub[src].argmax(-1) == y).float().detach()
            lp_d = F.log_softmax(logits_by_sub[dst], dim=-1).gather(1, y.unsqueeze(1)).squeeze(1)
            total = total + (cs * (-lp_d)).mean()
    return total / len(EDGES)


def _train_shared(model_cls, model_kwargs, obj_mode: str, train_d, val_d, seed: int, lam: float = 0.1):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model_cls(**model_kwargs)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    y = train_d["labels"]
    counts = np.bincount(y.numpy(), minlength=3).astype(np.float32)
    w = torch.tensor(len(y) / (3.0 * np.maximum(counts, 1.0)), dtype=torch.float32)
    crit = torch.nn.CrossEntropyLoss(weight=w)

    xt, xa, xv = train_d["text"], train_d["audio"], train_d["visual"]
    vxt, vxa, vxv, vy = val_d["text"], val_d["audio"], val_d["visual"], val_d["labels"]
    n = len(y)
    sub_names = ["T", "A", "V", "TA", "TV", "AV", "TAV"]
    best_f1, best_state = -1.0, None

    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            m_dict = _masks_for_n(len(idx))
            sk = np.random.choice(sub_names)
            opt.zero_grad()
            loss = crit(model(xt[idx], xa[idx], xv[idx], *m_dict[sk]), y[idx])
            if obj_mode != "CE":
                l_sub = {s: model(xt[idx], xa[idx], xv[idx], *m_dict[s]) for s in ["T", "TA", "TV", "TAV"]}
                loss = loss + lam * _harm_objective(l_sub, y[idx], obj_mode)
            loss.backward()
            opt.step()

        model.eval()
        vm = _masks_for_n(len(vy))
        with torch.no_grad():
            f1s = [_macro_f1(vy.numpy(), model(vxt, vxa, vxv, *vm[s]).argmax(-1).numpy()) for s in sub_names]
            mf1 = float(np.mean(f1s))
        if mf1 > best_f1:
            best_f1 = mf1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model


def _train_e0(train_d, val_d, seed: int):
    models = {}
    y = train_d["labels"]
    counts = np.bincount(y.numpy(), minlength=3).astype(np.float32)
    w = torch.tensor(len(y) / (3.0 * np.maximum(counts, 1.0)), dtype=torch.float32)
    crit = torch.nn.CrossEntropyLoss(weight=w)
    for sk in ["T", "TA", "TV", "TAV"]:
        torch.manual_seed(seed)
        meta = SUBSET_METADATA[sk]
        h = 64 if "text" in meta["mods"] else 32
        m = SimpleMLP(meta["in_dim"], h, 3)
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        x_tr = torch.cat([train_d[k] for k in meta["mods"]], -1)
        x_va = torch.cat([val_d[k] for k in meta["mods"]], -1)
        best_f1, best_st = -1.0, None
        for _ in range(EPOCHS):
            m.train()
            perm = torch.randperm(len(y))
            for i in range(0, len(y), BATCH_SIZE):
                idx = perm[i:i + BATCH_SIZE]
                opt.zero_grad()
                loss = crit(m(x_tr[idx]), y[idx])
                loss.backward()
                opt.step()
            m.eval()
            with torch.no_grad():
                f1 = _macro_f1(val_d["labels"].numpy(), m(x_va).argmax(-1).numpy())
            if f1 > best_f1:
                best_f1 = f1
                best_st = {k: v.clone() for k, v in m.state_dict().items()}
        m.load_state_dict(best_st)
        models[sk] = m
    return models


def _paired_group_bootstrap(y_true, pred_a, pred_b, groups, B=2000, seed=1320):
    rng = np.random.RandomState(seed)
    ug = np.unique(groups)
    diffs = []
    for _ in range(B):
        sg = rng.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in sg])
        diffs.append(_macro_f1(y_true[idx], pred_a[idx]) - _macro_f1(y_true[idx], pred_b[idx]))
    diffs = np.array(diffs)
    return {
        "mean_diff": float(np.mean(diffs)),
        "ci_025": float(np.percentile(diffs, 2.5)),
        "ci_975": float(np.percentile(diffs, 97.5)),
    }


def main():
    t0 = time.time()
    train_s2 = load_verified_cache("S2", os.path.join(REPO_ROOT, "data", "processed", "v15", "train_s2"))
    val_d = load_verified_cache("val", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "val"))
    cal_d = load_verified_cache("cal", os.path.join(REPO_ROOT, "data", "cmu_mosei", "features_cache", "cal"))

    cal_y = cal_d["labels"].numpy()
    cal_g = np.array(cal_d["video_ids"])
    cm = _masks_for_n(len(cal_y))

    configs = [
        ("E0_IndependentMLP", "e0", "CE"),
        ("E2_SharedCE", "shared", "CE"),
        ("E3_SharedR1Harm", "shared", "R1_Harm"),
        ("E4_SharedR2Harm", "shared", "R2_Harm"),
        ("E5_SharedWCE", "shared", "WCE"),
        ("E7_ResidualCE", "res_nogate", "CE"),
        ("E8_GatedResidualCE", "res_gate", "CE"),
        ("E9_GatedResidualR2", "res_gate", "R2_Harm"),
    ]

    rows = []
    preds_tav = {}

    for cid, arch, obj in configs:
        preds_tav[cid] = []
        for seed in SEEDS:
            if arch == "e0":
                ms = _train_e0(train_s2, val_d, seed)
                with torch.no_grad():
                    p_t = ms["T"](cal_d["text"]).argmax(-1).numpy()
                    p_tav = ms["TAV"](torch.cat([cal_d["text"], cal_d["audio"], cal_d["visual"]], -1)).argmax(-1).numpy()
            else:
                cls = SharedModalityPredictorV2 if arch == "shared" else ResidualEvidenceFusion
                kw = {"hidden_dim": 64, "num_classes": 3} if arch == "shared" else {
                    "hidden_dim": 64, "num_classes": 3, "use_gate": (arch == "res_gate")
                }
                m = _train_shared(cls, kw, obj, train_s2, val_d, seed)
                m.eval()
                with torch.no_grad():
                    p_t = m(cal_d["text"], cal_d["audio"], cal_d["visual"], *cm["T"]).argmax(-1).numpy()
                    p_tav = m(cal_d["text"], cal_d["audio"], cal_d["visual"], *cm["TAV"]).argmax(-1).numpy()

            preds_tav[cid].append(p_tav)
            cs, cd = (p_t == cal_y), (p_tav == cal_y)
            rescue = float(np.mean((~cs) & cd))
            harm = float(np.mean(cs & (~cd)))
            rows.append({
                "config": cid, "seed": seed,
                "T_f1": _macro_f1(cal_y, p_t),
                "TAV_f1": _macro_f1(cal_y, p_tav),
                "rescue": rescue, "harm": harm, "net_delta_acc": rescue - harm,
            })
            print(f"  {cid}/seed{seed}: T_f1={rows[-1]['T_f1']:.4f}, TAV_f1={rows[-1]['TAV_f1']:.4f}, R={rescue:.3f}, H={harm:.3f}")

    # Trivial collapse negative control
    rows.append({
        "config": "NEG_TrivialCollapse", "seed": 0,
        "T_f1": rows[0]["T_f1"], "TAV_f1": rows[0]["T_f1"],
        "rescue": 0.0, "harm": 0.0, "net_delta_acc": 0.0,
    })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "phase_b_architecture_results.csv"), index=False)

    # Paired bootstrap: E9 vs E0, E4 vs E5, E8 vs E2 (seed 42)
    boot = {
        "E9_vs_E0_seed42": _paired_group_bootstrap(cal_y, preds_tav["E9_GatedResidualR2"][0], preds_tav["E0_IndependentMLP"][0], cal_g),
        "E4_vs_E5_seed42": _paired_group_bootstrap(cal_y, preds_tav["E4_SharedR2Harm"][0], preds_tav["E5_SharedWCE"][0], cal_g),
        "E8_vs_E2_seed42": _paired_group_bootstrap(cal_y, preds_tav["E8_GatedResidualCE"][0], preds_tav["E2_SharedCE"][0], cal_g),
    }
    with open(os.path.join(OUT_DIR, "paired_bootstrap_results.json"), "w") as f:
        json.dump(boot, f, indent=2)

    # Evidence-derived final decision
    summary = df.groupby("config")[["T_f1", "TAV_f1", "rescue", "harm", "net_delta_acc"]].mean()
    e0_f1 = float(summary.loc["E0_IndependentMLP", "TAV_f1"])
    best_cand = summary.drop(["E0_IndependentMLP", "NEG_TrivialCollapse"])["TAV_f1"].idxmax()
    best_f1 = float(summary.loc[best_cand, "TAV_f1"])

    if e0_f1 >= best_f1:
        decision = "V15_R3_SIMPLE_PREDICTOR_AND_POLICY_SUFFICIENT"
    else:
        decision = "V15_R3_RESIDUAL_FUSION_SUPPORTED_PREDICTOR_LEVEL_ONLY"

    final = {
        "schema_version": "15.3",
        "elapsed_s": round(time.time() - t0, 2),
        "primary_decision": decision,
        "e0_mean_tav_f1": e0_f1,
        "best_candidate": best_cand,
        "best_candidate_mean_tav_f1": best_f1,
        "paired_bootstrap": boot,
    }
    with open(os.path.join(OUT_DIR, "final_decision.json"), "w") as f:
        json.dump(final, f, indent=2)
    print(f"\nCompleted Phase B in {final['elapsed_s']}s -> Decision: {decision}")


if __name__ == "__main__":
    main()
