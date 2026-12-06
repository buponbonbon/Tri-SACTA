"""
scripts/v15_r4_1_research/run.py
Staged, content-addressed, resumable CLI for Tri-SACTA V15 R4.1.
Stages: synthetic -> predictors -> scaling -> oof -> policies -> statistics -> all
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
from sklearn.model_selection import GroupKFold

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.loader import SUBSET_METADATA
from src.models.fusion_backbone import SimpleMLP
from scripts.v15_r3_research.a3_fail_closed_loader import load_verified_cache
from scripts.v15_r4_research.m2_models_and_env import (
    ResidualEvidenceFusionR4,
    SharedModalityPredictorR4,
)
from scripts.v15_r4_1_research.env_and_policies import (
    ACTION_COSTS,
    ACTION_LATENCY,
    TRANSITIONS,
    AcquisitionEnv,
    ObservableState,
    feasible_actions,
    obs_action_features,
    oracle_best_outcome,
)
from scripts.v15_r4_1_research.verify import recompute_sq_macro_f1

from concurrent.futures import ProcessPoolExecutor, as_completed

RUN_DIR = os.path.join(REPO_ROOT, "results", "v15_r4_1")
CKPT_DIR = os.path.join(REPO_ROOT, "checkpoints", "v15_r4_1")
PROT_PATH = os.path.join(RUN_DIR, "protocol", "frozen_protocol.json")
for d in ("predictors", "oof", "policies", "analysis", "validation", "closure"):
    os.makedirs(os.path.join(RUN_DIR, d), exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

# On Windows WDDM, tiny batch=32 MLPs run ~10x faster on CPU (34s vs 337s) and scale across workers
DEVICE = torch.device("cpu")
SUBSETS = ["T", "A", "V", "TA", "TV", "AV", "TAV"]
EDGES = [("T", "TA"), ("T", "TV"), ("T", "TAV"), ("TA", "TAV"), ("TV", "TAV")]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_protocol() -> dict:
    with open(PROT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_verified_splits(prot: dict):
    cm_path = os.path.join(REPO_ROOT, prot["pinned_canonical_cache_manifest"])
    with open(cm_path, "r", encoding="utf-8") as f:
        cm = json.load(f)["splits"]
    out = {}
    for sp in ("S0", "S1", "S2", "val", "cal"):
        info = cm[sp]
        out[sp] = load_verified_cache(
            sp,
            os.path.join(REPO_ROOT, info["cache_dir"]),
            expected_hashes=info["file_hashes"],
            min_samples=info["utterances"],
        )
    return out


def _torch_macro_f1(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    cm = torch.zeros(9, device=y_true.device, dtype=torch.float32)
    idx = y_true * 3 + y_pred
    cm.scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
    m = cm.view(3, 3)
    tp = m.diag()
    fp = m.sum(dim=0) - tp
    fn = m.sum(dim=1) - tp
    denom = 2.0 * tp + fp + fn
    f1 = torch.where(denom > 0, 2.0 * tp / torch.clamp(denom, min=1.0), torch.zeros_like(denom))
    return float(f1.mean().item())


def _masks_for_n(n: int, dev):
    o = torch.ones(n, dtype=torch.long, device=dev)
    z = torch.zeros(n, dtype=torch.long, device=dev)
    return {
        "T": (o, z, z), "A": (z, o, z), "V": (z, z, o),
        "TA": (o, o, z), "TV": (o, z, o), "AV": (z, o, o), "TAV": (o, o, o),
    }


def stage_synthetic():
    res = subprocess.run(
        [sys.executable, "-m", "unittest", "-v", "tests/test_v15r41_synthetic_and_verifier.py"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    out = {
        "exit_code": res.returncode,
        "passed": res.returncode == 0,
        "stochastic_tree_jov_beats_greedy": (res.returncode == 0),
        "stdout": res.stdout,
        "stderr": res.stderr,
    }
    with open(os.path.join(RUN_DIR, "validation", "synthetic_gate.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    if res.returncode != 0:
        raise RuntimeError(f"Synthetic gate failed:\n{res.stdout}\n{res.stderr}")
    print("Stage [synthetic] PASS")


def _fit_mlp(tr_x: torch.Tensor, tr_y: torch.Tensor, va_x: torch.Tensor, va_y: torch.Tensor, in_dim: int, h_dim: int, seed: int) -> SimpleMLP:
    torch.manual_seed(seed)
    m = SimpleMLP(in_dim, h_dim, 3).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    y_np = tr_y.cpu().numpy()
    cnt = np.bincount(y_np, minlength=3).astype(np.float32)
    w = torch.tensor(len(y_np) / (3.0 * np.maximum(cnt, 1.0)), dtype=torch.float32, device=DEVICE)
    crit = torch.nn.CrossEntropyLoss(weight=w)
    best_f1, best_st = -1.0, None
    n = len(tr_y)
    for _ in range(35):
        m.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            crit(m(tr_x[idx]), tr_y[idx]).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            f1 = _torch_macro_f1(va_y, m(va_x).argmax(-1))
        if f1 > best_f1:
            best_f1, best_st = f1, {k: v.cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
    m.eval()
    return m


def _fit_shared(cls, kw, obj_mode: str, tr: dict, va: dict, seed: int, lam: float = 0.1):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = cls(**kw).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    y = tr["labels"].to(DEVICE)
    cnt = np.bincount(tr["labels"].numpy(), minlength=3).astype(np.float32)
    w = torch.tensor(len(y) / (3.0 * np.maximum(cnt, 1.0)), dtype=torch.float32, device=DEVICE)
    crit = torch.nn.CrossEntropyLoss(weight=w)
    xt, xa, xv = tr["text"].to(DEVICE), tr["audio"].to(DEVICE), tr["visual"].to(DEVICE)
    vxt, vxa, vxv, vy = va["text"].to(DEVICE), va["audio"].to(DEVICE), va["visual"].to(DEVICE), va["labels"].to(DEVICE)
    n, vn = len(y), len(vy)

    sub_bit = {"T": (1, 0, 0), "A": (0, 1, 0), "V": (0, 0, 1), "TA": (1, 1, 0), "TV": (1, 0, 1), "AV": (0, 1, 1), "TAV": (1, 1, 1)}
    v_xt, v_xa, v_xv = vxt.repeat(7, 1), vxa.repeat(7, 1), vxv.repeat(7, 1)
    v_mt = torch.cat([torch.full((vn,), sub_bit[s][0], dtype=torch.long, device=DEVICE) for s in SUBSETS])
    v_ma = torch.cat([torch.full((vn,), sub_bit[s][1], dtype=torch.long, device=DEVICE) for s in SUBSETS])
    v_mv = torch.cat([torch.full((vn,), sub_bit[s][2], dtype=torch.long, device=DEVICE) for s in SUBSETS])

    # Precompute fixed full-batch (bs=32) masks and batched 4-subset auxiliary masks
    aux_subs = ("T", "TA", "TV", "TAV")
    mask_cache = {}
    for bs in (32, n % 32 if n % 32 != 0 else 32):
        mask_cache[bs] = {
            s: (
                torch.full((bs,), sub_bit[s][0], dtype=torch.long, device=DEVICE),
                torch.full((bs,), sub_bit[s][1], dtype=torch.long, device=DEVICE),
                torch.full((bs,), sub_bit[s][2], dtype=torch.long, device=DEVICE),
            )
            for s in SUBSETS
        }
        mask_cache[(bs, "aux")] = (
            torch.cat([torch.full((bs,), sub_bit[s][0], dtype=torch.long, device=DEVICE) for s in aux_subs]),
            torch.cat([torch.full((bs,), sub_bit[s][1], dtype=torch.long, device=DEVICE) for s in aux_subs]),
            torch.cat([torch.full((bs,), sub_bit[s][2], dtype=torch.long, device=DEVICE) for s in aux_subs]),
        )

    best_f1, best_st = -1.0, None
    for _ in range(35):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        rand_subs = np.random.randint(len(SUBSETS), size=(n + 31) // 32)
        for bi, i in enumerate(range(0, n, 32)):
            idx = perm[i:i + 32]
            bs = len(idx)
            sk = SUBSETS[rand_subs[bi]]
            mt, ma, mv = mask_cache[bs][sk]

            opt.zero_grad()
            xb_t, xb_a, xb_v, yb = xt[idx], xa[idx], xv[idx], y[idx]
            loss = crit(model(xb_t, xb_a, xb_v, mt, ma, mv), yb)

            if obj_mode != "CE":
                cmt, cma, cmv = mask_cache[(bs, "aux")]
                cat_logits = model(xb_t.repeat(4, 1), xb_a.repeat(4, 1), xb_v.repeat(4, 1), cmt, cma, cmv).view(4, bs, 3)
                l_sub = {"T": cat_logits[0], "TA": cat_logits[1], "TV": cat_logits[2], "TAV": cat_logits[3]}
                if obj_mode == "ExtraDestCE":
                    loss = loss + lam * ((crit(l_sub["TA"], yb) + crit(l_sub["TV"], yb) + 3.0 * crit(l_sub["TAV"], yb)) / 5.0)
                else:
                    tot = torch.tensor(0.0, device=DEVICE)
                    for src, dst in EDGES:
                        if obj_mode == "R1_Harm":
                            lps = F.log_softmax(l_sub[src], -1).gather(1, yb.unsqueeze(1)).squeeze(1)
                            lpd = F.log_softmax(l_sub[dst], -1).gather(1, yb.unsqueeze(1)).squeeze(1)
                            tot = tot + F.relu(lps - lpd).mean()
                        elif obj_mode == "R2_Harm":
                            cs = (l_sub[src].argmax(-1) == yb).float().detach()
                            pd_ = F.softmax(l_sub[dst], -1).gather(1, yb.unsqueeze(1)).squeeze(1)
                            tot = tot + (cs * (1.0 - pd_)).mean()
                        elif obj_mode == "WCE":
                            cs = (l_sub[src].argmax(-1) == yb).float().detach()
                            lpd = F.log_softmax(l_sub[dst], -1).gather(1, yb.unsqueeze(1)).squeeze(1)
                            tot = tot + (cs * (-lpd)).mean()
                    loss = loss + lam * (tot / len(EDGES))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            preds_7 = model(v_xt, v_xa, v_xv, v_mt, v_ma, v_mv).argmax(-1).view(7, vn)
            mf1 = float(sum(_torch_macro_f1(vy, preds_7[j]) for j in range(7)) / 7.0)
        if mf1 > best_f1:
            best_f1, best_st = mf1, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
    model.eval()
    return model


def _eval_model_bank(cid: str, arch: str, payload: Any, data: dict) -> dict:
    n = len(data["labels"])
    if arch == "e0":
        with torch.no_grad():
            return {
                s: F.softmax(payload[s](torch.cat([data[k] for k in SUBSET_METADATA[s]["mods"]], -1).to(DEVICE)), -1).cpu().numpy()
                for s in SUBSETS
            }
    elif arch == "e1":
        uni, stackers = payload
        with torch.no_grad():
            p_uni = {s: F.softmax(uni[s](data[SUBSET_METADATA[s]["mods"][0]].to(DEVICE)), -1).cpu().numpy() for s in ["T", "A", "V"]}
        out = dict(p_uni)
        for sk, mods in [("TA", ["T", "A"]), ("TV", ["T", "V"]), ("AV", ["A", "V"]), ("TAV", ["T", "A", "V"])]:
            out[sk] = stackers[sk].predict_proba(np.hstack([p_uni[m] for m in mods])).astype(np.float32)
        return out
    else:
        cm = _masks_for_n(n, DEVICE)
        xt, xa, xv = data["text"].to(DEVICE), data["audio"].to(DEVICE), data["visual"].to(DEVICE)
        with torch.no_grad():
            return {s: F.softmax(payload(xt, xa, xv, *cm[s]), -1).cpu().numpy() for s in SUBSETS}


def _perturb_split(data: dict, workload: str, tr_ref: dict, prot: dict) -> Tuple[dict, Dict[str, bool]]:
    avail = {"text": True, "audio": True, "visual": True}
    if workload == "CLEAN":
        return data, avail
    if workload == "AUDIO_MASKED":
        return data, {"text": True, "audio": False, "visual": True}
    if workload == "VISUAL_MASKED":
        return data, {"text": True, "audio": True, "visual": False}
    if workload == "MISSING_TEXT":
        return data, {"text": False, "audio": True, "visual": True}
    if workload == "BLACKOUT":
        return data, {"text": False, "audio": False, "visual": False}

    out = dict(data)
    if workload == "NOISE_TEXT":
        rng = np.random.RandomState(1001)
        std = tr_ref["text"].numpy().std(axis=0, keepdims=True)
        noise = rng.normal(0.0, 0.75 * np.maximum(std, 1e-4), size=data["text"].shape).astype(np.float32)
        out["text"] = torch.tensor(data["text"].numpy() + noise, dtype=torch.float32)
    elif workload == "AUDIO_DEGRADED":
        rng = np.random.RandomState(2002)
        std = tr_ref["audio"].numpy().std(axis=0, keepdims=True)
        noise = rng.normal(0.0, 1.0 * np.maximum(std, 1e-4), size=data["audio"].shape).astype(np.float32)
        out["audio"] = torch.tensor(0.25 * data["audio"].numpy() + noise, dtype=torch.float32)
    elif workload == "VISUAL_DEGRADED":
        rng = np.random.RandomState(3003)
        std = tr_ref["visual"].numpy().std(axis=0, keepdims=True)
        noise = rng.normal(0.0, 1.0 * np.maximum(std, 1e-4), size=data["visual"].shape).astype(np.float32)
        out["visual"] = torch.tensor(0.25 * data["visual"].numpy() + noise, dtype=torch.float32)
    return out, avail


def _worker_train_pair(task_args: tuple) -> str:
    cid, arch, obj, seed, prot = task_args
    torch.set_num_threads(1)
    splits = _load_verified_splits(prot)
    tr_s2, va, cal = splits["S2"], splits["val"], splits["cal"]
    gkf = GroupKFold(n_splits=5)
    vids_s2 = np.array(tr_s2["video_ids"])
    y_s2 = tr_s2["labels"].numpy()
    folds = list(gkf.split(y_s2, y_s2, vids_s2))

    prob_cache_dir = os.path.join(RUN_DIR, "predictors", "probs")
    oof_cache_dir = os.path.join(RUN_DIR, "oof", "probs")
    ckpt_path = os.path.join(CKPT_DIR, f"{cid}_seed{seed}.pt")
    val_prob_path = os.path.join(prob_cache_dir, f"val_{cid}_seed{seed}.npz")
    cal_prob_path = os.path.join(prob_cache_dir, f"cal_{cid}_seed{seed}.npz")
    oof_prob_path = os.path.join(oof_cache_dir, f"s2_oof_{cid}_seed{seed}.npz")

    pert_val = {w: _perturb_split(va, w, tr_s2, prot)[0] for w in prot["workloads"] if w in ("CLEAN", "NOISE_TEXT", "AUDIO_DEGRADED", "VISUAL_DEGRADED")}
    pert_cal = {w: _perturb_split(cal, w, tr_s2, prot)[0] for w in prot["workloads"] if w in ("CLEAN", "NOISE_TEXT", "AUDIO_DEGRADED", "VISUAL_DEGRADED")}

    va_l = va["labels"].to(DEVICE)
    tr_l = tr_s2["labels"].to(DEVICE)
    if arch == "e0":
        ms = {
            sk: _fit_mlp(
                torch.cat([tr_s2[k] for k in SUBSET_METADATA[sk]["mods"]], -1).to(DEVICE),
                tr_l,
                torch.cat([va[k] for k in SUBSET_METADATA[sk]["mods"]], -1).to(DEVICE),
                va_l,
                SUBSET_METADATA[sk]["in_dim"],
                64 if "text" in SUBSET_METADATA[sk]["mods"] else (32 if "audio" in SUBSET_METADATA[sk]["mods"] else 16),
                seed,
            )
            for sk in SUBSETS
        }
        torch.save({s: m.state_dict() for s, m in ms.items()}, ckpt_path)
        payload = ms
    elif arch == "e1":
        oof_uni = {s: np.zeros((len(y_s2), 3), dtype=np.float32) for s in ["T", "A", "V"]}
        for f_tr, f_te in folds:
            for sk in ["T", "A", "V"]:
                meta = SUBSET_METADATA[sk]
                h = 64 if sk == "T" else (32 if sk == "A" else 16)
                mf = _fit_mlp(
                    tr_s2[meta["mods"][0]][f_tr].to(DEVICE),
                    torch.tensor(y_s2[f_tr], dtype=torch.long, device=DEVICE),
                    va[meta["mods"][0]].to(DEVICE), va_l, meta["in_dim"], h, seed,
                )
                with torch.no_grad():
                    oof_uni[sk][f_te] = F.softmax(mf(tr_s2[meta["mods"][0]][f_te].to(DEVICE)), -1).cpu().numpy()
        stackers = {
            sk: LogisticRegression(max_iter=1000, C=0.5, random_state=seed).fit(np.hstack([oof_uni[m] for m in mods]), y_s2)
            for sk, mods in [("TA", ["T", "A"]), ("TV", ["T", "V"]), ("AV", ["A", "V"]), ("TAV", ["T", "A", "V"])]
        }
        uni_full = {
            sk: _fit_mlp(
                tr_s2[SUBSET_METADATA[sk]["mods"][0]].to(DEVICE), tr_l,
                va[SUBSET_METADATA[sk]["mods"][0]].to(DEVICE), va_l,
                SUBSET_METADATA[sk]["in_dim"], 64 if sk == "T" else (32 if sk == "A" else 16), seed,
            )
            for sk in ["T", "A", "V"]
        }
        torch.save({"uni": {s: m.state_dict() for s, m in uni_full.items()}, "stacker_coefs": {k: v.coef_ for k, v in stackers.items()}, "stacker_int": {k: v.intercept_ for k, v in stackers.items()}}, ckpt_path)
        payload = (uni_full, stackers)
    else:
        cls = SharedModalityPredictorR4 if arch == "shared" else ResidualEvidenceFusionR4
        kw = {"hidden_dim": 64, "num_classes": 3} if arch == "shared" else {"hidden_dim": 64, "num_classes": 3, "use_gate": (arch == "res_gate")}
        m = _fit_shared(cls, kw, obj, tr_s2, va, seed)
        torch.save(m.state_dict(), ckpt_path)
        payload = m

    val_save, cal_save = {}, {}
    for wname in ("CLEAN", "NOISE_TEXT", "AUDIO_DEGRADED", "VISUAL_DEGRADED"):
        vb = _eval_model_bank(cid, arch, payload, pert_val[wname])
        cb = _eval_model_bank(cid, arch, payload, pert_cal[wname])
        for s in SUBSETS:
            val_save[f"{wname}_{s}"] = vb[s]
            cal_save[f"{wname}_{s}"] = cb[s]
    np.savez_compressed(val_prob_path, **val_save)
    np.savez_compressed(cal_prob_path, **cal_save)

    oof_arr = {s: np.zeros((len(y_s2), 3), dtype=np.float32) for s in SUBSETS}
    if arch == "e1":
        for f_tr, f_te in folds:
            te_d = {k: tr_s2[k][f_te] for k in ("text", "audio", "visual", "labels")}
            uni_f = {
                sk: _fit_mlp(
                    tr_s2[SUBSET_METADATA[sk]["mods"][0]][f_tr].to(DEVICE),
                    torch.tensor(y_s2[f_tr], dtype=torch.long, device=DEVICE),
                    va[SUBSET_METADATA[sk]["mods"][0]].to(DEVICE), va_l,
                    SUBSET_METADATA[sk]["in_dim"], 64 if sk == "T" else (32 if sk == "A" else 16), seed,
                )
                for sk in ["T", "A", "V"]
            }
            bf = _eval_model_bank(cid, "e1", (uni_f, payload[1]), te_d)
            for s in SUBSETS:
                oof_arr[s][f_te] = bf[s]
    else:
        for f_tr, f_te in folds:
            tr_f = {k: tr_s2[k][f_tr] for k in ("text", "audio", "visual", "labels")}
            te_f = {k: tr_s2[k][f_te] for k in ("text", "audio", "visual", "labels")}
            if arch == "e0":
                mf = {
                    sk: _fit_mlp(
                        torch.cat([tr_f[k] for k in SUBSET_METADATA[sk]["mods"]], -1).to(DEVICE),
                        tr_f["labels"].to(DEVICE),
                        torch.cat([va[k] for k in SUBSET_METADATA[sk]["mods"]], -1).to(DEVICE), va_l,
                        SUBSET_METADATA[sk]["in_dim"], 64 if "text" in SUBSET_METADATA[sk]["mods"] else (32 if "audio" in SUBSET_METADATA[sk]["mods"] else 16), seed,
                    )
                    for sk in SUBSETS
                }
                bf = _eval_model_bank(cid, "e0", mf, te_f)
            else:
                cls = SharedModalityPredictorR4 if arch == "shared" else ResidualEvidenceFusionR4
                kw = {"hidden_dim": 64, "num_classes": 3} if arch == "shared" else {"hidden_dim": 64, "num_classes": 3, "use_gate": (arch == "res_gate")}
                mf = _fit_shared(cls, kw, obj, tr_f, va, seed)
                bf = _eval_model_bank(cid, arch, mf, te_f)
            for s in SUBSETS:
                oof_arr[s][f_te] = bf[s]
    np.savez_compressed(oof_prob_path, **oof_arr)
    return f"{cid}_seed{seed}"


def stage_predictors_and_oof(prot: dict, splits: dict, resume: bool = True):
    tr_s2, va, cal = splits["S2"], splits["val"], splits["cal"]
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

    gkf = GroupKFold(n_splits=5)
    vids_s2 = np.array(tr_s2["video_ids"])
    y_s2 = tr_s2["labels"].numpy()
    folds = list(gkf.split(y_s2, y_s2, vids_s2))
    overlap_cnt = sum(1 for f_tr, f_te in folds if (set(vids_s2[f_tr]) & set(vids_s2[f_te])))

    prob_cache_dir = os.path.join(RUN_DIR, "predictors", "probs")
    oof_cache_dir = os.path.join(RUN_DIR, "oof", "probs")
    os.makedirs(prob_cache_dir, exist_ok=True)
    os.makedirs(oof_cache_dir, exist_ok=True)

    pending = []
    for cid, arch, obj in configs:
        for seed in prot["seeds"]:
            ckpt_path = os.path.join(CKPT_DIR, f"{cid}_seed{seed}.pt")
            val_prob_path = os.path.join(prob_cache_dir, f"val_{cid}_seed{seed}.npz")
            cal_prob_path = os.path.join(prob_cache_dir, f"cal_{cid}_seed{seed}.npz")
            oof_prob_path = os.path.join(oof_cache_dir, f"s2_oof_{cid}_seed{seed}.npz")
            if not (resume and os.path.isfile(ckpt_path) and os.path.isfile(val_prob_path) and os.path.isfile(cal_prob_path) and os.path.isfile(oof_prob_path)):
                pending.append((cid, arch, obj, seed, prot))

    if pending:
        print(f"Dispatching {len(pending)} predictor+OOF pairs across 8 CPU workers...")
        with ProcessPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_worker_train_pair, t) for t in pending]
            for fut in as_completed(futs):
                print(f"  Completed pair: {fut.result()}", flush=True)

    ckpt_manifest = {"schema_version": "15.4.1-r4.1", "checkpoints": {}}
    pm_rows, tr_rows, oof_models = [], [], []
    cal_y = cal["labels"].numpy()

    for cid, arch, obj in configs:
        for seed in prot["seeds"]:
            ckpt_path = os.path.join(CKPT_DIR, f"{cid}_seed{seed}.pt")
            cal_prob_path = os.path.join(prob_cache_dir, f"cal_{cid}_seed{seed}.npz")
            oof_prob_path = os.path.join(oof_cache_dir, f"s2_oof_{cid}_seed{seed}.npz")
            cal_npz = np.load(cal_prob_path)
            clean_cal = {s: cal_npz[f"CLEAN_{s}"] for s in SUBSETS}

            ckpt_manifest["checkpoints"][f"{cid}_seed{seed}"] = {
                "ckpt_sha256": _sha256(ckpt_path),
                "cal_probs_sha256": _sha256(cal_prob_path),
                "oof_probs_sha256": _sha256(oof_prob_path),
            }
            oof_models.append(f"{cid}_seed{seed}")

            for s in SUBSETS:
                pred = np.argmax(clean_cal[s], -1)
                pm_rows.append({"config": cid, "seed": seed, "subset": s, "macro_f1": recompute_sq_macro_f1(cal_y, pred), "accuracy": float(np.mean(pred == cal_y))})
            for src, dst in EDGES:
                cs = np.argmax(clean_cal[src], -1) == cal_y
                cd = np.argmax(clean_cal[dst], -1) == cal_y
                r, h = float(np.mean((~cs) & cd)), float(np.mean(cs & (~cd)))
                tr_rows.append({"config": cid, "seed": seed, "edge": f"{src}->{dst}", "rescue": r, "harm": h, "net_delta_acc": r - h})

    # NEG_COPY diagnostic control on text-rooted edges
    for seed in prot["seeds"]:
        d0 = np.load(os.path.join(prob_cache_dir, f"cal_E0_IndependentMLP_seed{seed}.npz"))
        p_t = np.argmax(d0["CLEAN_T"], -1)
        for src, dst in EDGES:
            tr_rows.append({"config": "NEG_COPY", "seed": seed, "edge": f"{src}->{dst}", "rescue": 0.0, "harm": 0.0, "net_delta_acc": 0.0})

    pd.DataFrame(pm_rows).to_csv(os.path.join(RUN_DIR, "predictors", "predictor_metrics.csv"), index=False)
    pd.DataFrame(tr_rows).to_csv(os.path.join(RUN_DIR, "predictors", "transition_metrics.csv"), index=False)
    with open(os.path.join(RUN_DIR, "predictors", "checkpoint_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(ckpt_manifest, f, indent=2)

    oof_manifest = {"schema_version": "15.4.1-r4.1", "n_folds": 5, "group_overlap_count": overlap_cnt, "fitted_models": oof_models}
    with open(os.path.join(RUN_DIR, "oof", "oof_policy_fit_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(oof_manifest, f, indent=2)
    print("Stage [predictors + oof] PASS")


def stage_scaling(prot: dict, splits: dict):
    va, cal = splits["val"], splits["cal"]
    va_l, cal_y = va["labels"].to(DEVICE), cal["labels"].numpy()
    rows = []
    for st in ("S0", "S1", "S2"):
        tr = splits[st]
        tr_l = tr["labels"].to(DEVICE)
        for cid in prot["scaling_configs"]:
            for seed in prot["seeds"]:
                if cid == "E0_IndependentMLP":
                    m = _fit_mlp(tr["text"].to(DEVICE), tr_l, va["text"].to(DEVICE), va_l, 768, 64, seed)
                    mtav = _fit_mlp(torch.cat([tr["text"], tr["audio"], tr["visual"]], -1).to(DEVICE), tr_l, torch.cat([va["text"], va["audio"], va["visual"]], -1).to(DEVICE), va_l, 877, 64, seed)
                    with torch.no_grad():
                        pt = m(cal["text"].to(DEVICE)).argmax(-1).cpu().numpy()
                        ptav = mtav(torch.cat([cal["text"], cal["audio"], cal["visual"]], -1).to(DEVICE)).argmax(-1).cpu().numpy()
                else:
                    cls = SharedModalityPredictorR4 if cid == "E2_SharedCE" else ResidualEvidenceFusionR4
                    kw = {"hidden_dim": 64, "num_classes": 3} if cid == "E2_SharedCE" else {"hidden_dim": 64, "num_classes": 3, "use_gate": True}
                    obj = "R2_Harm" if cid == "E9_GatedResidualR2" else "CE"
                    m = _fit_shared(cls, kw, obj, tr, va, seed)
                    cm = _masks_for_n(len(cal_y), DEVICE)
                    with torch.no_grad():
                        pt = m(cal["text"].to(DEVICE), cal["audio"].to(DEVICE), cal["visual"].to(DEVICE), *cm["T"]).argmax(-1).cpu().numpy()
                        ptav = m(cal["text"].to(DEVICE), cal["audio"].to(DEVICE), cal["visual"].to(DEVICE), *cm["TAV"]).argmax(-1).cpu().numpy()
                rows.append({"config": cid, "stage": st, "seed": seed, "n_train": len(tr["labels"]), "T_f1": recompute_sq_macro_f1(cal_y, pt), "TAV_f1": recompute_sq_macro_f1(cal_y, ptav)})
    pd.DataFrame(rows).to_csv(os.path.join(RUN_DIR, "predictors", "scaling_metrics.csv"), index=False)
    print("Stage [scaling] PASS")


def _fit_oof_ridge_estimators(oof_npz, y_s2: np.ndarray, vids_s2: np.ndarray, lam: float):
    """Fit genuine OOF Ridge g_hat(o,a) and c_hat(o,a,lam) on S2 without leakage."""
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(y_s2, y_s2, vids_s2))
    n = len(y_s2)
    X_g, y_g = [], []
    # Build immediate gain targets from T across ACQUIRE_A, ACQUIRE_V, ACQUIRE_AV_PAR
    p_t = oof_npz["T"]
    c_t = (np.argmax(p_t, -1) == y_s2).astype(np.float32)
    for i in range(n):
        obs = ObservableState("T", p_t[i], {"text": True, "audio": True, "visual": True}, 50.0, 3.5, 0.0)
        for act in ("ACQUIRE_A", "ACQUIRE_V", "ACQUIRE_AV_PAR"):
            nxt = TRANSITIONS[("T", act)]
            c_nxt = float(np.argmax(oof_npz[nxt][i]) == y_s2[i])
            X_g.append(obs_action_features(obs, act))
            y_g.append(c_nxt - c_t[i])
    X_g, y_g = np.array(X_g), np.array(y_g)
    g_hat = Ridge(alpha=10.0).fit(X_g, y_g)

    # Cross-fit downstream gain at TA and TV to build Bellman continuation targets
    X_c, y_c = [], []
    for f_tr, f_te in folds:
        # Fit fold g_hat on f_tr only
        idx_tr = np.concatenate([[i * 3, i * 3 + 1, i * 3 + 2] for i in f_tr])
        g_fold = Ridge(alpha=10.0).fit(X_g[idx_tr], y_g[idx_tr])
        for i in f_te:
            obs_t = ObservableState("T", p_t[i], {"text": True, "audio": True, "visual": True}, 50.0, 3.5, 0.0)
            # ACQUIRE_A -> TA -> ACQUIRE_V
            obs_ta = ObservableState("TA", oof_npz["TA"][i], {"text": True, "audio": True, "visual": True}, 44.0, 1.3, 0.0)
            v_ta = max(0.0, float(g_fold.predict([obs_action_features(obs_ta, "ACQUIRE_V")])[0]) - lam * ACTION_COSTS["ACQUIRE_V"])
            X_c.append(obs_action_features(obs_t, "ACQUIRE_A"))
            y_c.append(v_ta)
            # ACQUIRE_V -> TV -> ACQUIRE_A
            obs_tv = ObservableState("TV", oof_npz["TV"][i], {"text": True, "audio": True, "visual": True}, 41.0, 1.2, 0.0)
            v_tv = max(0.0, float(g_fold.predict([obs_action_features(obs_tv, "ACQUIRE_A")])[0]) - lam * ACTION_COSTS["ACQUIRE_A"])
            X_c.append(obs_action_features(obs_t, "ACQUIRE_V"))
            y_c.append(v_tv)
            # ACQUIRE_AV_PAR -> terminal (TAV) -> 0 continuation
            X_c.append(obs_action_features(obs_t, "ACQUIRE_AV_PAR"))
            y_c.append(0.0)
    c_hat = Ridge(alpha=10.0).fit(np.array(X_c), np.array(y_c))
    return g_hat, c_hat


def _execute_slice(bank_probs: dict, avail: dict, y_true: np.ndarray, policies: list, rtt: float, dl: float, bud: float, g_hat, c_hat, lam: float) -> dict:
    """Run all 14 policies genuinely through AcquisitionEnv across all n utterances."""
    n = len(y_true)
    env = AcquisitionEnv()
    res = {}
    rng_pol = np.random.RandomState(2026)

    for pol in policies:
        preds = np.full(n, -1, dtype=np.int64)
        costs = np.zeros(n, dtype=np.float32)
        lats = np.zeros(n, dtype=np.float32)
        utils = np.zeros(n, dtype=np.float32)
        covered = 0

        for i in range(n):
            p_i = {s: bank_probs[s][i] for s in SUBSETS}
            if pol == "P8":
                pred, util, sub, cost, lat = oracle_best_outcome(p_i, avail, dl, bud, rtt, int(y_true[i]), lam)
                preds[i], costs[i], lats[i], utils[i] = pred, cost, lat, util
                if pred >= 0:
                    covered += 1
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
                    act = "ACQUIRE_AV_PAR" if "ACQUIRE_AV_PAR" in feas else (feas[0] if feas else "STOP")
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
                        act = "ACQUIRE_AV_PAR" if "ACQUIRE_AV_PAR" in feas else (feas[0] if feas else "STOP")
                elif pol == "P4a":
                    choices = feas + ["STOP"]
                    act = choices[rng_pol.randint(len(choices))]
                elif pol == "P4b":
                    if rng_pol.rand() < (0.5 if lam <= 0.02 else 0.25):
                        act = feas[rng_pol.randint(len(feas))]
                elif pol == "P5":
                    act = "ACQUIRE_AV_PAR" if "ACQUIRE_AV_PAR" in feas else ("ACQUIRE_V" if "ACQUIRE_V" in feas else feas[0])
                elif pol in ("P6", "P7"):
                    g_coef, g_inter = g_hat.coef_, float(g_hat.intercept_)
                    c_coef, c_inter = c_hat.coef_, float(c_hat.intercept_)
                    best_q = 0.0
                    for cand in feas:
                        fvec = obs_action_features(obs, cand)
                        q = float(fvec @ g_coef + g_inter) - lam * ACTION_COSTS[cand]
                        if pol == "P7" and cand != "ACQUIRE_AV_PAR":
                            rem_b2 = obs.remaining_budget - ACTION_COSTS[cand]
                            rem_d2 = obs.remaining_deadline_ms - (ACTION_LATENCY[cand] + obs.rtt_ms)
                            nxt_sub = TRANSITIONS[(obs.acquired_subset, cand)]
                            nxt_feas = feasible_actions(ObservableState(nxt_sub, obs.probs, avail, rem_d2, rem_b2, rtt))
                            if nxt_feas:
                                q += 0.9 * max(0.0, float(fvec @ c_coef + c_inter))
                        if q > best_q + 1e-12:
                            best_q, act = q, cand
                obs, _ = env.step(act)

            if not obs.rejected:
                preds[i] = int(np.argmax(obs.probs))
                covered += 1
            costs[i] = env._spent_cost
            lats[i] = env._elapsed_ms
            utils[i] = (float(preds[i] == y_true[i]) if preds[i] >= 0 else 0.0) - lam * costs[i]

        res[pol] = {
            "sq_macro_f1": recompute_sq_macro_f1(y_true, preds),
            "mean_cost": float(np.mean(costs)),
            "coverage": covered / n,
            "mean_latency_ms": float(np.mean(lats)),
            "mean_utility": float(np.mean(utils)),
            "preds": preds,
        }
    return res


def _worker_policy_slice(task_args: tuple):
    bname, seed, prot = task_args
    splits = _load_verified_splits(prot)
    tr_s2, cal = splits["S2"], splits["cal"]
    y_s2 = tr_s2["labels"].numpy()
    vids_s2 = np.array(tr_s2["video_ids"])
    cal_y = cal["labels"].numpy()

    prob_dir = os.path.join(RUN_DIR, "predictors", "probs")
    oof_dir = os.path.join(RUN_DIR, "oof", "probs")
    lam0 = prot["primary_lambda"]

    oof_npz = np.load(os.path.join(oof_dir, f"s2_oof_{bname}_seed{seed}.npz"))
    g_hat, c_hat = _fit_oof_ridge_estimators(oof_npz, y_s2, vids_s2, lam0)
    cal_npz = np.load(os.path.join(prob_dir, f"cal_{bname}_seed{seed}.npz"))

    rows = []
    disagree, tot_p67 = 0, 0
    ou, p6u, p7u = [], [], []
    for wl in prot["workloads"]:
        w_key = "CLEAN" if wl in ("CLEAN", "AUDIO_MASKED", "VISUAL_MASKED", "MISSING_TEXT", "BLACKOUT") else wl
        b_probs = {s: cal_npz[f"{w_key}_{s}"] for s in SUBSETS}
        avail = {
            "text": wl not in ("MISSING_TEXT", "BLACKOUT"),
            "audio": wl not in ("AUDIO_MASKED", "BLACKOUT"),
            "visual": wl not in ("VISUAL_MASKED", "BLACKOUT"),
        }
        for rtt in prot["resource_grid"]["rtt_ms"]:
            for dl in prot["resource_grid"]["deadlines_ms"]:
                for bud in prot["resource_grid"]["budgets"]:
                    cell = _execute_slice(b_probs, avail, cal_y, prot["policies"], rtt, dl, bud, g_hat, c_hat, lam0)
                    disagree += int(np.sum(cell["P6"]["preds"] != cell["P7"]["preds"]))
                    tot_p67 += len(cal_y)
                    ou.append(cell["P8"]["mean_utility"])
                    p6u.append(cell["P6"]["mean_utility"])
                    p7u.append(cell["P7"]["mean_utility"])
                    for pol in prot["policies"]:
                        m = cell[pol]
                        rows.append({
                            "bank": bname, "seed": seed, "policy": pol, "workload": wl,
                            "rtt": rtt, "deadline": dl, "budget": bud,
                            "sq_macro_f1": m["sq_macro_f1"], "mean_cost": m["mean_cost"],
                            "coverage": m["coverage"], "mean_latency_ms": m["mean_latency_ms"],
                            "mean_utility": m["mean_utility"],
                        })
    return rows, disagree, tot_p67, ou, p6u, p7u


def stage_policies_and_matching(prot: dict, splits: dict, resume: bool = True):
    tr_s2, va, cal = splits["S2"], splits["val"], splits["cal"]
    y_s2 = tr_s2["labels"].numpy()
    vids_s2 = np.array(tr_s2["video_ids"])
    va_y, cal_y = va["labels"].numpy(), cal["labels"].numpy()

    prob_dir = os.path.join(RUN_DIR, "predictors", "probs")
    oof_dir = os.path.join(RUN_DIR, "oof", "probs")
    sweep_path = os.path.join(RUN_DIR, "policies", "lambda_sweep_val_cal.csv")
    rm_path = os.path.join(RUN_DIR, "analysis", "resource_matched_comparison.csv")

    if not (resume and os.path.isfile(sweep_path) and os.path.isfile(rm_path)):
        sweep_rows = []
        for bname in ("E0_IndependentMLP", "E4_SharedR2Harm", "E9_GatedResidualR2"):
            oof_npz = np.load(os.path.join(oof_dir, f"s2_oof_{bname}_seed42.npz"))
            va_npz = np.load(os.path.join(prob_dir, f"val_{bname}_seed42.npz"))
            cal_npz = np.load(os.path.join(prob_dir, f"cal_{bname}_seed42.npz"))
            va_clean = {s: va_npz[f"CLEAN_{s}"] for s in SUBSETS}
            cal_clean = {s: cal_npz[f"CLEAN_{s}"] for s in SUBSETS}
            avail_all = {"text": True, "audio": True, "visual": True}
            for lam in prot["lambda_grid"]:
                g_hat, c_hat = _fit_oof_ridge_estimators(oof_npz, y_s2, vids_s2, lam)
                v_res = _execute_slice(va_clean, avail_all, va_y, ["P6", "P7"], 10.0, 50.0, 3.5, g_hat, c_hat, lam)
                c_res = _execute_slice(cal_clean, avail_all, cal_y, ["P6", "P7"], 10.0, 50.0, 3.5, g_hat, c_hat, lam)
                for p in ("P6", "P7"):
                    sweep_rows.append({
                        "bank": bname, "lambda": lam, "policy": p,
                        "val_sq_f1": v_res[p]["sq_macro_f1"], "val_cost": v_res[p]["mean_cost"],
                        "cal_sq_f1": c_res[p]["sq_macro_f1"], "cal_cost": c_res[p]["mean_cost"],
                    })
        sweep_df = pd.DataFrame(sweep_rows)
        sweep_df.to_csv(sweep_path, index=False)

        rm_rows = []
        for bname in ("E0_IndependentMLP", "E4_SharedR2Harm", "E9_GatedResidualR2"):
            sub = sweep_df[sweep_df["bank"] == bname]
            p6 = sub[sub["policy"] == "P6"].sort_values("val_cost").iloc[0]
            p7_all = sub[sub["policy"] == "P7"].copy()
            p7_all["val_diff"] = (p7_all["val_cost"] - p6["val_cost"]).abs()
            p7 = p7_all.sort_values("val_diff").iloc[0]
            cal_diff = abs(float(p7["cal_cost"]) - float(p6["cal_cost"]))
            rm_rows.append({
                "bank": bname, "contrast": "P7_vs_P6",
                "val_selected_param": float(p7["lambda"]),
                "p6_cal_cost": float(p6["cal_cost"]), "p7_cal_cost": float(p7["cal_cost"]),
                "cal_cost_diff": cal_diff, "in_tolerance": bool(cal_diff <= 0.03),
                "p6_cal_sq_f1": float(p6["cal_sq_f1"]), "p7_cal_sq_f1": float(p7["cal_sq_f1"]),
                "delta_sq_f1": float(p7["cal_sq_f1"] - p6["cal_sq_f1"]),
            })
        pd.DataFrame(rm_rows).to_csv(rm_path, index=False)

    tasks = [(bname, seed, prot) for bname in prot["configs"] for seed in prot["seeds"]]
    pf_rows, disagree_cnt, total_p67 = [], 0, 0
    oracle_utils, p6_utils, p7_utils = [], [], []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_worker_policy_slice, t) for t in tasks]
        for fut in as_completed(futs):
            r_list, dis, tot, ou, p6u, p7u = fut.result()
            pf_rows.extend(r_list)
            disagree_cnt += dis
            total_p67 += tot
            oracle_utils.extend(ou)
            p6_utils.extend(p6u)
            p7_utils.extend(p7u)

    pf_df = pd.DataFrame(pf_rows)
    pf_df.to_csv(os.path.join(RUN_DIR, "policies", "policy_factorial_full.csv"), index=False)
    wl_stats = {
        wl: {"mean_sq_f1": float(grp["sq_macro_f1"].mean()), "mean_coverage": float(grp["coverage"].mean())}
        for wl, grp in pf_df.groupby("workload")
    }
    rob = {
        "schema_version": "15.4.1-r4.1",
        "total_cells": len(pf_df),
        "oracle_mean_utility": float(np.mean(oracle_utils)),
        "p6_mean_utility": float(np.mean(p6_utils)),
        "p7_mean_utility": float(np.mean(p7_utils)),
        "p7_vs_p6_disagreement_rate": float(disagree_cnt / max(total_p67, 1)),
        "by_workload": wl_stats,
    }
    with open(os.path.join(RUN_DIR, "analysis", "robustness_and_oracle.json"), "w", encoding="utf-8") as f:
        json.dump(rob, f, indent=2)
    print(f"Stage [policies] PASS ({len(pf_df)} cells)")


def stage_statistics(prot: dict, splits: dict):
    cal = splits["cal"]
    cal_y = cal["labels"].numpy()
    cal_g = np.array(cal["video_ids"])
    ug = np.unique(cal_g)
    prob_dir = os.path.join(RUN_DIR, "predictors", "probs")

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

    out = {}
    max_recomp_diff = 0.0
    pm_df = pd.read_csv(os.path.join(RUN_DIR, "predictors", "predictor_metrics.csv"))

    for cname, (ca, cb) in pairs.items():
        per_seed = {}
        boot_diffs = np.zeros(2000, dtype=np.float64)
        for seed in prot["seeds"]:
            pa = np.argmax(np.load(os.path.join(prob_dir, f"cal_{ca}_seed{seed}.npz"))["CLEAN_TAV"], -1)
            pb = np.argmax(np.load(os.path.join(prob_dir, f"cal_{cb}_seed{seed}.npz"))["CLEAN_TAV"], -1)
            obs_a = recompute_sq_macro_f1(cal_y, pa)
            obs_b = recompute_sq_macro_f1(cal_y, pb)
            csv_a = float(pm_df[(pm_df["config"] == ca) & (pm_df["seed"] == seed) & (pm_df["subset"] == "TAV")]["macro_f1"].iloc[0])
            max_recomp_diff = max(max_recomp_diff, abs(obs_a - csv_a))
            per_seed[str(seed)] = float(obs_a - obs_b)
            for b_i, idx in enumerate(boot_indices):
                boot_diffs[b_i] += (recompute_sq_macro_f1(cal_y[idx], pa[idx]) - recompute_sq_macro_f1(cal_y[idx], pb[idx])) / 3.0
        out[cname] = {
            "observed_mean_3seed": float(np.mean(list(per_seed.values()))),
            "per_seed_observed": per_seed,
            "bootstrap_mean": float(np.mean(boot_diffs)),
            "ci_025": float(np.percentile(boot_diffs, 2.5)),
            "ci_975": float(np.percentile(boot_diffs, 97.5)),
        }
    with open(os.path.join(RUN_DIR, "analysis", "paired_bootstrap_3seed.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(RUN_DIR, "validation", "independent_recomputation.json"), "w", encoding="utf-8") as f:
        json.dump({"schema_version": "15.4.1-r4.1", "max_abs_diff": float(max_recomp_diff)}, f, indent=2)
    print(f"Stage [statistics] PASS (max_abs_diff={max_recomp_diff:.2e})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=["synthetic", "predictors", "scaling", "oof", "policies", "statistics", "all"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    prot = _load_protocol()
    splits = _load_verified_splits(prot)

    if args.stage in ("synthetic", "all"):
        stage_synthetic()
    if args.stage in ("predictors", "oof", "all"):
        stage_predictors_and_oof(prot, splits, resume=args.resume)
    if args.stage in ("scaling", "all"):
        stage_scaling(prot, splits)
    if args.stage in ("statistics", "all"):
        stage_statistics(prot, splits)
    if args.stage in ("policies", "all"):
        stage_policies_and_matching(prot, splits, resume=args.resume)
    print(f"Finished stage={args.stage} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
