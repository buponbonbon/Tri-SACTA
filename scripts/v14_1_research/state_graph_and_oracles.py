"""
scripts/v14_1_research/state_graph_and_oracles.py:
Strict Development-Only Acquisition State Graph, Valid Counterfactual Generator,
and Exact Path-Based Oracle Taxonomy (fixing F2, F3, F4).
"""

from __future__ import annotations

import os
import sys
import json
from typing import Dict, Any, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.loader import load_split, SUBSET_METADATA
from scripts.v13_2_evaluate_development import load_predictor_banks, compute_3class_macro_f1
from scripts.v13_2_run_phase2_holdout import build_workloads_from_tensors, WORKLOAD_NAMES

ALLOWED_DEV_SPLITS = ("train", "val", "cal")
OUT_DIR = os.path.join(REPO_ROOT, "results", "v14_1")
os.makedirs(OUT_DIR, exist_ok=True)

SUBSET_COSTS = {"T": 1.0, "A": 1.2, "V": 1.3, "TA": 2.2, "TV": 2.3, "AV": 2.5, "TAV": 3.5}
SUBSET_NOMINAL_LAT_SEQ = {"T": 1.0, "A": 5.0, "V": 8.0, "TA": 6.0, "TV": 9.0, "AV": 13.0, "TAV": 14.0}
SUBSET_NOMINAL_LAT_PAR = {"T": 1.0, "A": 5.0, "V": 8.0, "TA": 6.0, "TV": 9.0, "AV": 9.0, "TAV": 9.0}

# Explicit monotonic acquisition graph from starting state S0="T"
VALID_TRANSITIONS = {
    "T": [("ACQUIRE_A", "TA", ("audio",), 1.2), ("ACQUIRE_V", "TV", ("visual",), 1.3), ("ACQUIRE_AV_PAR", "TAV", ("audio", "visual"), 2.5)],
    "TA": [("ACQUIRE_V", "TAV", ("visual",), 1.3)],
    "TV": [("ACQUIRE_A", "TAV", ("audio",), 1.2)],
}


def load_allowed_dev_split(split_name: str) -> Dict[str, Any]:
    if split_name not in ALLOWED_DEV_SPLITS:
        raise PermissionError(
            f"V14.1 GUARDRAIL: Split '{split_name}' is prohibited. Only {ALLOWED_DEV_SPLITS} are allowed."
        )
    return load_split(split_name, REPO_ROOT)


def get_starting_state(avail: Dict[str, bool], budget: float, deadline_ms: float) -> Tuple[str, float, float]:
    """Deterministic starting state respecting availability and initial budget/deadline."""
    if avail.get("text", False) and budget >= 1.0 and deadline_ms >= 1.0:
        return "T", 1.0, 1.0
    if avail.get("audio", False) and budget >= 1.2 and deadline_ms >= 5.0:
        return "A", 1.2, 5.0
    if avail.get("visual", False) and budget >= 1.3 and deadline_ms >= 8.0:
        return "V", 1.3, 8.0
    return "BLACKOUT", 0.0, 0.0


def enumerate_feasible_paths(
    avail: Dict[str, bool],
    budget: float,
    deadline_ms: float,
    rtt_ms: float = 0.0,
    allow_visual_first: bool = True,
    allow_parallel: bool = True,
) -> List[Dict[str, Any]]:
    """
    Exact path enumeration over the monotonic acquisition graph.
    Returns list of feasible terminal states with path, cost, and latency.
    """
    s0, c0, l0 = get_starting_state(avail, budget, deadline_ms)
    if s0 == "BLACKOUT":
        return [{"terminal_subset": "BLACKOUT", "path": ["BLACKOUT"], "cost": 0.0, "latency_ms": 0.0}]

    paths = [{"terminal_subset": s0, "path": [s0], "cost": c0, "latency_ms": l0}]
    if s0 != "T":
        return paths

    # 1-step transitions from T
    for act, nxt, req_mods, add_cost in VALID_TRANSITIONS["T"]:
        if act == "ACQUIRE_V" and not allow_visual_first:
            continue
        if act == "ACQUIRE_AV_PAR" and not allow_parallel:
            continue
        if not all(avail.get(m, False) for m in req_mods):
            continue
        new_cost = c0 + add_cost
        add_lat = (8.0 if act == "ACQUIRE_AV_PAR" else (5.0 if act == "ACQUIRE_A" else 8.0)) + rtt_ms
        new_lat = l0 + add_lat
        if new_cost <= budget and new_lat <= deadline_ms:
            paths.append({"terminal_subset": nxt, "path": [s0, act, nxt], "cost": new_cost, "latency_ms": new_lat})
            # 2-step sequential transitions (TA->TAV or TV->TAV)
            if nxt in VALID_TRANSITIONS:
                for act2, nxt2, req2, add_c2 in VALID_TRANSITIONS[nxt]:
                    if not all(avail.get(m, False) for m in req2):
                        continue
                    c2 = new_cost + add_c2
                    l2 = new_lat + (8.0 if act2 == "ACQUIRE_V" else 5.0) + rtt_ms
                    if c2 <= budget and l2 <= deadline_ms:
                        paths.append({"terminal_subset": nxt2, "path": [s0, act, nxt, act2, nxt2], "cost": c2, "latency_ms": l2})
    return paths


def _eval_subset(model: torch.nn.Module, feat_dict: Dict[str, torch.Tensor], mods: List[str]) -> np.ndarray:
    x = torch.cat([feat_dict[m] for m in mods], dim=-1).float()
    with torch.no_grad():
        return F.softmax(model(x), dim=-1).cpu().numpy()


def run_stage_c_d(splits: Tuple[str, ...] = ("val", "cal"), seed: int = 42) -> Dict[str, Any]:
    banks = load_predictor_banks(torch.device("cpu"))
    bank = banks[seed]

    transition_stats: Dict[str, Dict[str, int]] = {
        k: {"valid": 0, "invalid": 0, "rescue": 0, "harm": 0, "preserve_correct": 0, "remain_wrong": 0}
        for k in ("T->TA", "T->TV", "T->TAV_PAR", "TA->TAV", "TV->TAV")
    }
    oracle_summary: Dict[str, Dict[str, float]] = {}

    # Combine val + cal for 500 utterances / 75 video clusters independent of predictor training
    combined_t, combined_a, combined_v, combined_y, combined_vids = [], [], [], [], []
    for sp in splits:
        d = load_allowed_dev_split(sp)
        combined_t.append(d["text"])
        combined_a.append(d["audio"])
        combined_v.append(d["visual"])
        combined_y.append(d["labels"].numpy())
        combined_vids.extend(d["video_ids"])

    t_all = torch.cat(combined_t, dim=0)
    a_all = torch.cat(combined_a, dim=0)
    v_all = torch.cat(combined_v, dim=0)
    y_true = np.concatenate(combined_y)
    N = len(y_true)
    workloads = build_workloads_from_tensors(t_all, a_all, v_all)

    for w_name in WORKLOAD_NAMES:
        wl = workloads[w_name]
        feats = {"text": wl["text"], "audio": wl["audio"], "visual": wl["visual"]}
        probs_by_sub = {s_key: _eval_subset(bank[s_key], feats, meta["mods"]) for s_key, meta in SUBSET_METADATA.items()}
        preds_by_sub = {s_key: np.argmax(p, axis=-1) for s_key, p in probs_by_sub.items()}

        # Valid counterfactual transition accounting (F3 fixed: checks availability & budget!)
        for i in range(N):
            avail = {m: bool(wl["modality_mask"][m][i]) for m in ("text", "audio", "visual")}
            b_cost = float(wl["cost_budget"][i])
            yt = int(y_true[i])
            t_ok = avail["text"] and b_cost >= 1.0

            def record_tr(key: str, cond_valid: bool, src_sub: str, dst_sub: str):
                if not cond_valid:
                    transition_stats[key]["invalid"] += 1
                    return
                transition_stats[key]["valid"] += 1
                cs = (preds_by_sub[src_sub][i] == yt)
                cd = (preds_by_sub[dst_sub][i] == yt)
                if (not cs) and cd:
                    transition_stats[key]["rescue"] += 1
                elif cs and (not cd):
                    transition_stats[key]["harm"] += 1
                elif cs and cd:
                    transition_stats[key]["preserve_correct"] += 1
                else:
                    transition_stats[key]["remain_wrong"] += 1

            record_tr("T->TA", t_ok and avail["audio"] and b_cost >= 2.2, "T", "TA")
            record_tr("T->TV", t_ok and avail["visual"] and b_cost >= 2.3, "T", "TV")
            record_tr("T->TAV_PAR", t_ok and avail["audio"] and avail["visual"] and b_cost >= 3.5, "T", "TAV")
            record_tr("TA->TAV", t_ok and avail["audio"] and avail["visual"] and b_cost >= 3.5, "TA", "TAV")
            record_tr("TV->TAV", t_ok and avail["audio"] and avail["visual"] and b_cost >= 3.5, "TV", "TAV")

        # Exact Path-Based Oracles (D1-D6)
        p_unres, p_avail, p_fixed, p_seq_flex, p_joint_nom, p_joint_rtt20 = [], [], [], [], [], []
        for i in range(N):
            avail = {m: bool(wl["modality_mask"][m][i]) for m in ("text", "audio", "visual")}
            b_cost = float(wl["cost_budget"][i])
            d_ms = float(wl["deadline_ms"][i])
            yt = int(y_true[i])

            def best_from_subs(subs: List[str]) -> int:
                valid_subs = [s for s in subs if s != "BLACKOUT"]
                if not valid_subs:
                    return -1
                for s in valid_subs:
                    if preds_by_sub[s][i] == yt:
                        return int(preds_by_sub[s][i])
                return int(preds_by_sub[valid_subs[0]][i])

            p_unres.append(best_from_subs(list(SUBSET_METADATA.keys())))
            p_avail.append(best_from_subs([s for s, m in SUBSET_METADATA.items() if all(avail[k] for k in m["mods"])]))

            fixed_paths = enumerate_feasible_paths(avail, b_cost, d_ms, rtt_ms=0.0, allow_visual_first=False, allow_parallel=False)
            seq_paths = enumerate_feasible_paths(avail, b_cost, d_ms, rtt_ms=0.0, allow_visual_first=True, allow_parallel=False)
            joint_paths = enumerate_feasible_paths(avail, b_cost, d_ms, rtt_ms=0.0, allow_visual_first=True, allow_parallel=True)
            # Supplementary analytical RTT scenario: 20ms RTT under 30ms deadline (T->A->V=54ms infeasible, T->AV_PAR=29ms feasible)
            rtt20_paths = enumerate_feasible_paths(avail, b_cost, 30.0, rtt_ms=20.0, allow_visual_first=True, allow_parallel=True)

            p_fixed.append(best_from_subs([p["terminal_subset"] for p in fixed_paths]))
            p_seq_flex.append(best_from_subs([p["terminal_subset"] for p in seq_paths]))
            p_joint_nom.append(best_from_subs([p["terminal_subset"] for p in joint_paths]))
            p_joint_rtt20.append(best_from_subs([p["terminal_subset"] for p in rtt20_paths]))

        oracle_summary[w_name] = {
            "static_T_sq_f1": compute_3class_macro_f1(y_true, preds_by_sub["T"]),
            "static_TAV_sq_f1": compute_3class_macro_f1(y_true, preds_by_sub["TAV"]),
            "oracle_assoc_unrestricted_f1": compute_3class_macro_f1(y_true, np.array(p_unres)),
            "oracle_assoc_availability_f1": compute_3class_macro_f1(y_true, np.array(p_avail)),
            "oracle_assoc_fixed_order_T_TA_TAV_f1": compute_3class_macro_f1(y_true, np.array(p_fixed)),
            "oracle_assoc_seq_flexible_order_f1": compute_3class_macro_f1(y_true, np.array(p_seq_flex)),
            "oracle_assoc_joint_seq_par_nominal_f1": compute_3class_macro_f1(y_true, np.array(p_joint_nom)),
            "oracle_assoc_joint_seq_par_rtt20_dl30_f1": compute_3class_macro_f1(y_true, np.array(p_joint_rtt20)),
        }

    out = {
        "splits": list(splits),
        "num_utterances": N,
        "num_video_clusters": len(set(combined_vids)),
        "seed": seed,
        "valid_transition_counts": transition_stats,
        "oracle_associated_macro_f1": oracle_summary,
    }
    with open(os.path.join(OUT_DIR, "stage_cd_oracles_and_transitions.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("STAGE_CD_OK | N=", N, "| videos=", len(set(combined_vids)))
    return out


if __name__ == "__main__":
    run_stage_c_d()
