"""Transfer the audit to the aligned, frozen V15 development banks."""

import argparse
import hashlib
import io
import json
import urllib.request
from pathlib import Path

import numpy as np

from bounds import policy_payoffs, schedule_catalog
from pair_audit import pairing_curve, verify_whole_stratum
from transport import certify_transport


REVISION = "a06dd31a9a1f91d96d7f78647b121a9d43180766"
REMOTE = f"https://raw.githubusercontent.com/buponbonbon/Tri-SACTA/{REVISION}"
BANKS = ("E0_IndependentMLP", "E4_SharedR2Harm", "E9_GatedResidualR2")
SEEDS = (42, 100, 2026)
POLS, FIXED = schedule_catalog((3, 3))
SUBSETS = ("T", "TA", "TV", "TAV")
SPLITS = {"val": (250, 29), "cal": (250, 46)}
LAMBDAS = (0.0, 0.02, 0.08)


def fetch(path):
    with urllib.request.urlopen(f"{REMOTE}/{path}", timeout=25) as response:
        return response.read()


def development_labels(manifest, canonical, split):
    rows = [r for r in manifest["items"] if r["split"] == split]
    hashes = canonical["splits"][split]["file_hashes"]
    groups = np.asarray([r["video_id"] for r in rows])
    if (len(rows), len(np.unique(groups))) != SPLITS[split]:
        raise ValueError(f"Unexpected development split size: {split}")
    for i, row in enumerate(rows):
        if row["sample_id"] != f"mosei_{split}_{i:05d}":
            raise ValueError(f"Manifest row order mismatch on {split}")
        if any(row["feature_checksums"][mod] != hashes[mod + ".pt"] or
               not row["feature_files"][mod].endswith(f"/{split}/{mod}.pt")
               for mod in ("text", "audio", "visual")):
            raise ValueError(f"Manifest feature identity mismatch on {split}")
    return np.sign([r["raw_label"] for r in rows]).astype(int) + 1, groups


def load_bank(cache, inventory, split, bank, seed):
    name = f"{split}_{bank}_seed{seed}.npz"
    path = cache / name
    payload = path.read_bytes() if path.exists() else fetch(f"results/v15_r4_1/predictors/probs/{name}")
    if hashlib.sha256(payload).hexdigest() != inventory[f"{bank}_seed{seed}"][f"{split}_npz_sha256"]:
        raise ValueError(f"Probability bank hash mismatch: {name}")
    if not path.exists():
        path.write_bytes(payload)
    with np.load(io.BytesIO(payload), allow_pickle=False) as npz:
        arrays = {subset: npz[f"CLEAN_{subset}"] for subset in SUBSETS}
    for array in arrays.values():
        if array.shape != (SPLITS[split][0], 3) or not np.isfinite(array).all():
            raise ValueError(f"Probability bank shape or finiteness check failed: {name}")
        if np.any(array < 0) or not np.allclose(array.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError(f"Invalid probability rows: {name}")
    return arrays


def contingency(y, a, v):
    counts = np.zeros((3, 3, 3))
    np.add.at(counts, (y, a, v), 1)
    return counts


def scores(utilities, law):
    return np.einsum("pyav,yav->p", utilities, law)


def panels(joint):
    return joint.sum(axis=2), joint.sum(axis=1)


def independent(joint):
    ap, vp = panels(joint)
    mass = joint.sum(axis=(1, 2))[:, None, None]
    return np.divide(ap[:, :, None] * vp[:, None, :], mass, out=np.zeros_like(joint), where=mass > 0)


def gap(utility):
    return utility.max() - utility[list(FIXED)].max()


def distill(t, a, v, tav, context):
    t_match = t == context
    fallback = tav[t_match].mean(axis=0).argmax() if t_match.any() else context
    table = np.full((3, 3), fallback)
    for i, j in np.ndindex(3, 3):
        match = t_match & (a == i) & (v == j)
        if match.any():
            table[i, j] = tav[match].mean(axis=0).argmax()
    return table


def context_utility(t, a, v, tav, context, weight):
    table = distill(t, a, v, tav, context)
    pred = {"root": np.full((3, 3), context), "av": table,
            "a": np.broadcast_to(np.arange(3)[:, None], (3, 3)),
            "v": np.broadcast_to(np.arange(3)[None, :], (3, 3))}
    return table, policy_payoffs(pred, 3, weight * np.array([1.2, 1.3]), POLS)


def evaluate(val, cal, y_val, y_cal, weight):
    t0, a0, v0 = (val[k].argmax(axis=1) for k in SUBSETS[:3])
    t1, a1, v1 = (cal[k].argmax(axis=1) for k in SUBSETS[:3])
    summary = {k: 0. for k in (
        "lower", "upper", "deployable", "paired_gain", "independence_gain",
        "val_robust_cal_utility", "val_independence_cal_utility", "val_lookahead_cal_utility",
        "val_fixed_cal_utility", "distilled_tav_agreement",
    )}
    for context in range(3):
        train, test = t0 == context, t1 == context
        if not test.any():
            continue
        table, u = context_utility(t0, a0, v0, val["TAV"], context, weight)
        train_ct = contingency(y_val[train], a0[train], v0[train])
        eval_ct = contingency(y_cal[test], a1[test], v1[test]) / len(y_cal)
        if not train_ct.sum():
            raise ValueError("Missing training support for observed text context")
        learn = train_ct / train_ct.sum()
        learn_cert = certify_transport(*panels(learn), u, FIXED)
        eval_cert = certify_transport(*panels(eval_ct), u, FIXED)
        u_joint = scores(u, eval_ct)
        paired_gain = gap(u_joint)
        if not eval_cert.lower - 1e-9 <= paired_gain <= eval_cert.upper + 1e-9:
            raise AssertionError("Paired gain fell outside certificate")
        summary["lower"] += eval_cert.lower
        summary["upper"] += eval_cert.upper
        summary["deployable"] += eval_cert.deployable
        summary["paired_gain"] += paired_gain
        summary["independence_gain"] += gap(scores(u, independent(eval_ct)))
        train_joint_scores = scores(u, learn)
        summary["val_robust_cal_utility"] += learn_cert.policy_mix @ u_joint
        summary["val_independence_cal_utility"] += u_joint[scores(u, independent(learn)).argmax()]
        summary["val_lookahead_cal_utility"] += u_joint[train_joint_scores.argmax()]
        summary["val_fixed_cal_utility"] += u_joint[FIXED[train_joint_scores[list(FIXED)].argmax()]]
        hits = table[a1[test], v1[test]] == cal["TAV"][test].argmax(axis=1)
        summary["distilled_tav_agreement"] += hits.sum() / len(y_cal)
    return summary


def paired_audit(pairs, label):
    findings = []
    stratum_budgets = []
    for (bank, seed), (val, cal) in pairs.items():
        t0, a0, v0 = (val[k].argmax(axis=1) for k in SUBSETS[:3])
        t, a, v = (cal[k].argmax(axis=1) for k in SUBSETS[:3])
        utilities = {c: context_utility(t0, a0, v0, val["TAV"], c, .02)[1] for c in np.unique(t)}
        stratum_budgets.append({"bank": bank, "seed": seed,
                                **verify_whole_stratum(utilities, t, label, a, v, FIXED)})
        for method in ("uniform", "frechet", "witness"):
            for pairing_seed in (7, 42, 100):
                curve = pairing_curve(
                    utilities, t, label, a, v, pairing_seed, method,
                    reference=FIXED, checkpoints=(0, .05, .10, .25, 1.),
                )
                findings.append({"bank": bank, "seed": seed, "selection": method,
                                 "pairing_seed": pairing_seed, "curve": curve})
    return {"curves": findings, "whole_stratum_budgets": stratum_budgets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(fetch("data/cmu_mosei/data_manifest.json"))
    canonical = json.loads(fetch("results/v15_r4/audit/canonical_cache_manifest.json"))
    inventory = json.loads(fetch("results/v15_r4_2/audit/reused_artifact_inventory.json"))["bank_audit"]
    expected = json.loads(fetch("results/v15_r4_2/analysis/exact_t_to_tav_summary.json"))
    (yv, gv), (yc, gc) = [development_labels(manifest, canonical, s) for s in SPLITS]
    if np.intersect1d(gv, gc).size:
        raise ValueError("Expected disjoint development video groups")
    confirmed = {}
    paired_banks = {}
    for bank in BANKS:
        recovery = []
        for seed in SEEDS:
            val, cal = [load_bank(args.cache, inventory, s, bank, seed) for s in SPLITS]
            t_correct = cal["T"].argmax(axis=1) == yc
            tav_correct = cal["TAV"].argmax(axis=1) == yc
            recovery.append([np.mean(~t_correct & tav_correct), np.mean(t_correct & ~tav_correct)])
            paired_banks[bank, seed] = val, cal
        rescue, harm = np.mean(recovery, axis=0)
        np.testing.assert_allclose([rescue, harm], [expected[bank]["rescue"], expected[bank]["harm"]])
        confirmed[bank] = {"rescue": rescue, "harm": harm}
    results = [
        {"bank": bank, "seed": seed, "lambda": w, **evaluate(val, cal, yv, yc, w)}
        for (bank, seed), (val, cal) in paired_banks.items() for w in LAMBDAS
    ]
    args.output.write_text(json.dumps({
        "revision": REVISION, "development_splits": SPLITS, "paired_transition_confirmation": confirmed,
        "results": results,
    }, indent=2) + "\n")
    if args.audit_output:
        args.audit_output.write_text(json.dumps({
            "revision": REVISION, "lambda": .02, **paired_audit(paired_banks, yc),
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
