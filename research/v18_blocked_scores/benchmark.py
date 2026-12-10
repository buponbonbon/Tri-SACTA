"""V18 paired comparisons on fresh known-law group trajectories."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from blocked import apply_scores, intersect, train_scores
from bounds import FIXED
from simulation import CONCENTRATIONS, OVERLAPS, groups, true_law, utilities
from stream_certificate import action, certify_region


SEED = 20261808
PREFIXES = (32, 128, 512, 1024)
METHODS = ("v17_cells", "v17_intersection", "paired_scores", "blocked_scores")
MARGIN = .02
PILOT = 32


def measures(region, utility, law, margin):
    cert = certify_region(region, utility, FIXED)
    response = {"coverage": region.contains(law), "action": action(cert, margin)}
    if cert is None:
        return {**response, "width": None, "wrong": False}
    value = utility.reshape(len(utility), -1) @ law.ravel()
    old = value[list(FIXED)].max()
    wrong = ((response["action"] == "retain" and value.max() - old > margin + 1e-9)
             or (response["action"] == "switch" and cert.policy_mix @ value - old <= margin + 1e-9))
    return {**response, "lower": float(cert.lower), "upper": float(cert.upper),
            "robust": float(cert.deployable), "width": float(cert.upper - cert.lower), "wrong": bool(wrong)}


def trajectory(a, v, paired, u, law, margin):
    model = train_scores(paired[:PILOT], u, FIXED)
    history = {}
    result = []
    for n in PREFIXES:
        case = {}
        for method in METHODS:
            if method == "v17_intersection":
                current = raw
            else:
                current = apply_scores(a[:4*n], v[:4*n], paired[:PILOT+n], u, FIXED, model, method)
            if method == "v17_cells":
                raw = current
            else:
                current = intersect(history.get(method), current)
                history[method] = current
            case[method] = measures(current, u, law, margin)
        result.append(case)
    return result


def run(spec):
    i, c, r = spec
    rng = np.random.default_rng(np.random.SeedSequence([SEED, i, c, r]))
    law = true_law(OVERLAPS[i])
    kappa = CONCENTRATIONS[c]
    n = PREFIXES[-1]
    a = groups(law.sum(axis=2), kappa, 4*n, rng)
    v = groups(law.sum(axis=1), kappa, 4*n, rng)
    p = groups(law, kappa, PILOT+n, rng)
    return {"law": i, "kappa": kappa, "replicate": r,
            "looks": trajectory(a, v, p, utilities(), law, MARGIN)}


def summarize(trials):
    final = [r["looks"][-1] for r in trials]
    totals = {}
    for m in METHODS:
        widths = [r[m]["width"] for r in final]
        totals[m] = {
            "valid_final": sum(w is not None for w in widths),
            "mean_width": float(np.mean([w for w in widths if w is not None])),
            "covered_all_looks": sum(all(o[m]["coverage"] for o in r["looks"]) for r in trials),
            "wrong": sum(o[m]["wrong"] for r in trials for o in r["looks"]),
            **{state: sum(o[m]["action"] == state for o in final)
               for state in ("retain", "switch", "unresolved", "empty")},
        }
    candidate = totals["blocked_scores"]
    comparisons = {}
    for method in METHODS[:-1]:
        baseline = totals[method]
        if min(candidate["valid_final"], baseline["valid_final"]) < len(final):
            comparisons[method] = {"win": False, "reason": "empty final region"}
            continue
        deltas = np.array([r["blocked_scores"]["width"] - r[method]["width"] for r in final])
        reduction = -deltas.mean() / baseline["mean_width"]
        comparisons[method] = {
            "relative_reduction": float(reduction),
            "win": bool(reduction >= .10 and candidate["wrong"] <= baseline["wrong"]),
            "narrower": int(sum(deltas < -1e-8)), "tied": int(sum(abs(deltas) <= 1e-8)),
            "wider": int(sum(deltas > 1e-8)),
        }
    return {"methods": totals, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = list(np.ndindex(len(OVERLAPS), len(CONCENTRATIONS), 12))
    trials = []
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        for trial in pool.map(run, plan):
            trials.append(trial)
            if len(trials) % 12 == 0:
                print(f"{len(trials)}/{len(plan)} complete", flush=True)
    result = {"seed": SEED, "prefixes": PREFIXES, "pilot_groups": PILOT,
              "summary": summarize(trials), "trials": trials}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
