"""Independent known-law comparison of vector and scalar betting regions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from bounds import FIXED
from simulation import CONCENTRATIONS, MARGIN, OVERLAPS, PREFIXES, groups, report_at, true_law, utilities
from stream_certificate import action
from vector_certificate import vector_certificate


SEED = 20261701


def run(spec):
    i, c, r = spec
    rng = np.random.default_rng(np.random.SeedSequence([SEED, i, c, r]))
    law = true_law(OVERLAPS[i])
    scores = utilities()
    n = PREFIXES[-1]
    kappa = CONCENTRATIONS[c]
    a = groups(law.sum(axis=2), kappa, n, rng)
    v = groups(law.sum(axis=1), kappa, n, rng)
    p = groups(law, kappa, n // 4, rng)
    empirical = scores.reshape(len(scores), -1) @ law.ravel()
    fixed = empirical[list(FIXED)].max()
    output = []
    for prefix in PREFIXES:
        inputs = a[:prefix], v[:prefix], p[:prefix // 4]
        baseline = report_at(*inputs, scores, law, MARGIN, "betting_cells")
        cert, outer = vector_certificate(*inputs, scores, FIXED)
        choice = action(cert, MARGIN)
        mistake = (choice == "retain" and empirical.max() - fixed > MARGIN + 1e-9
                   or choice == "switch" and cert.policy_mix @ empirical - fixed <= MARGIN + 1e-9)
        output.append({"n": prefix, "baseline": baseline, "vector": {
            "coverage": outer.contains(law), "action": choice, "false_action": bool(mistake),
            "width": None if cert is None else float(cert.upper - cert.lower),
        }})
    return {"law": i, "kappa": kappa, "replicate": r, "looks": output}


def summarize(trials):
    finals = [s["looks"][-1] for s in trials]
    result = {}
    for name in ("baseline", "vector"):
        widths = [end[name]["width"] for end in finals]
        result[name] = {
            "coverage_all_looks": sum(all(o[name]["coverage"] for o in r["looks"]) for r in trials),
            "comparable": sum(w is not None for w in widths),
            "last_width": float(np.mean([w for w in widths if w is not None])),
            "false_actions": sum(o[name]["false_action"] for r in trials for o in r["looks"]),
            **{f"last_{state}": sum(m[name]["action"] == state for m in finals)
               for state in ("retain", "switch", "unresolved", "empty")},
        }
    total = len(finals)
    if min(result[m]["comparable"] for m in result) < total:
        return {"methods": result, "win": False}
    diffs = np.array([r["vector"]["width"] - r["baseline"]["width"] for r in finals])
    reduction = -diffs.mean() / result["baseline"]["last_width"]
    return {"methods": result, "relative_reduction": float(reduction),
            "win": bool(reduction >= .10 and result["vector"]["false_actions"] <= result["baseline"]["false_actions"]),
            "narrower": int(sum(diffs < -1e-8)), "tied": int(sum(abs(diffs) <= 1e-8)),
            "wider": int(sum(diffs > 1e-8))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plan = list(np.ndindex(len(OVERLAPS), len(CONCENTRATIONS), 8))
    rows = []
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        for result in pool.map(run, plan):
            rows.append(result)
            if len(rows) % 12 == 0:
                print(f"{len(rows)}/{len(plan)} complete", flush=True)
    summary = summarize(rows)
    args.output.write_text(json.dumps({"seed": SEED, "summary": summary, "trials": rows}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
