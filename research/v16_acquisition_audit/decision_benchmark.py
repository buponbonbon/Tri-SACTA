"""Run paired-record comparisons with a common certificate and validation rule."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from decision import Replay, STRATEGIES
from decision_cases import demo_cases, dsa_cases, get_mhealth, har_cases, mhealth_cases


def trial(case, strategy):
    started = perf_counter()
    replay = Replay(case, strategy)
    while replay.advance():
        pass
    last = replay.history[-1]
    return {
        "case": case.name, "strategy": strategy, "cohort": len(case.y),
        "margin": case.margin, "used": last["used"], "budget": case.budget,
        "state": last["state"], "upper": last["upper"], "robust": last["robust"],
        "elapsed_ms": (perf_counter() - started) * 1_000,
        "query_p95_ms": float(np.quantile([h["compute_ms"] for h in replay.history[1:]], .95))
        if len(replay.history) > 1 else 0.,
        **replay.validate(),
    }


def aggregate(rows, independent, candidate):
    counts = {}
    methods = tuple(dict.fromkeys(r["strategy"] for r in rows))
    for method in methods:
        method_rows = [r for r in rows if r["strategy"] == method]
        counts[method] = {
            "cases": len(method_rows),
            "retain": sum(r["state"] == "retain" for r in method_rows),
            "switch": sum(r["state"] == "switch" for r in method_rows),
            "undecided": sum(r["state"] == "budget_exhausted" for r in method_rows),
            "invalid": sum(not r["verified"] for r in method_rows),
            "penalized_pairs": sum(r["used"] + (r["state"] == "budget_exhausted") for r in method_rows),
            "seconds": sum(r["elapsed_ms"] for r in method_rows) / 1_000,
        }
    best = min((m for m in methods if m != candidate), key=lambda m: counts[m]["penalized_pairs"])
    comparator, chosen = counts[best], counts[candidate]
    base = comparator["penalized_pairs"]
    savings = (base - chosen["penalized_pairs"]) / base if base else 0.
    informative = [r for r in rows if r["strategy"] == candidate and r["used"] and
                   r["state"] in ("retain", "switch")]
    folds = sorted({r["case"].split("-")[1] for r in informative}) if independent else []
    return {
        "methods": counts, "candidate": candidate, "strongest_comparator": best, "relative_savings": savings,
        "informative_count": len(informative), "informative_folds": folds,
        "closure_win": bool(independent and savings >= .10 and len(informative) >= 5 and len(folds) >= 3
                            and chosen["undecided"] <= comparator["undecided"]
                            and not any(m["invalid"] for m in counts.values())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("demo", "har", "mhealth", "dsa"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sha = None
    excluded = []
    candidate = "lookahead" if args.dataset == "dsa" else "directed"
    if args.dataset == "mhealth":
        cases, sha = mhealth_cases(get_mhealth(args.cache))
    elif args.dataset == "dsa":
        cases, sha, excluded = dsa_cases(args.cache)
    elif args.dataset == "har":
        cases = list(har_cases(args.cache))
    else:
        cases = list(demo_cases())
    rows = []
    for case in cases:
        for strategy in (STRATEGIES if candidate == "lookahead" else STRATEGIES[1:]):
            result = trial(case, strategy)
            rows.append(result)
            print(case.name, strategy, result["state"], result["used"], flush=True)
    outcome = aggregate(rows, args.dataset in ("mhealth", "dsa"), candidate)
    report = {"dataset": args.dataset, "archive_sha256": sha, "excluded": excluded,
              "verification": outcome, "trials": rows}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
