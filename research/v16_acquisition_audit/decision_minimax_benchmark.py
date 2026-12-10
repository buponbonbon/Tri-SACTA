"""Benchmark exact worst-case query counts over all compatible outcomes."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from bounds import policy_payoffs
from decision import STRATEGIES, Case, Replay
from decision_minimax import MinimaxPlanner


def cases(seed=826171, count=24):
    rng = np.random.default_rng(seed)
    accepted = 0
    while accepted < count:
        mass = rng.integers(0, 4, size=8)
        if not 8 <= mass.sum() <= 20 or min(mass[:4].sum(), mass[4:].sum()) == 0:
            continue
        y, a, v = np.repeat(np.indices((2, 2, 2)).reshape(3, -1), mass, axis=1)
        model = {
            "root": np.full((2, 2), rng.integers(2)),
            "a": np.repeat(rng.integers(2, size=(2, 1)), 2, axis=1),
            "v": np.repeat(rng.integers(2, size=(1, 2)), 2, axis=0),
            "av": rng.integers(2, size=(2, 2)),
        }
        cost = rng.choice([.035, .075, .12]).item()
        utility = policy_payoffs(model, 2, cost)
        name = f"minimax-{accepted + 1:02}"
        case = Case(name, f"Hữu hạn · nhóm {accepted + 1} · {len(y)} dòng", {0: utility}, np.zeros(len(y), dtype=int),
                    y, a, v, 0., len(y), "V16 synthetic protocol", {0: model}, {0: 0}, cost)
        starting = Replay(case, "uniform").history[-1]
        base = max(.001, starting["robust"])
        gap = starting["upper"] - base
        if gap < .003:
            continue
        yield replace(case, margin=base + (np.sqrt(2) - 1) * gap)
        accepted += 1


def evaluate(case):
    planner = MinimaxPlanner(case)
    checks = {}
    for method in ("minimax", *STRATEGIES):
        start = perf_counter()
        count, first = planner.solve(strategy=method)
        checks[method] = {"worst_case_pairs": count, "first_stratum": first,
                          "compute_ms": (perf_counter() - start) * 1_000}
    return {"case": case.name, "rows": len(case.y), "margin": case.margin,
            "methods": checks, "cached_states": planner._summary.cache_info().currsize}


def benchmark():
    trials = []
    for case in cases():
        row = evaluate(case)
        print(case.name, {key: r["worst_case_pairs"] for key, r in row["methods"].items()}, flush=True)
        trials.append(row)
    totals = {name: sum(row["methods"][name]["worst_case_pairs"] for row in trials)
              for name in ("minimax", *STRATEGIES)}
    comparator = min(STRATEGIES, key=totals.get)
    strict = sum(r["methods"]["minimax"]["worst_case_pairs"] < r["methods"][comparator]["worst_case_pairs"]
                 for r in trials)
    worse = sum(r["methods"]["minimax"]["worst_case_pairs"] > r["methods"][method]["worst_case_pairs"]
                for r in trials for method in STRATEGIES)
    savings = 1 - totals["minimax"] / totals[comparator] if totals[comparator] else 0.
    return {
        "seed": 826171, "totals": totals, "strongest_comparator": comparator,
        "relative_savings": savings, "instances_strictly_better": strict, "instances_worse": worse,
        "controlled_win": savings >= .10 and strict >= 3 and worse == 0, "trials": trials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = benchmark()
    print({k: v for k, v in report.items() if k != "trials"})
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
