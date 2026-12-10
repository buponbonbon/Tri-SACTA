"""Locked repeated-group simulations with a known joint law."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from bounds import FIXED, Margins, policy_payoffs
from stream_certificate import METHODS, action, certify_region, group_region
from transport import certify_transport


SEED = 20261208
PREFIXES = (32, 128, 512, 2048)
CONCENTRATIONS = (.3, 3., 30.)
OVERLAPS = ((.20, .00), (.10, .10), (.13, .04))
MARGIN = .02


def true_law(overlap):
    margins = Margins(np.array([.5, .5]), np.array([.2, .2]), np.array([.4, .1]))
    joint = margins.law(np.asarray(overlap))
    return np.maximum(joint, 0)


def utilities():
    predictions = {
        "root": np.zeros((2, 2), dtype=int), "a": np.ones((2, 2), dtype=int),
        "v": np.tile([0, 1], (2, 1)), "av": np.array([[1, 0], [0, 0]]),
    }
    return policy_payoffs(predictions, 2, .12)


def groups(probabilities, concentration, n, rng):
    flat = probabilities.ravel()
    active = flat > 1e-12
    draws = rng.dirichlet(concentration * flat[active], n)
    counts = np.zeros((n, len(flat)), dtype=int)
    counts[:, active] = rng.multinomial(64, draws)
    return counts.reshape(n, *probabilities.shape)


def report_at(a, v, paired, u, known, delta, method):
    region = group_region(a, v, paired, u, FIXED, method)
    cert = certify_region(region, u, FIXED)
    response = {"coverage": region.contains(known), "action": action(cert, delta)}
    if cert is None:
        return {**response, "width": None, "false_action": False}
    scores = u.reshape(len(u), -1) @ known.ravel()
    best_fixed = scores[list(FIXED)].max()
    realized = scores.max() - best_fixed
    mixture = cert.policy_mix @ scores - best_fixed
    false = (response["action"] == "retain" and realized > delta + 1e-9) or (
        response["action"] == "switch" and mixture <= delta + 1e-9)
    return {**response, "width": cert.upper - cert.lower, "upper": cert.upper,
            "lower": cert.lower, "robust": cert.deployable, "false_action": bool(false)}


def trial(spec):
    w, k, repeat = spec
    rng = np.random.default_rng(np.random.SeedSequence([SEED, w, k, repeat]))
    true = true_law(OVERLAPS[w])
    u = utilities()
    concentration = CONCENTRATIONS[k]
    maximum = PREFIXES[-1]
    a = groups(true.sum(axis=2), concentration, maximum, rng)
    v = groups(true.sum(axis=1), concentration, maximum, rng)
    pairs = groups(true, concentration, maximum // 4, rng)
    checks = {}
    for method in METHODS:
        checks[method] = [
            report_at(a[:n], v[:n], pairs[:n // 4], u, true, MARGIN, method) for n in PREFIXES
        ]
    return {"law": w, "kappa": concentration, "replicate": repeat, "methods": checks}


def summarize(rows):
    result = {}
    for method in METHODS:
        series = [r["methods"][method] for r in rows]
        final_width = [s[-1]["width"] for s in series]
        all_observations = [record for s in series for record in s]
        result[method] = {
            "paths": len(series),
            "coverage_all_looks": sum(all(x["coverage"] for x in s) for s in series),
            "coverage_last_look": sum(s[-1]["coverage"] for s in series),
            "false_actions": sum(x["false_action"] for x in all_observations),
            "last_width": float(np.mean([x for x in final_width if x is not None])),
            "comparable_final": sum(x is not None for x in final_width),
            "last_switch": sum(s[-1]["action"] == "switch" for s in series),
            "last_retain": sum(s[-1]["action"] == "retain" for s in series),
            "last_unresolved": sum(s[-1]["action"] == "unresolved" for s in series),
            "empty_last": sum(s[-1]["action"] == "empty" for s in series),
        }
    return result


def comparisons(rows, summary):
    outcomes = {}
    designed = summary["betting_directions"]
    for baseline in METHODS[:4]:
        candidate = np.array([r["methods"]["betting_directions"][-1]["width"] for r in rows])
        old = np.array([r["methods"][baseline][-1]["width"] for r in rows])
        if any(x is None for x in candidate) or any(x is None for x in old):
            raise AssertionError("Empty regions prevent the predeclared paired-width comparison")
        improvement = 1 - candidate.mean() / old.mean() if old.mean() else 0.
        outcomes[baseline] = {
            "relative_width_reduction": float(improvement),
            "narrower_cases": int(np.sum(candidate < old - 1e-8)),
            "tied_cases": int(np.sum(abs(candidate - old) <= 1e-8)),
            "wider_cases": int(np.sum(candidate > old + 1e-8)),
            "win": bool(improvement >= .10 and designed["false_actions"] <= summary[baseline]["false_actions"]),
        }
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", default=2, type=int)
    args = parser.parse_args()
    specs = [(w, k, r) for w, k, r in np.ndindex(len(OVERLAPS), len(CONCENTRATIONS), 12)]
    rows = []
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        for row in pool.map(trial, specs):
            rows.append(row)
            if len(rows) % 12 == 0:
                print(f"{len(rows)}/{len(specs)} complete", flush=True)
    summary = summarize(rows)
    u = utilities()
    truth = []
    for overlap in OVERLAPS:
        joint = true_law(overlap)
        exact = certify_transport(joint.sum(axis=2), joint.sum(axis=1), u, FIXED)
        truth.append({"panel_gap": [exact.lower, exact.upper], "robust": exact.deployable})
    data = {"seed": SEED, "prefixes": PREFIXES, "summary": summary, "true_panel_ranges": truth,
            "comparisons": comparisons(rows, summary), "trials": rows}
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({key: data[key] for key in ("summary", "comparisons")}, indent=2))


if __name__ == "__main__":
    main()
