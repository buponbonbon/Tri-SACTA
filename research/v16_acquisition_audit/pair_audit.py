"""Compare targeted and uniform pairing of rows from the same logged cohort."""

import argparse
import json
from pathlib import Path

import numpy as np

from bounds import FIXED, policy_payoffs
from har_experiment import LABELS, contingency, data_file, discretize, load_split, train_predictions
from transport import certify_transport


CHECKPOINTS = (0, .05, .10, .25, .50, 1.)
SEEDS = (7, 42, 100, 2026, 2048)
COST = .03


def whole_stratum_design(a_panel, v_panel, utility, incumbent=0):
    """Minimum-cost row set guaranteeing all incumbent-relative margins."""
    contrasts = utility - utility[incumbent]
    selected = np.zeros_like(a_panel, dtype=bool)
    full_law_mass = 0.
    for label, (a_mass, v_mass) in enumerate(zip(a_panel, v_panel)):
        a = np.flatnonzero(a_mass > 0)
        v = np.flatnonzero(v_mass > 0)
        if not len(a) or len(v) < 2:
            continue
        active = contrasts[:, label][:, :, v]
        differences = active - active[:, :, :1]
        signatures = differences[:, a].transpose(1, 0, 2).reshape(len(a), -1)
        _, classes = np.unique(np.round(signatures, 12), axis=0, return_inverse=True)
        retained = np.bincount(classes, weights=a_mass[a]).argmax()
        selected[label, a[classes != retained]] = True
        full_law_mass += a_mass[a].sum() - a_mass[a].max()
    return selected, full_law_mass


def verify_whole_stratum(utilities, t, y, a, v, reference):
    paired_rows = 0.
    full_law_rows = 0.
    for c, utility in utilities.items():
        mask = t == c
        full = np.zeros(utility.shape[1:])
        np.add.at(full, (y[mask], a[mask], v[mask]), 1)
        a_panel, v_panel = full.sum(axis=2), full.sum(axis=1)
        selected, full_mass = whole_stratum_design(a_panel, v_panel, utility)
        paired = full * selected[:, :, None]
        cert = certify_transport(a_panel, v_panel, utility, reference, paired_minimum=paired)
        if not np.allclose([cert.lower, cert.deployable], cert.upper, atol=1e-8):
            raise AssertionError("Whole-stratum audit did not identify all schedule margins")
        paired_rows += paired.sum()
        full_law_rows += full_mass
    return {"all_margins_rows": int(paired_rows), "full_law_rows": int(full_law_rows), "cohort_rows": len(y)}


def pairing_curve(utilities, t, y, a, v, seed, selection, reference=FIXED, checkpoints=CHECKPOINTS):
    rng = np.random.default_rng(seed)
    n = len(y)
    contexts = list(utilities)
    shape = utilities[contexts[0]].shape[1:]

    def counts(mask):
        table = np.zeros(shape)
        np.add.at(table, (y[mask], a[mask], v[mask]), 1 / n)
        return table

    full = {c: counts(t == c) for c in contexts}
    marginals = {
        c: (full[c].sum(axis=2), full[c].sum(axis=1))
        for c in contexts
    }
    paired = np.zeros(n, dtype=bool)

    def audited_tables():
        return {
            c: counts((t == c) & paired)
            for c in contexts
        }

    def certificates(audited):
        return {
            c: certify_transport(*marginals[c], utilities[c], reference, paired_minimum=audited[c])
            for c in contexts
        }

    audited = audited_tables()
    certs = certificates(audited)
    results = []
    for fraction in checkpoints:
        target = round(fraction * n)
        if target == n:
            paired[:] = True
            certs = certificates(full)
        while paired.sum() < target:
            remaining = np.flatnonzero(~paired)
            k = min(target - paired.sum(), max(1, round(.05 * n)))
            if selection != "uniform":
                priority = np.zeros(n)
                for c, cert in certs.items():
                    in_context = remaining[t[remaining] == c]
                    cells = marginals[c][0] - audited[c].sum(axis=2)
                    if selection == "witness":
                        gaps = np.abs(cert.upper_witness - cert.lower_witness).sum(axis=2)
                    else:
                        other = marginals[c][1] - audited[c].sum(axis=1)
                        a_mass, v_mass = cells[:, :, None], other[:, None, :]
                        lower = np.maximum(0, a_mass + v_mass - cells.sum(axis=1)[:, None, None])
                        gaps = (np.minimum(a_mass, v_mass) - lower).sum(axis=2)
                    disagreement = np.divide(gaps, 2 * cells, out=np.zeros_like(cells), where=cells > 1e-10)
                    priority[in_context] = disagreement[y[in_context], a[in_context]]
                shuffled = rng.permutation(remaining)
                chosen = shuffled[np.argsort(-priority[shuffled], kind="stable")[:k]]
            else:
                chosen = rng.choice(remaining, size=k, replace=False)
            paired[chosen] = True
            if selection != "uniform":
                audited = audited_tables()
                certs = certificates(audited)
        if selection == "uniform":
            certs = certificates(audited_tables())
        bound = (sum(c.lower for c in certs.values()), sum(c.upper for c in certs.values()))
        if results and (bound[0] < results[-1]["lower"] - 1e-9 or bound[1] > results[-1]["upper"] + 1e-9):
            raise AssertionError("A valid audit enlarged an identified interval")
        results.append({"rows": int(paired.sum()), "lower": bound[0], "upper": bound[1],
                        "width": max(0., bound[1] - bound[0])})
    if abs(results[-1]["width"]) > 1e-9:
        raise AssertionError("Complete pairing did not identify value")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    train, y0, ids0 = load_split(args.cache, "train")
    test, y1, ids1 = load_split(args.cache, "test")
    if set(ids0) & set(ids1):
        raise ValueError("Train and test must have disjoint subject groups")
    names = [line.split()[1] for line in data_file(args.cache, "features.txt").read_text().splitlines()]
    (t0, a0, v0), (t1, a1, v1) = zip(*discretize(train, test, names))
    utilities = {}
    for c in np.unique(t1):
        subset = t0 == c
        train_counts = contingency(y0[subset], a0[subset], v0[subset])
        utilities[c] = policy_payoffs(train_predictions(train_counts, np.bincount(y0).argmax()), LABELS, COST)
    result = {
        "cost": COST, "checkpoints": CHECKPOINTS, "curves": [],
        "whole_stratum_budget": verify_whole_stratum(utilities, t1, y1, a1, v1, FIXED),
    }
    for selection in ("uniform", "frechet", "witness"):
        for seed in SEEDS:
            curve = pairing_curve(utilities, t1, y1, a1, v1, seed, selection)
            result["curves"].append({"selection": selection, "seed": seed, "curve": curve})
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
