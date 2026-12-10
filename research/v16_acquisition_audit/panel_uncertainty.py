"""Simultaneous finite-sample coverage for independent, identically sampled panel rows."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from bounds import FIXED, Margins, policy_payoffs
from transport import certify_panel_intervals, certify_transport


def simultaneous_intervals(a_counts, v_counts, alpha=.05):
    """Bonferroni-adjusted exact binomial margins for all table cells."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    correction = alpha / (2 * (a_counts.size + v_counts.size))

    def intervals(counts):
        n = counts.sum()
        if not n or np.any((counts < 0) | (counts % 1 != 0) | ~np.isfinite(counts)):
            raise ValueError("Each panel must contain nonnegative integer counts and at least one row")
        lo = np.where(counts == 0, 0., beta.ppf(correction, counts, n - counts + 1))
        hi = np.where(counts == n, 1., beta.ppf(1 - correction, counts + 1, n - counts))
        return np.stack([lo, hi], axis=-1)

    return intervals(a_counts), intervals(v_counts)


def run(repetitions):
    margins = Margins(np.array([.5, .5]), np.array([.2, .2]), np.array([.4, .1]))
    predictions = {
        "root": np.array([[0, 0], [0, 0]]), "a": np.array([[1, 1], [1, 1]]),
        "v": np.array([[0, 1], [0, 1]]), "av": np.array([[1, 0], [0, 0]]),
    }
    utilities = policy_payoffs(predictions, 2, .12)
    a_panel = np.c_[margins.total - margins.a_one, margins.a_one]
    v_panel = np.c_[margins.total - margins.v_one, margins.v_one]
    true = certify_transport(a_panel, v_panel, utilities, FIXED)
    rng = np.random.default_rng(1208)
    output = []
    for n in (200, 1000, 5000):
        coherent, covered, panel_covered, widths = 0, 0, 0, []
        for _ in range(repetitions):
            a = rng.multinomial(n, a_panel.ravel()).reshape(a_panel.shape)
            v = rng.multinomial(n, v_panel.ravel()).reshape(v_panel.shape)
            coherent += int(np.array_equal(a.sum(axis=1), v.sum(axis=1)))
            intervals = simultaneous_intervals(a, v)
            contains_panel = all(
                np.all((bounds[..., 0] <= p) & (p <= bounds[..., 1]))
                for p, bounds in zip((a_panel, v_panel), intervals)
            )
            panel_covered += contains_panel
            estimate = certify_panel_intervals(*intervals, utilities, FIXED)
            valid = estimate.lower <= true.lower + 1e-8 and estimate.upper >= true.upper - 1e-8
            if contains_panel and not valid:
                raise AssertionError("Simultaneous region contained the panels but excluded the exact interval")
            covered += valid
            widths.append(estimate.upper - estimate.lower)
        output.append({"rows_in_each_panel": n, "repetitions": repetitions, "exact_plugin_coherent": coherent,
                       "panel_region_covered": panel_covered, "interval_covered": covered,
                       "mean_width": np.mean(widths)})
    return {
        "seed": 1208, "simultaneous_alpha": .05,
        "exact_panel_interval": [true.lower, true.upper], "simulation": output,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(100), indent=2) + "\n")


if __name__ == "__main__":
    main()
