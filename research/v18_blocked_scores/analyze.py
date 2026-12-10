"""Describe paired width effects and render a publication vector figure."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from benchmark import METHODS


LEGEND = {
    "v17_cells": ("Cell betting", "#5c6a7a", "o", "--"),
    "v17_intersection": ("Cells + intersection", "#265d9c", "s", ":"),
    "paired_scores": ("Paired scores", "#aa502b", "^", "-."),
    "blocked_scores": ("Blocked scores", "#087460", "D", "-"),
}


def analyze(result):
    rows = result["trials"]
    if any(x[m]["width"] is None for r in rows for x in r["looks"] for m in METHODS):
        raise ValueError("The descriptive comparison requires comparable matched widths")
    all_widths = {m: np.array([[x[m]["width"] for x in r["looks"]] for r in rows]) for m in METHODS}
    strata = {}
    for i, r in enumerate(rows):
        strata.setdefault((r["law"], r["kappa"]), []).append(i)
    rng = np.random.default_rng(7182026)
    draw = np.column_stack([rng.choice(ix, (10_000, len(ix)), replace=True) for ix in strata.values()])
    candidate = all_widths["blocked_scores"][:, -1]
    paired = {}
    for method in METHODS[:-1]:
        baseline = all_widths[method][:, -1]
        reduction = 1 - candidate[draw].mean(axis=1) / baseline[draw].mean(axis=1)
        paired[method] = {
            "relative_reduction": float(1 - candidate.mean() / baseline.mean()),
            "exploratory_stratified_bootstrap_95": np.quantile(reduction, [.025, .975]).tolist(),
        }
    by_kappa = {}
    for k in sorted({r["kappa"] for r in rows}):
        keep = np.array([r["kappa"] == k for r in rows])
        by_kappa[str(k)] = {m: float(all_widths[m][keep, -1].mean()) for m in METHODS}
    return {"width_by_look": {m: x.mean(axis=0).tolist() for m, x in all_widths.items()},
            "paired_bootstrap": paired, "final_width_by_concentration": by_kappa}


def plot(prefixes, widths, output):
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": .7})
    figure, ax = plt.subplots(figsize=(6.45, 3.45), layout="constrained")
    for m, series in widths.items():
        label, color, marker, line = LEGEND[m]
        ax.plot(prefixes, series, label=label, color=color, marker=marker, linestyle=line,
                linewidth=1.6, markersize=4.7)
    ax.set_xscale("log", base=2)
    ax.set_xticks(prefixes, [f"{n:,}" for n in prefixes])
    ax.set_xlabel("Inference blocks observed")
    ax.set_ylabel("Mean width of gain interval")
    ax.grid(axis="y", alpha=.23, linewidth=.6)
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=8.7)
    figure.savefig(output)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--figure", required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.result.read_text())
    summary = analyze(data)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    plot(data["prefixes"], summary["width_by_look"], args.figure)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
