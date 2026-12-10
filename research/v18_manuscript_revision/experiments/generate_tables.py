"""Render manuscript inputs from the frozen simulation and external results."""

import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT.parent
OUT = ROOT / "generated"
V18 = RESEARCH / "v18_blocked_scores" / "evidence"
V17 = RESEARCH / "v17_grouped_certificates" / "evidence"
V16 = RESEARCH / "v16_acquisition_audit" / "evidence"
NAMES = {
    "v17_cells": "Cell betting",
    "v17_intersection": "Cells with intersection",
    "paired_scores": "Direct paired scores",
    "blocked_scores": "Blocked scores",
}
POLICIES = {
    "root": "Stop",
    "accel": "Accelerometer only",
    "gyro": "Gyroscope only",
    "early_fusion": "Boosted early fusion",
    "continuous_fixed": "Best continuous fixed",
    "entropy_gate": "Entropy gate",
    "aaco": "Grouped AACO",
    "catalog_fixed": "Selected fixed catalog",
    "catalog_adaptive": "Selected adaptive catalog",
}


def read(path):
    return json.loads(path.read_text())


def write(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n")


def simulation():
    result = read(V18 / "benchmark.json")
    stats = read(V18 / "descriptive.json")
    rows = []
    for key, label in NAMES.items():
        outcome = result["summary"]["methods"][key]
        shrink = result["summary"]["comparisons"].get(key)
        reduction = f"{100 * shrink['relative_reduction']:.2f}\\%" if shrink else "--"
        width = f"{outcome['mean_width']:.5f}"
        if key == "blocked_scores":
            width = r"\textbf{" + width + "}"
        rows.append(f"{label} & {width} & {outcome['retain']} & {outcome['switch']} & "
                    f"{outcome['unresolved']} & {reduction}" + r" \\")
    write("simulation-rows.tex", [*rows, r"\bottomrule"])

    widths = stats["width_by_look"]
    grid = []
    for i, (key, label) in enumerate(NAMES.items(), 1):
        if key == "blocked_scores":
            continue
        reductions = [100 * (1 - blocked / baseline)
                      for blocked, baseline in zip(widths["blocked_scores"], widths[key])]
        values = "".join(f"{{{reduction:+.2f}}}" for reduction in reductions)
        grid.append(r"\widthrow" + f"{{{i}}}{{{label}}}" + values)
    write("simulation-grid.tex", grid)
    intervals = []
    for i, row in enumerate(stats["paired_bootstrap"].values(), 1):
        est = row["relative_reduction"]
        lower, upper = row["exploratory_stratified_bootstrap_95"]
        intervals.append(f"{100 * est:.6f} {i:d} {100 * (est - lower):.6f} {100 * (upper - est):.6f}")
    write("simulation-errors.tsv", ["estimate row left right", *intervals])

    kappa = ["Concentration & Cells & Intersected & Direct paired & Blocked" + r" \\"]
    for concentration, means in stats["final_width_by_concentration"].items():
        kappa.append(f"{float(concentration):g} & " + " & ".join(f"{means[m]:.5f}" for m in NAMES) + r" \\")
    write("simulation-kappa.tex", [kappa[0], r"\midrule", *kappa[1:], r"\bottomrule"])


def confidence_comparators():
    scalar = read(V17 / "simulation.json")["summary"]
    vector = read(V17 / "vector.json")
    scalar_names = (
        ("group_hoeffding", "Grouped Hoeffding"),
        ("group_stitched", "Stitched grouped Hoeffding"),
        ("group_bernstein", "Grouped empirical Bernstein"),
        ("betting_cells", "Cell betting"),
        ("betting_directions", "Payoff-direction betting"),
        ("iid_rows", r"Row-i.i.d.\ diagnostic"),
    )
    vector_names = (("baseline", "Cell betting"), ("vector", "Vector betting with LP cuts"))
    rows = []
    for heading, methods, names, paths in (
        ("Scalar comparison", scalar, scalar_names, scalar["betting_cells"]["paths"]),
        ("Vector follow-up", vector["summary"]["methods"], vector_names, len(vector["trials"])),
    ):
        if rows:
            rows.append(r"\addlinespace")
        rows.append(rf"\emph{{{heading} ({paths} paths)}} & & & & \\")
        for key, name in names:
            result = methods[key]
            decisions = result["last_retain"] + result["last_switch"]
            rows.append(f"{name} & {result['last_width']:.5f} & "
                        f"{result['coverage_all_looks']}/{paths} & {decisions} & "
                        f"{result['false_actions']}" + r" \\")
    write("confidence-comparators.tex", [*rows, r"\bottomrule"])


def pairing_audits():
    rows = []
    for key, name in (("har", "UCI HAR"), ("mosei", "CMU-MOSEI development")):
        records = read(V16 / f"{key}_pairing.json")["curves"]
        by_method = [[r["curve"] for r in records if r["selection"] == method]
                     for method in ("uniform", "frechet", "witness")]
        rows.append(rf"\emph{{{name}}} & & & & \\")
        reference_curve = records[0]["curve"]
        cohort_rows = reference_curve[-1]["rows"]
        for look, step in enumerate(reference_curve):
            count = step["rows"]
            widths = []
            for curves in by_method:
                assert all(curve[look]["rows"] == count for curve in curves)
                widths.append(mean(curve[look]["width"] for curve in curves))
            width_values = " & ".join(f"{max(value, 0):.5f}" for value in widths)
            rows.append(f"{100 * count / cohort_rows:.0f}\\% & {count:,} & {width_values}" + r" \\")
        rows.append(r"\addlinespace")
    write("pairing-audits.tex", [*rows[:-1], r"\bottomrule"])


def external():
    result = read(ROOT / "evidence" / "wisdm.json")
    rows = result["results"]
    body = []
    for key, label in POLICIES.items():
        metrics = []
        for entry in rows:
            row = entry["policies"][key]
            metrics.append(f"{100 * row['accuracy']:.2f}\\% & {row['sensors']:.3f} & {row['utility']:.5f}")
        body.append(" & ".join([label, *metrics]) + r" \\")
    write("wisdm-full.tex", [*body, r"\bottomrule"])

    # Plot policy utility relative to the selected catalog schedule in percentage points.
    offsets = {"aaco": .13, "entropy_gate": -.13}
    for method, offset in offsets.items():
        coords = []
        for i, entry in enumerate(rows, 1):
            compare = entry["policies"][method]
            mean = -100 * compare["catalog_minus_method"]
            lower, upper = (-100 * x for x in reversed(compare["bootstrap_95"]))
            coords.append(f"{mean:.6f} {i+offset:.2f} {mean-lower:.6f} {upper-mean:.6f}")
        write(f"wisdm-{method}.tsv", ["estimate row left right", *coords])

    replay = read(V18 / "chsims_replay.json")
    original = read(V17 / "chsims.json")
    write("external-ranges.tsv", [
        "row upper empirical", *(
            f"{i} {r['methods']['blocked_scores']['upper']:.6f} "
            f"{empirical['empirical_panel_identified_range'][1]:.6f}"
            for i, (r, empirical) in enumerate(zip(replay["records"][1::2], original["assessments"]), 1)
        ), *(
            f"{i} {r['certificates']['looks'][-1]['methods']['blocked_scores']['upper']:.6f} "
            f"{r['certificates']['empirical_panels']['upper'] + 0.:.6f}"
            for i, r in enumerate(rows, 3)
        )
    ])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    simulation()
    confidence_comparators()
    pairing_audits()
    external()
