"""Evaluate paired, CPU-only end-to-end passes over original compressed files."""

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter
from engine import Clip, TASKS, duration, fit, predict


def batch(model, config, task, inputs, full, eager):
    start = perf_counter()
    result = []
    for name, label, blob in inputs:
        row = predict(
            model, config, task, blob, 0, min(duration(blob), 10), full, eager
        )
        result.append(dict(file=name, truth=label, **row))
    return round(1000 * (perf_counter() - start), 2), result


def evaluate(model, config, task, inputs, startup, eager):
    times = {"full": [], "route": []}
    records = {}
    for j in range(4):
        for key in ["full", "route"] if j % 2 == 0 else ["route", "full"]:
            elapsed, rows = batch(model, config, task, inputs, key == "full", eager)
            times[key].append(elapsed)
            if key in records:
                assert [(r["label"], r["calls"]) for r in rows] == [
                    (r["label"], r["calls"]) for r in records[key]
                ]
            else:
                records[key] = rows
    full, route = records["full"], records["route"]
    ref, actual = (median(times[k][1:]) for k in ("full", "route"))

    def accuracy(rows, field="label"):
        return sum(r[field] == r["truth"] for r in rows) / len(rows)

    agreement = sum(x["label"] == y["label"] for x, y in zip(full, route)) / len(route)
    report = dict(
        clips=len(route),
        audio=accuracy(route, "audio"),
        full=accuracy(full),
        route=accuracy(route),
        agreement=agreement,
        ms=times,
        full_calls=5 * len(route),
        route_calls=sum(r["calls"] for r in route),
        saved=1 - actual / ref,
        cold_estimate=1 - (startup + actual) / (startup + ref),
    )
    report["passed_time"] = report["saved"] >= 0.25
    report["passed_quality"] = (
        agreement >= 0.95 and report["full"] - report["route"] <= 0.05 + 1e-10
    )
    print(task, report, flush=True)
    return dict(summary=report, first=records)


def run(root, out, eager):
    out.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    model = Clip(root)
    startup = round(1000 * (perf_counter() - start), 2)
    config = {task: fit(model, root, task) for task in TASKS}
    (out / "audio.json").write_text(json.dumps(config, indent=2) + "\n")
    result = dict(init_ms=startup, python=platform.python_version(), tasks={})
    for task, names in TASKS.items():
        inputs = [
            (path.name, i, path.read_bytes())
            for i, name in enumerate(names)
            for path in sorted((root / "val" / name).glob("*.mp4"))
        ]
        assert len(inputs) == 20
        result["tasks"][task] = evaluate(model, config, task, inputs, startup, eager)
        (out / "timing.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    run(args.root, args.out, args.eager)
