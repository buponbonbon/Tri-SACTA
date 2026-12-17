"""Recompute gate metrics and parity from both JSON logs, offline."""

import json
from pathlib import Path
from statistics import median


def verify(folder):
    inputs = json.loads((folder / "inputs.json").read_text())
    sources = [Path(f).name[:11] for f in inputs if f.endswith(".mp4")]
    assert len(sources) == len(set(sources)) == 80
    outputs = {}
    for record in ("timing", "lazy"):
        run = json.loads((folder / f"{record}.json").read_text())
        assert set(run["tasks"]) == {"target", "movement"}
        for name, task in run["tasks"].items():
            summary = task["summary"]
            full, route = (task["first"][k] for k in ("full", "route"))
            assert len(full) == len(route) == 20
            assert len({r["file"] for r in full}) == 20
            assert all(
                x["file"] == y["file"] and x["truth"] == y["truth"]
                for x, y in zip(full, route)
            )
            assert (
                sum(x["label"] == y["label"] for x, y in zip(full, route)) / 20
                == summary["agreement"]
            )
            for mode, rows in task["first"].items():
                signature = [
                    (r["file"], r["truth"], r["audio"], r["label"], r["calls"])
                    for r in rows
                ]
                assert outputs.setdefault((name, mode), signature) == signature
                assert sum(r["calls"] for r in rows) == summary[f"{mode}_calls"]
                assert sum(r["label"] == r["truth"] for r in rows) / 20 == summary[mode]
                assert len(summary["ms"][mode]) == 4
            baseline, routed = (median(summary["ms"][k][1:]) for k in ("full", "route"))
            assert 1 - routed / baseline == summary["saved"]
            assert (summary["saved"] >= 0.25) == summary["passed_time"]
            print(
                record,
                name,
                baseline,
                routed,
                round(summary["saved"] * 100, 2),
                summary["passed_quality"],
            )


if __name__ == "__main__":
    verify(Path(__file__).parent)
