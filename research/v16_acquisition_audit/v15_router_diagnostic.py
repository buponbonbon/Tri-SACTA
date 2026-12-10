"""Exploratory paired utility reconstruction for the frozen V15 routers."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from mosei_experiment import BANKS, REVISION, SEEDS, development_labels, fetch


CELLS = {0: 5, 10: 11, 20: 17}
P6, P7 = 11, 12
NOMINAL_COST = np.array([1., np.nan, np.nan, 2.2, 2.3, np.nan, 3.5])
WEIGHT = .02


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(fetch("data/cmu_mosei/data_manifest.json"))
    canonical = json.loads(fetch("results/v15_r4/audit/canonical_cache_manifest.json"))
    artifacts = json.loads(fetch("results/v15_r4_2/closure/artifact_manifest.json"))["artifacts"]
    hashes = {item["path"]: item["sha256"] for item in artifacts}
    labels, groups = development_labels(manifest, canonical, "cal")
    results = []
    all_diffs = []
    for bank in BANKS:
        for seed in SEEDS:
            path = f"results/v15_r4_2/policies/primitives/{bank}_seed{seed}.npz"
            payload = fetch(path)
            if hashlib.sha256(payload).hexdigest() != hashes[path]:
                raise ValueError(f"Primitive hash mismatch: {path}")
            with np.load(io.BytesIO(payload), allow_pickle=False) as shard:
                for rtt, cell in CELLS.items():
                    key = f"w0_c{cell}"
                    pred = shard[f"{key}_preds"][[P6, P7]]
                    terminal = shard[f"{key}_subs"][[P6, P7]]
                    if pred.shape != (2, len(labels)) or np.any(~np.isin(pred, (0, 1, 2))):
                        raise ValueError(f"Unexpected CLEAN prediction array: {path} {key}")
                    cost = NOMINAL_COST[terminal]
                    if not np.array_equal(cost.astype(np.float16), shard[f"{key}_costs"][[P6, P7]]):
                        raise ValueError(f"Terminal subset cost fails check: {path} {key}")
                    value = (pred == labels) - WEIGHT * cost
                    delta = value[1] - value[0]
                    all_diffs.append(delta)
                    results.append({"bank": bank, "seed": seed, "rtt_ms": rtt,
                                    "paired_mean": np.mean(delta)})
    delta = np.mean(all_diffs, axis=0)
    _, video = np.unique(groups, return_inverse=True)
    n_groups = np.max(video) + 1
    counts = np.bincount(video)
    sums = np.bincount(video, weights=delta)
    choices = np.random.default_rng(20261208).integers(0, n_groups, (20_000, n_groups))
    bootstrap = sums[choices].sum(axis=1) / counts[choices].sum(axis=1)
    low, high = np.quantile(bootstrap, [.025, .975])
    args.output.write_text(json.dumps({
        "revision": REVISION, "split": "exposed development cal", "metric": "P7 minus P6 utility",
        "utterances": len(labels), "video_clusters": int(n_groups),
        "lambda": WEIGHT, "deadline_ms": 50, "budget": 3.5,
        "observed_delta": np.mean(delta), "exploratory_cluster_bootstrap_95": [low, high],
        "contexts": results,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
