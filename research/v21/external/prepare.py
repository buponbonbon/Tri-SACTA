"""Prepare model outputs for the external fixed-batch evaluation."""
import argparse
import csv
import hashlib
import re
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier


SOURCES = {
    357: ("occupancy+detection", "4ae3f46aa98eedff564a9f6924d1635173e2fd2c816004342a9be93076d3a81a"),
    366: ("activity+recognition+system+based+on+multisensor+data+fusion+arem",
          "a328bd9f4a4017546c2359b371c1a820441e9e83346922fde3c3b058c7209000"),
}


def archive(folder, dataset):
    slug, checksum = SOURCES[dataset]
    path = folder / f"{dataset}.zip"
    if not path.exists():
        url = f"https://archive.ics.uci.edu/static/public/{dataset}/{slug}.zip"
        with urlopen(url, timeout=90) as stream:
            content = stream.read()
        if hashlib.sha256(content).hexdigest() != checksum:
            raise ValueError(f"Unexpected download for {dataset}")
        path.write_bytes(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Unexpected archive at {path}")
    return ZipFile(path)


def features(values, window):
    """Group each channel's current value, rolling mean and spread together."""
    end = np.arange(1, len(values) + 1)
    start = np.maximum(end - window, 0)

    def rolling_mean(x):
        prefix = np.vstack([np.zeros(x.shape[1]), x.cumsum(axis=0)])
        return (prefix[end] - prefix[start]) / (end - start)[:, None]

    mean = rolling_mean(values)
    variance = np.maximum(rolling_mean(values**2) - mean**2, 0)
    grouped = np.stack([values, mean, np.sqrt(variance)], axis=2)
    return grouped.reshape(len(values), -1).astype(np.float32)


def occupancy(z):
    def read(file):
        # Files contain an extra row identifier before the timestamp.
        rows = csv.reader(z.read(file).decode().splitlines())
        next(rows)
        return np.array([row[2:] for row in rows], dtype=float)

    def pack(rows):
        return features(rows[:, [2, 0, 1, 3, 4]], 10), rows[:, 5].astype(int)

    first = read("datatest.txt")
    middle = read("datatraining.txt")
    last = read("datatest2.txt")
    assert (len(first), len(middle), len(last)) == (2665, 8143, 9752)
    fit = tuple(np.concatenate(arrays) for arrays in zip(pack(first), pack(middle[:-2600])))
    return [fit, pack(middle[-2600:]), *map(pack, np.split(last, 4))]


def arem(z):
    files = [p for p in z.namelist() if p.endswith(".csv")]
    classes = sorted({p.split("/")[0] for p in files})
    assert len(classes) == 7 and len(files) == 88
    groups = [[] for _ in range(5)]
    for label, name in enumerate(classes):
        paths = sorted((p for p in files if p.startswith(name + "/")),
                       key=lambda p: int(re.search(r'dataset(\d+)', p)[1]))
        for idx, path in enumerate(paths):
            rows = [re.split(r"[, ]+", line.strip().rstrip(","))
                    for line in z.read(path).decode().splitlines()
                    if line.strip() and not line.startswith("#")]
            values = np.array(rows, dtype=float)
            assert values.shape == (479 if path == "sitting/dataset8.csv" else 480, 7)
            group = max(0, idx - len(paths) + 5)
            groups[group].append((features(values[:, 1:], 40), np.full(len(values), label)))
    result = []
    for i, parts in enumerate(groups):
        x, y = [np.concatenate(v) for v in zip(*parts)]
        if i:
            order = np.random.default_rng([21113, i - 1]).permutation(len(y))
            x, y = x[order], y[order]
        result.append((x, y))
    return result


def fit_and_export(name, splits, width, output):
    train, labels = splits[0]
    cheap = ExtraTreesClassifier(n_estimators=64, min_samples_leaf=8, random_state=21110, n_jobs=1)
    trees = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=2, random_state=21111, n_jobs=1)
    forest = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, random_state=21112, n_jobs=1)
    cheap.fit(train[:, :width], labels)
    trees.fit(train, labels)
    forest.fit(train, labels)
    for model in [cheap, trees, forest]:
        assert np.array_equal(model.classes_, np.arange(len(model.classes_)))

    def predictions(x, truth):
        full = (trees.predict_proba(x) + forest.predict_proba(x)).argmax(1)
        return dict(x=x[:, :width], prob=cheap.predict_proba(x[:, :width]),
                    truth=truth, expensive=full)

    pilot = {"pilot_" + key: value for key, value in predictions(*splits[1]).items()}
    for i, split in enumerate(splits[2:], 1):
        record = predictions(*split)
        target = output / f"{name}_{i}.npz"
        np.savez_compressed(target, **pilot, **record)
        print(target.name, "fit", len(labels), "pilot", len(pilot["pilot_truth"]),
              "evaluation", len(record["truth"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.sources.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with archive(args.sources, 357) as z:
        fit_and_export("Occupancy", occupancy(z), 3, args.out)
    with archive(args.sources, 366) as z:
        fit_and_export("AReM", arem(z), 6, args.out)
