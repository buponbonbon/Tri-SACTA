"""Paired wearable comparison and grouped certificate replay on UCI WISDM."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from benchmark import METHODS, measures
from blocked import apply_scores, intersect, train_scores
from bounds import FIXED, POLICIES, policy_payoffs
from external_chsims import digest, empirical_groups
from har_experiment import train_predictions
from stream_certificate import Region, panel_maps

RELEASE = "6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469"
COSTS = (0.02, 0.08)
DELTA = 0.01
NANOSECONDS = 1_000_000_000


def sensor_bins(archive, sensor, subject):
    name = f"wisdm-dataset/raw/phone/{sensor}/data_{subject}_{sensor}_phone.txt"
    with archive.open(name) as stream:
        raw = pd.read_csv(stream, names=["subject", "activity", "t", "x", "y", "z"],
                          on_bad_lines="error", dtype={"activity": str, "t": "Int64", "z": str})
    raw["z"] = pd.to_numeric(raw["z"].str.rstrip(";"), errors="coerce")
    valid = (
        raw["subject"].eq(subject) & raw["t"].notna() & raw["t"].gt(0)
        & raw["activity"].isin(list("ABCDEFGHIJKLMOPQRS"))
        & np.isfinite(raw[["x", "y", "z"]]).all(axis=1)
    )
    data = raw.loc[valid].sort_values("t", kind="stable").drop_duplicates("t")
    windows = {}
    for index, chunk in data.groupby(data["t"] // (5 * NANOSECONDS), sort=False):
        if len(chunk) < 60 or chunk["t"].iloc[-1] - chunk["t"].iloc[0] < 3 * NANOSECONDS:
            continue
        if chunk["activity"].nunique() != 1:
            continue
        xyz = chunk[["x", "y", "z"]].to_numpy()
        x = np.column_stack((xyz, np.linalg.norm(xyz, axis=1)))
        stats = np.concatenate((x.mean(axis=0), x.std(axis=0),
                                np.diff(np.quantile(x, [0.25, 0.75], axis=0), axis=0).ravel(),
                                np.sqrt(np.mean(np.diff(x, axis=0)**2, axis=0))))
        windows[int(index)] = (chunk["activity"].iloc[0], stats)
    return windows, int(len(raw) - len(data))


def make_bins(path):
    if digest(path) != RELEASE:
        raise ValueError("WISDM archive checksum did not match the pinned UCI release")
    records, exclusions, rejected_rows = [], [], 0
    with ZipFile(path) as outer, ZipFile(BytesIO(outer.read("wisdm-dataset.zip"))) as archive:
        for subject in range(1600, 1651):
            left, dropped_left = sensor_bins(archive, "accel", subject)
            right, dropped_right = sensor_bins(archive, "gyro", subject)
            rejected_rows += dropped_left + dropped_right
            rows = [(subject, int(left[i][0] in ("A", "B", "C")), left[i][1], right[i][1])
                    for i in sorted(left.keys() & right.keys()) if left[i][0] == right[i][0]]
            if len({row[1] for row in rows}) == 2:
                records.extend(rows)
            else:
                exclusions.append(subject)
    groups, outcome, a, v = zip(*records)
    return {"subject": np.asarray(groups), "y": np.asarray(outcome), "a": np.asarray(a),
            "v": np.asarray(v), "excluded": np.asarray(exclusions, dtype=int),
            "rejected_rows": np.array(rejected_rows)}


def subject_mean(values, subject):
    return np.stack([np.asarray(values)[subject == group].mean(axis=0) for group in np.unique(subject)])


def subject_weights(subject):
    _, inverse, sizes = np.unique(subject, return_inverse=True, return_counts=True)
    weights = 1. / sizes[inverse]
    return weights / weights.mean()


def hash_key(subject):
    return sha256(f"tri-sacta-v18-wisdm:{subject}".encode()).hexdigest()


def views(data):
    a, v = data["a"], data["v"]
    return a, v, np.column_stack((a, v))


def predictions(data, classifiers, root):
    a, v, av = [model.predict_proba(x)[:, 1] for model, x in zip(classifiers, views(data))]
    probability = np.stack((np.full(len(a), root, dtype=float), a, v, av))
    return probability, (probability > 0.5).astype(int)


def select_schedule(correct, acquired, subject, cost):
    return int(subject_mean((correct - cost * acquired).T, subject).mean(axis=0).argmax())


def gate_choice(predictions_at_cost, continue_mask, first):
    return (np.where(continue_mask, predictions_at_cost[3], predictions_at_cost[first]),
            1 + continue_mask.astype(int))


def confidence_gate(cal, test, cal_p, cal_preds, test_p, test_preds, cost):
    choices = [(cal_preds[i], np.full(len(cal["y"]), (0, 1, 1, 2)[i]), i, 0.) for i in range(4)]
    for first in (1, 2):
        for radius in np.linspace(0.025, 0.5, 20):
            pred, used = gate_choice(cal_preds, np.abs(cal_p[first] - 0.5) < radius, first)
            choices.append((pred, used, first, float(radius)))
    y, groups = cal["y"], cal["subject"]
    _, _, first, radius = max(choices, key=lambda rec: (subject_mean((rec[0] == y) - cost * rec[1], groups).mean(),
                                                       -subject_mean(rec[1], groups).mean()))
    if radius == 0:
        return test_preds[first], np.full(len(test["y"]), (0, 1, 1, 2)[first])
    return gate_choice(test_preds, np.abs(test_p[first] - 0.5) < radius, first)


def aaco_conditional(fit, cal, test, classifiers, test_preds, first):
    key = ("a", "v")[first - 1]
    other_key = ("v", "a")[first - 1]
    scaler = StandardScaler().fit(fit[key])
    neighbors = NearestNeighbors(n_neighbors=32, n_jobs=1).fit(scaler.transform(cal[key]))
    ids = neighbors.kneighbors(scaler.transform(test[key]), return_distance=False)
    improve = np.empty(len(test["y"]))
    for start in range(0, len(ids), 256):
        take = slice(start, start + 256)
        nearest = ids[take]
        one = np.repeat(test[key][take], nearest.shape[1], axis=0)
        two = cal[other_key][nearest.ravel()]
        paired_features = np.column_stack((one, two) if first == 1 else (two, one))
        full_preds = classifiers[2].predict(paired_features).reshape(nearest.shape)
        neighbor_labels = cal["y"][nearest]
        improve[take] = (full_preds == neighbor_labels).mean(axis=1) - (
            test_preds[first][take, None] == neighbor_labels).mean(axis=1)
    return improve


def catalog_calls(data, discrete, preds):
    a, v = discrete
    results = []
    for policy in POLICIES:
        if policy.first is None:
            results.append((preds["root"][a, v], np.zeros(len(a), dtype=int)))
            continue
        seen = discrete[policy.first]
        after = np.isin(seen, policy.continue_on)
        single = preds[("a", "v")[policy.first]][a, v]
        results.append((np.where(after, preds["av"][a, v], single), 1 + after.astype(int)))
    return np.array(results)


def describe_policies(choices, test, cost):
    groups, y = test["subject"], test["y"]
    outcome = {}
    reference_utility = subject_mean((choices["catalog_adaptive"][0] == y) - cost * choices["catalog_adaptive"][1], groups)
    rng = np.random.default_rng(20261809)
    resample = rng.integers(len(reference_utility), size=(10000, len(reference_utility)))
    for method, (prediction, sensors) in choices.items():
        accuracy = subject_mean(prediction == y, groups)
        count = subject_mean(sensors, groups)
        utility = accuracy - cost * count
        delta = reference_utility - utility
        band = np.quantile(delta[resample].mean(axis=1), (0.025, 0.975))
        outcome[method] = {"accuracy": float(accuracy.mean()), "sensors": float(count.mean()),
                           "utility": float(utility.mean()), "catalog_minus_method": float(delta.mean()),
                           "bootstrap_95": band.tolist(), "utility_by_subject": utility.tolist()}
    return outcome


def certificates(training, heldout, payoffs, cost):
    table = (heldout / heldout.sum(axis=(1, 2, 3))[:, None, None, None]).mean(axis=0)
    flat = table.ravel()
    matrix = np.vstack(panel_maps(table.shape))
    margin = matrix @ flat
    full = float((payoffs.reshape(len(payoffs), -1) @ flat).max()
                 - (payoffs[list(FIXED)].reshape(len(FIXED), -1) @ flat).max())
    empirical = measures(Region(matrix, np.column_stack((margin, margin))), payoffs, table, DELTA)
    train = train_scores(training, payoffs, FIXED)
    blocks = len(heldout) // 9
    slots = np.arange(9 * blocks) % 9
    a = heldout[:9 * blocks][slots < 4].sum(axis=3)
    v = heldout[:9 * blocks][(slots >= 4) & (slots < 8)].sum(axis=2)
    paired = heldout[:9 * blocks][slots == 8]
    nested, looks = {}, []
    for n in range(1, blocks + 1):
        methods = {}
        for method in METHODS:
            region = apply_scores(a[:4*n], v[:4*n], paired[:n], payoffs, FIXED, train, method, pilot_count=0)
            if method != "v17_cells":
                region = intersect(nested.get(method), region)
                nested[method] = region
            methods[method] = measures(region, payoffs, table, DELTA)
        looks.append({"blocks": n, "a_groups": 4*n, "v_groups": 4*n, "paired_groups": n, "methods": methods})
    return {"cost": cost, "full_catalog_gain": full, "empirical_panels": empirical, "looks": looks,
            "used_for_bands": 9*blocks}


def evaluate(data):
    order = sorted(np.unique(data["subject"]).tolist(), key=hash_key)
    splits = {"fit": order[:16], "calibration": order[16:24], "heldout": order[24:]}
    sub = {name: {k: data[k][np.isin(data["subject"], ids)] for k in ("a", "v", "y", "subject")}
           for name, ids in splits.items()}
    fit, cal, test = sub.values()
    classifiers = [HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, l2_regularization=1,
                                                  early_stopping=False, random_state=0).fit(
                       x, fit["y"], sample_weight=subject_weights(fit["subject"])) for x in views(fit)]
    root = int(subject_mean(fit["y"], fit["subject"]).mean() > 0.5)
    cal_p, cal_preds = predictions(cal, classifiers, root)
    test_p, test_preds = predictions(test, classifiers, root)
    cal_a, cal_v = cal_preds[1:3]
    test_a, test_v = test_preds[1:3]
    cal_hist = empirical_groups(cal["subject"], cal["y"], cal_a, cal_v, splits["calibration"])
    test_hist = empirical_groups(test["subject"], test["y"], test_a, test_v, splits["heldout"])
    cal_law = (cal_hist / cal_hist.sum(axis=(1, 2, 3))[:, None, None, None]).mean(axis=0)
    discrete = train_predictions(cal_law, root)
    cal_catalog = catalog_calls(cal, (cal_a, cal_v), discrete)
    test_catalog = catalog_calls(test, (test_a, test_v), discrete)
    heldout = []
    acquired = np.broadcast_to(np.array([0, 1, 1, 2])[:, None], cal_preds.shape)
    improved = {i: aaco_conditional(fit, cal, test, classifiers, test_preds, i) for i in (1, 2)}
    for cost in COSTS:
        utility = policy_payoffs(discrete, 2, cost)
        cal_catalog_utility = subject_mean(((cal_catalog[:, 0] == cal["y"]) - cost * cal_catalog[:, 1]).T,
                                           cal["subject"]).mean(axis=0)
        fixed_id = FIXED[int(cal_catalog_utility[list(FIXED)].argmax())]
        adaptive_id = int(cal_catalog_utility.argmax())
        best_continuous = select_schedule(cal_preds == cal["y"], acquired, cal["subject"], cost)
        single_accuracy = subject_mean((cal_preds[1:3] == cal["y"]).T, cal["subject"]).mean(axis=0)
        first = int(single_accuracy.argmax()) + 1 if best_continuous == 3 else best_continuous
        raw = {name: (test_preds[i], np.full(len(test["y"]), n)) for i, (name, n) in enumerate(
            [("root", 0), ("accel", 1), ("gyro", 1), ("early_fusion", 2)])}
        raw["continuous_fixed"] = tuple(raw.values())[best_continuous]
        raw["aaco"] = (gate_choice(test_preds, improved[first] > cost, first) if first else raw["root"])
        raw["entropy_gate"] = confidence_gate(cal, test, cal_p, cal_preds, test_p, test_preds, cost)
        raw["catalog_fixed"], raw["catalog_adaptive"] = test_catalog[fixed_id], test_catalog[adaptive_id]
        heldout.append({"cost": cost, "fixed_id": fixed_id, "adaptive_id": adaptive_id, "aaco_first": first,
                        "policies": describe_policies(raw, test, cost),
                        "certificates": certificates(cal_hist, test_hist, utility, cost)})
    return {"sha256": RELEASE, "subjects": splits, "excluded_subjects": data["excluded"].tolist(),
            "invalid_or_duplicate_rows": data["rejected_rows"].item(),
            "windows": {k: len(v["y"]) for k, v in sub.items()}, "results": heldout}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archive", type=Path)
    mode.add_argument("--bins", type=Path)
    parser.add_argument("--save-bins", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.bins:
        with np.load(args.bins, allow_pickle=False) as cached:
            data = dict(cached)
    else:
        data = make_bins(args.archive)
    if args.save_bins:
        np.savez_compressed(args.save_bins, **data)
    result = evaluate(data)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Completed", result["windows"], "excluded", result["excluded_subjects"])


if __name__ == "__main__":
    main()
