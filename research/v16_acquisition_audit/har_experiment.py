"""Run the predeclared public, subject-disjoint sensor experiment."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from bounds import FIXED, POLICIES, Margins, Policy, certify, gains_at, policy_payoffs


SOURCE = "https://raw.githubusercontent.com/Coursera2015/UCI-HAR-Dataset"
REVISION = "2cc209ec7175935bfaa27d77e8d792b5da45a2df"
BLOBS = {
    "X_test.txt": "14a4409a7ab6fe9b873015d87b720ef716b04363",
    "X_train.txt": "8b6911d161333f14b6550c5b4737b94853d5d04b",
    "features.txt": "2e0af2d46c80b392c5647626ab78276e02b021d7",
    "subject_test.txt": "fc57b3d7b5b34fd6b4ea12fefa5fe1b26427e5c3",
    "subject_train.txt": "ae745467665ef06918ee39dbfcfcc406c1a20a90",
    "y_test.txt": "e314f2b7e646b13411a8b78b2aa25b92ef1349f1",
    "y_train.txt": "6ff495a02c8d78aacf3ffade7c31846c5e5a3cac",
}
COSTS = (0.0, 0.01, 0.03, 0.05)
LABELS = 6
CONTEXTS = 4
METHODS = ("robust", "independence", "lookahead", "fixed", "greedy")


def data_file(cache, file_name):
    path = cache / file_name
    if path.exists():
        payload = path.read_bytes()
    else:
        with urllib.request.urlopen(f"{SOURCE}/{REVISION}/data/{file_name}", timeout=60) as res:
            payload = res.read()
    header = f"blob {len(payload)}\0".encode()
    checksum = hashlib.sha1(header + payload, usedforsecurity=False).hexdigest()
    if checksum != BLOBS[file_name]:
        raise ValueError(f"Git blob hash mismatch for {file_name}")
    if not path.exists():
        path.write_bytes(payload)
    return path


def load_split(cache, split):
    x = np.loadtxt(data_file(cache, f"X_{split}.txt"))
    y = np.loadtxt(data_file(cache, f"y_{split}.txt"), dtype=int) - 1
    subjects = np.loadtxt(data_file(cache, f"subject_{split}.txt"), dtype=int)
    if x.shape != (len(y), 561) or y.shape != subjects.shape or np.any((y < 0) | (y >= LABELS)):
        raise ValueError(f"Unexpected feature, label or subject table in {split}")
    return x, y, subjects


def discretize(train, test, names):
    base = [names.index(f"tBodyAcc-mean()-{axis}") for axis in "XYZ"]
    accel = [i for i, name in enumerate(names) if "Acc" in name and i not in base]
    gyro = [i for i, name in enumerate(names) if "Gyro" in name]
    for features, quantiles in ((base, [0.25, 0.5, 0.75]), (accel, [0.5]), (gyro, [0.5])):
        scaler = StandardScaler()
        normalized = scaler.fit_transform(train[:, features])
        encoder = PCA(n_components=1, svd_solver="full").fit(normalized)
        train_score = encoder.transform(normalized).ravel()
        threshold = np.quantile(train_score, quantiles)
        test_score = encoder.transform(scaler.transform(test[:, features])).ravel()
        yield np.digitize(train_score, threshold), np.digitize(test_score, threshold)


def contingency(y, a, v):
    counts = np.zeros((LABELS, 2, 2))
    np.add.at(counts, (y, a, v), 1)
    return counts


def train_predictions(counts, global_label):
    root_votes = counts.sum(axis=(1, 2))
    root = root_votes.argmax() if root_votes.any() else global_label
    a_votes, v_votes = counts.sum(axis=2), counts.sum(axis=1)
    a = np.where(a_votes.sum(axis=0) > 0, a_votes.argmax(axis=0), root)[:, None]
    v = np.where(v_votes.sum(axis=0) > 0, v_votes.argmax(axis=0), root)[None, :]
    fallback = np.where(a_votes.sum(axis=0)[:, None] >= v_votes.sum(axis=0)[None, :], a, v)
    return {
        "root": np.full((2, 2), root),
        "a": np.broadcast_to(a, (2, 2)),
        "v": np.broadcast_to(v, (2, 2)),
        "av": np.where(counts.sum(axis=0) > 0, counts.argmax(axis=0), fallback),
    }


def panels(counts):
    return Margins(counts.sum(axis=(1, 2)), counts[:, 1, :].sum(axis=1), counts[:, :, 1].sum(axis=1))


def independent_overlap(margins):
    a, v, mass = margins.a_one, margins.v_one, margins.total
    return np.divide(a * v, mass, out=np.zeros_like(mass), where=mass > 0)


def greedy_policy(counts, utilities):
    root, a, v = [POLICIES.index(Policy(first)) for first in (None, 0, 1)]
    scores = [np.sum(counts * utilities[idx]) for idx in (root, a, v)]
    first = np.argmax(scores) - 1
    if first < 0:
        return root
    before = utilities[(a, v)[first]]
    after = utilities[POLICIES.index(Policy(first, (0, 1)))]
    accumulated = ((after - before) * counts).sum(axis=(0, 2 if first == 0 else 1))
    return POLICIES.index(Policy(first, tuple(np.flatnonzero(accumulated > 1e-12))))


def schedule_mixes(counts, utilities):
    if not counts.sum():
        return {name: np.eye(len(POLICIES))[0] for name in METHODS}
    counts = counts / counts.sum()
    margins = panels(counts)
    optimum, _ = gains_at(margins, utilities, counts[:, 1, 1])
    independent, _ = gains_at(margins, utilities, independent_overlap(margins))
    fixed = FIXED[optimum[list(FIXED)].argmax()]
    deterministic = (independent.argmax(), optimum.argmax(), fixed, greedy_policy(counts, utilities))
    robust = certify(margins, utilities).policy_mix
    return dict(zip(METHODS, [robust, *(np.eye(len(POLICIES))[i] for i in deterministic)]))


def analyze(cost, train_codes, test_codes, train_y, test_y, subjects):
    t0, a0, v0 = train_codes
    t1, a1, v1 = test_codes
    scores = {method: np.empty(len(test_y)) for method in METHODS}
    by_context = []
    for context in range(CONTEXTS):
        train = t0 == context
        test = t1 == context
        counts = contingency(train_y[train], a0[train], v0[train])
        predictions = train_predictions(counts, np.bincount(train_y).argmax())
        utility = policy_payoffs(predictions, LABELS, cost)
        mixes = schedule_mixes(counts, utility)
        for method, mix in mixes.items():
            rows = utility[:, test_y[test], a1[test], v1[test]]
            scores[method][test] = mix @ rows
        if not test.any():
            continue
        joint = contingency(test_y[test], a1[test], v1[test]) / test.sum()
        marg = panels(joint)
        cert = certify(marg, utility)
        _, realized = gains_at(marg, utility, joint[:, 1, 1])
        _, plug_in = gains_at(marg, utility, independent_overlap(marg))
        if not cert.deployable - 1e-8 <= cert.lower <= realized + 1e-8 <= cert.upper + 2e-8:
            raise AssertionError("Panel certificate does not bracket paired gain")
        by_context.append({
            "context": context, "rows": int(test.sum()), "lower": cert.lower, "upper": cert.upper,
            "paired_gain": realized, "independence_gain": plug_in, "deployable": cert.deployable,
        })
    averages = {
        key: sum(r[key] * r["rows"] for r in by_context) / len(test_y)
        for key in ("lower", "upper", "paired_gain", "independence_gain", "deployable")
    }
    subject_delta = {
        name: {int(s): np.mean((scores[name] - scores["greedy"])[subjects == s])
               for s in np.unique(subjects)}
        for name in ("lookahead", "robust")
    }
    subject_count = len(np.unique(subjects))
    draws = np.random.default_rng(20261208).integers(0, subject_count, size=(20_000, subject_count))
    bootstrap = {}
    for name, values in subject_delta.items():
        paired = np.array(list(values.values()))
        low, high = np.quantile(paired[draws].mean(axis=1), [.025, .975])
        bootstrap[name] = {"mean": np.mean(paired), "low_95": low, "high_95": high}
    return {
        "cost": cost, "identification": averages, "contexts": by_context,
        "test_utility": {name: np.mean(score) for name, score in scores.items()},
        "paired_subject_diffs_from_greedy": subject_delta,
        "exploratory_subject_bootstrap_from_greedy": bootstrap,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    train_x, train_y, train_subjects = load_split(args.cache, "train")
    test_x, test_y, test_subjects = load_split(args.cache, "test")
    train_ids, test_ids = (np.unique(subjects).tolist() for subjects in (train_subjects, test_subjects))
    if set(train_ids) & set(test_ids) or (len(train_ids), len(test_ids)) != (21, 9):
        raise ValueError("Expected the original subject-disjoint 21/9 split")
    names = [line.split()[1] for line in data_file(args.cache, "features.txt").read_text().splitlines()]
    train_codes, test_codes = zip(*discretize(train_x, test_x, names))
    report = {
        "dataset": "UCI HAR Using Smartphones",
        "mirror": SOURCE,
        "commit": REVISION,
        "git_blob_sha1": BLOBS,
        "train_rows": len(train_y), "test_rows": len(test_y),
        "train_subjects": train_ids, "test_subjects": test_ids,
        "cost_checks": [analyze(c, train_codes, test_codes, train_y, test_y, test_subjects) for c in COSTS],
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
