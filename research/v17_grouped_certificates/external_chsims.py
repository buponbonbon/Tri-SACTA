"""Blocked external audiovisual sentiment experiment on the checked CH-SIMS release."""

import argparse
import csv
import hashlib
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bounds import FIXED, policy_payoffs
from har_experiment import train_predictions
from simulation import report_at
from stream_certificate import METHODS
from transport import certify_transport


RELEASE_SHA256 = "c9e20c13ec0454d98bb9c1e520e490c75146bfa2dfeeea78d84de047dbdd442f"
METADATA_REVISION = "b1c55d5b49497ebf53a39eac6d14e35fafc26ebe"
COSTS = (.02, .08)
MARGIN = .01


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**22), b""):
            sha.update(chunk)
    return sha.hexdigest()


class ArrayUnpickler(pickle.Unpickler):
    _allowed = {
        ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
        ("numpy.core.multiarray", "scalar"): np.core.multiarray.scalar,
        ("numpy.core.numeric", "_frombuffer"): np.core.numeric._frombuffer,
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
    }

    def find_class(self, module, name):
        if (module, name) not in self._allowed:
            raise pickle.UnpicklingError(f"Unexpected global {module}.{name} in released data")
        return self._allowed[module, name]


def pool(frames, lengths):
    x = np.asarray(frames)
    lengths = np.asarray(lengths, dtype=int)
    if x.ndim != 3 or lengths.shape != (len(x),) or np.any((lengths < 0) | (lengths > x.shape[1])):
        raise ValueError("Incompatible frame or reported length arrays")
    features = np.empty((len(x), x.shape[-1]))
    num_nonfinite, empty = 0, 0
    for i, (sample, length) in enumerate(zip(x, lengths)):
        observed = sample[:length]
        finite = np.isfinite(observed)
        sums = np.where(finite, observed, 0).sum(axis=0, dtype=float)
        valid = finite.sum(axis=0)
        num_nonfinite += int(finite.size - finite.sum())
        empty += int(not length)
        features[i] = np.divide(sums, valid, out=np.zeros_like(sums), where=valid > 0)
    return features, {"non_finite_frames_values": num_nonfinite, "zero_length_records": empty}


def load_release(features, metadata):
    if digest(features) != RELEASE_SHA256:
        raise ValueError("Feature digest does not match the official MMSA release")
    metadata_rows = {}
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            video, clip, label, split = row[0], row[1], float(row[3]), row[-1]
            key = video + "$_$" + clip
            if key in metadata_rows:
                raise ValueError("Duplicated metadata identity")
            metadata_rows[key] = (video, label, split)
    with features.open("rb") as stream:
        data = ArrayUnpickler(stream).load()
    ids, a, v, y, quality, seen = [], [], [], [], {}, set()
    for official in ("train", "valid", "test"):
        split = data[official]
        keys = [str(x) for x in split["id"]]
        if len(set(keys)) != len(keys) or seen.intersection(keys):
            raise ValueError("Repeated feature row identity")
        seen.update(keys)
        target = np.asarray(split["regression_labels"]).reshape(-1)
        identities = [metadata_rows[key] for key in keys]
        if not all(split_name == official for _, _, split_name in identities):
            raise ValueError("Feature IDs disagree with the release split metadata")
        np.testing.assert_allclose(target, [label for _, label, _ in identities], atol=1e-6)
        acoustic, a_stats = pool(split["audio"], split["audio_lengths"])
        visual, v_stats = pool(split["vision"], split["vision_lengths"])
        ids.extend(video for video, _, _ in identities)
        a.extend(acoustic)
        v.extend(visual)
        y.extend(target)
        quality[official] = {"audio": a_stats, "vision": v_stats}
    if seen != set(metadata_rows) or len(y) != len(metadata_rows):
        raise ValueError("Feature table and metadata have different sizes")
    y, ids = np.asarray(y), np.asarray(ids)
    polarity = np.abs(y) > 1e-8
    return ids[polarity], np.asarray(a)[polarity], np.asarray(v)[polarity], (y[polarity] > 0).astype(int), quality


def block_key(group):
    return hashlib.sha256(f"tri-sacta-v17-chsims:{group}".encode()).hexdigest()


def fit_modal(x, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000)).fit(x, y)


def empirical_groups(groups, y, a, v, emitted):
    joint = np.zeros((len(emitted), 2, 2, 2), dtype=int)
    for i, group in enumerate(emitted):
        mask = groups == group
        np.add.at(joint[i], (y[mask], a[mask], v[mask]), 1)
    return joint


def average_by_group(value, groups, order):
    return float(np.mean([value[groups == k].mean() for k in order]))


def paired_accuracy_bootstrap(candidate, baseline, groups, order):
    mean = np.array([(candidate[groups == k].astype(float) - baseline[groups == k]).mean() for k in order])
    rng = np.random.default_rng(20261208)
    distributions = mean[rng.integers(0, len(mean), (10_000, len(mean)))].mean(axis=1)
    return {"observed": float(mean.mean()), "interval_95": np.quantile(distributions, [.025, .975]).tolist()}


def run(features, metadata):
    groups, acoustic, visual, y, quality = load_release(features, metadata)
    videos = sorted(set(groups), key=block_key)
    if len(videos) != 60:
        raise ValueError("Expected 60 CH-SIMS source videos in the polarity subset")
    train_ids, heldout = videos[:40], videos[40:]
    training = np.isin(groups, train_ids)
    testing = np.isin(groups, heldout)
    if np.any(training & testing) or not np.all(training | testing):
        raise ValueError("Source-video split is not a partition")
    a_model = fit_modal(acoustic[training], y[training])
    v_model = fit_modal(visual[training], y[training])
    a = a_model.predict(acoustic)
    v = v_model.predict(visual)
    joint_train = np.zeros((2, 2, 2), dtype=int)
    np.add.at(joint_train, (y[training], a[training], v[training]), 1)
    models = train_predictions(joint_train, np.bincount(y[training]).argmax())
    combined = np.concatenate((acoustic, visual), axis=1)
    early = fit_modal(combined[training], y[training]).predict(combined)
    policies = {
        "stop": np.full(len(y), models["root"][0, 0]), "acoustic": models["a"][a, v],
        "visual": models["v"][a, v], "two_signal": models["av"][a, v], "early_fusion": early,
    }
    # When a stratum is novel, report the inherited modal-lookup fallback
    # separately from the independently fit logistic reference.
    accuracy = {method: average_by_group(pred == y, groups, heldout) for method, pred in policies.items()}
    early_gain = {
        name: paired_accuracy_bootstrap(
            early[testing] == y[testing], pred[testing] == y[testing], groups[testing], heldout,
        )
        for name, pred in policies.items() if name != "early_fusion"
    }
    joint = empirical_groups(groups, y, a, v, heldout)
    mass = joint.sum(axis=(1, 2, 3))
    full = (joint / mass[:, None, None, None]).mean(axis=0)
    # Two distinct unpaired video streams and one paired stream.
    cycle = (np.arange(len(joint)) % 5)
    a_counts = joint[np.isin(cycle, (0, 2))].sum(axis=3)
    v_counts = joint[np.isin(cycle, (1, 3))].sum(axis=2)
    paired = joint[cycle == 4]
    assessments = []
    for cost in COSTS:
        u = policy_payoffs(models, 2, cost)
        scores = u.reshape(len(u), -1) @ full.ravel()
        robust = certify_transport(full.sum(axis=2), full.sum(axis=1), u, FIXED)
        fixed_score = scores[list(FIXED)].max()
        assessments.append({
            "cost": cost, "situational_margin": MARGIN,
            "full_joint_paired_gain": float(scores.max() - fixed_score),
            "full_joint_best_fixed": float(fixed_score),
            "full_joint_optimal_adaptive": float(scores.max()),
            "empirical_panel_identified_range": [robust.lower, robust.upper],
            "empirical_panel_robust_gain": robust.deployable,
            "early_fusion_utility": accuracy["early_fusion"] - 2 * cost,
            "methods": {m: report_at(a_counts, v_counts, paired, u, full, MARGIN, m) for m in METHODS},
        })
    return {
        "dataset": "CH-SIMS original", "release_sha256": RELEASE_SHA256,
        "metadata_revision": METADATA_REVISION, "metadata_sha256": digest(metadata),
        "quality": quality, "train_videos": train_ids, "heldout_videos": heldout,
        "polarity_rows": len(y), "train_rows": int(training.sum()), "heldout_rows": int(testing.sum()),
        "sources_both_train_test": int(len(set(train_ids) & set(heldout))),
        "stream_groups": {"a": len(a_counts), "v": len(v_counts), "paired": len(paired)},
        "group_weighted_accuracy": accuracy, "early_fusion_accuracy_deltas": early_gain,
        "assessments": assessments,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.features, args.metadata)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k not in ("train_videos", "heldout_videos")})


if __name__ == "__main__":
    main()
