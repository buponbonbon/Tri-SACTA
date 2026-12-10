"""Labeled sensor replay cases for the V16 decision experiment."""

import hashlib
import io
import urllib.request
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from bounds import FIXED, policy_payoffs
from decision import Case, Replay, counts
from har_experiment import LABELS, data_file, discretize, load_split, train_predictions


MHEALTH_URL = "https://archive.ics.uci.edu/static/public/319/mhealth+dataset.zip"
MHEALTH_SOURCE = "https://doi.org/10.24432/C5TW22"
HAR_SOURCE = "https://doi.org/10.24432/C54S4K"
DSA_SOURCE = "https://doi.org/10.24432/C5C59F"


def utilities_from_train(train, labels, test, class_count, cost):
    t, a, v = train
    utilities, models, fixed = {}, {}, {}
    for c in np.unique(test[0]):
        mask = t == c
        table = counts(labels[mask], a[mask], v[mask], class_count)
        predictions = train_predictions(table, np.bincount(labels, minlength=class_count).argmax())
        utility = policy_payoffs(predictions, class_count, cost)
        rank = np.einsum("pyav,yav->p", utility[list(FIXED)], table)
        utilities[int(c)], models[int(c)], fixed[int(c)] = utility, predictions, FIXED[rank.argmax()]
    return utilities, models, fixed


def demo_cases():
    predictions = {
        "root": np.zeros((2, 2), dtype=int), "a": np.ones((2, 2), dtype=int),
        "v": np.tile([0, 1], (2, 1)), "av": np.array([[1, 0], [0, 0]]),
    }
    utility = policy_payoffs(predictions, 2, .12)
    scenarios = (
        ("demo-retain", "Minh họa · Giữ lịch cố định", [10, 20, 0, 20, 20, 10, 20, 0]),
        ("demo-switch", "Minh họa · Chuyển sang thích ứng", [0, 30, 10, 10, 30, 0, 10, 10]),
    )
    for name, title, mass in scenarios:
        y, a, v = np.repeat(np.indices((2, 2, 2)).reshape(3, -1), mass, axis=1)
        yield Case(name, title, {0: utility}, np.zeros(len(y), dtype=int), y, a, v, .02, len(y),
                   "V16 finite construction", {0: predictions}, {0: 0}, .12)


def exact_demo_cases():
    for case in demo_cases():
        rows = np.arange(0, len(case.y), 5)
        yield replace(
            case, name=case.name.replace("demo", "exact"), title=f"{case.title} · kế hoạch hữu hạn",
            t=case.t[rows], y=case.y[rows], a=case.a[rows], v=case.v[rows], budget=len(rows),
        )


def har_cases(cache):
    train_x, train_y, _ = load_split(cache, "train")
    test_x, test_y, sub = load_split(cache, "test")
    names = [line.split()[1] for line in data_file(cache, "features.txt").read_text().splitlines()]
    train, test = zip(*discretize(train_x, test_x, names))
    for cost in (.005, .02, .05):
        utility, models, fixed = utilities_from_train(train, train_y, test, LABELS, cost)
        for margin in (.003, .01):
            name = f"har-{cost:.3f}-{margin:.3f}"
            yield Case(name, f"HAR phát triển · phí {cost:g} · ngưỡng {margin:g}",
                       utility, test[0], test_y, test[1], test[2], margin, 60, HAR_SOURCE, models, fixed, cost)


def get_mhealth(path):
    if not path.exists():
        with urllib.request.urlopen(MHEALTH_URL, timeout=90) as response:
            payload = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return path


def load_mhealth(path):
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    blocks, labels, participants = [], [], []
    # The published layout gives acceleration columns 1–3, 6–8 and 15–17.
    columns = (0, 1, 2, 5, 6, 7, 14, 15, 16, 23)
    with zipfile.ZipFile(path) as archive:
        files = archive.namelist()
        nested = next((f for f in files if f.lower().endswith(".zip")), None)
        data = zipfile.ZipFile(io.BytesIO(archive.read(nested))) if nested else archive
        for subject in range(1, 11):
            filename = f"mHealth_subject{subject}.log".lower()
            member = next(f for f in data.namelist() if f.split("/")[-1].lower() == filename)
            with data.open(member) as stream:
                xy = np.loadtxt(stream, usecols=columns)
            if not np.isfinite(xy).all() or not np.isin(xy[:, -1], np.arange(13)).all():
                raise ValueError(f"Unexpected MHEALTH values in {member}")
            split = np.r_[0, np.flatnonzero(np.diff(xy[:, -1])) + 1, len(xy)]
            for start, stop in zip(split[:-1], split[1:]):
                activity = int(xy[start, -1])
                if activity == 0:
                    continue
                length = 100 * ((stop - start) // 100)
                batch = xy[start:start + length, :-1].reshape(-1, 100, 3, 3)
                summary = np.concatenate((batch.mean(axis=1), batch.std(axis=1)), axis=2)
                blocks.extend(summary)
                labels.extend([activity - 1] * len(batch))
                participants.extend([subject] * len(batch))
        if data is not archive:
            data.close()
    return np.asarray(blocks), np.asarray(labels), np.asarray(participants), sha


def _fold_bins(features, training, testing):
    train, test = [], []
    for i, qs in enumerate(((.25, .5, .75), (.5,), (.5,))):
        scaler = StandardScaler()
        fitted = scaler.fit_transform(features[training, i])
        encoder = PCA(n_components=1, svd_solver="full").fit(fitted)
        projected = encoder.transform(fitted).ravel()
        edges = np.quantile(projected, qs)
        train.append(np.digitize(projected, edges))
        test.append(np.digitize(encoder.transform(scaler.transform(features[testing, i])).ravel(), edges))
    return train, test


def mhealth_cases(path):
    features, y, subject, sha = load_mhealth(path)
    cases = []
    for fold, start in enumerate(range(1, 11, 2), 1):
        testing = np.isin(subject, [start, start + 1])
        training = ~testing
        train, test = _fold_bins(features, training, testing)
        for cost in (.005, .02, .05):
            utility, models, fixed = utilities_from_train(train, y[training], test, 12, cost)
            for margin in (.003, .01):
                case_id = f"mhealth-{fold}-{cost:.3f}-{margin:.3f}"
                title = f"MHEALTH · người {start}–{start + 1} · phí {cost:g} · ngưỡng {margin:g}"
                cases.append(Case(case_id, title, utility, test[0], y[testing], test[1], test[2], margin,
                                  min(60, (int(testing.sum()) + 9) // 10), MHEALTH_SOURCE, models, fixed, cost))
    return cases, sha


def dsa_cases(path):
    columns = (0, 1, 2, 18, 19, 20, 36, 37, 38)
    features, labels, subjects = [], [], []
    with zipfile.ZipFile(path) as archive:
        for label, subject, segment in np.ndindex(19, 8, 60):
            filename = f"data/a{label + 1:02}/p{subject + 1}/s{segment + 1:02}.txt"
            with archive.open(filename) as stream:
                source = np.loadtxt(stream, delimiter=",", usecols=columns)
            if source.shape != (125, 9) or not np.isfinite(source).all():
                raise ValueError(f"Unexpected sensor segment: {filename}")
            xs = source.reshape(125, 3, 3)
            features.append(np.concatenate((xs.mean(axis=0), xs.std(axis=0)), axis=1))
            labels.append(label)
            subjects.append(subject)
    x, y, subject = np.asarray(features), np.asarray(labels), np.asarray(subjects)
    cases, excluded = [], []
    for fold in range(4):
        testing = subject // 2 == fold
        training = ~testing
        train, test = _fold_bins(x, training, testing)
        for cost in (.005, .02, .05):
            utility, models, fixed = utilities_from_train(train, y[training], test, 19, cost)
            stem = f"dsa-{fold + 1}-{cost:.3f}"
            case = Case(stem, "", utility, test[0], y[testing], test[1], test[2], 0.,
                        min(60, (int(testing.sum()) + 9) // 10), DSA_SOURCE, models, fixed, cost)
            # Only the starting unpaired-panel certificate sets the thresholds.
            starting = Replay(case, "uniform").history[-1]
            base = max(.001, starting["robust"])
            gap = starting["upper"] - base
            if gap < .001:
                excluded.append({"case": stem, "upper": starting["upper"], "robust": starting["robust"]})
                continue
            for fraction in (.25, .5, .75):
                margin = base + fraction * gap
                title = f"DSA · nhóm {fold + 1} · phí {cost:g} · ngưỡng {margin:.4f}"
                cases.append(replace(case, name=f"{stem}-{fraction:g}", title=title, margin=margin))
    return cases, hashlib.sha256(path.read_bytes()).hexdigest(), excluded
