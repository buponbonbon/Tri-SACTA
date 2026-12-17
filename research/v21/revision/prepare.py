"""Build the prespecified train, pilot and target predictions for two new corpora."""
import argparse
import hashlib
from pathlib import Path
import urllib.request
from zipfile import ZipFile

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split

SOURCES = {
    "bean": ("602/dry+bean+dataset.zip",
             "0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f"),
    "letter": ("59/letter+recognition.zip",
               "3b5f07a334697b6cace4fbae22940393a18fee596e73f68d97ce5973d52dc60f"),
}


def rows(name, folder):
    slug, checksum = SOURCES[name]
    archive = folder / (name + ".zip")
    if not archive.exists():
        with urllib.request.urlopen("https://archive.ics.uci.edu/static/public/" + slug,
                                    timeout=30) as stream:
            archive.write_bytes(stream.read())
    if hashlib.sha256(archive.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Unexpected checksum for {archive}")
    with ZipFile(archive) as source:
        if name == "letter":
            matrix = [r.split(",") for r in source.read("letter-recognition.data").decode().splitlines()]
            features, labels = [r[1:] for r in matrix], [r[0] for r in matrix]
        else:
            blob = source.read("DryBeanDataset/Dry_Bean_Dataset.arff").decode()
            matrix = [r.split(",") for r in blob.split("@DATA",1)[1].splitlines() if r.strip()]
            features, labels = [r[:-1] for r in matrix], [r[-1].strip() for r in matrix]
    return np.asarray(features, dtype=np.float32), np.unique(labels, return_inverse=True)[1]


def fit(name, folder):
    x, y = rows(name, folder)
    train, other = train_test_split(np.arange(len(y)), test_size=.5, stratify=y, random_state=22021)
    pilot, test = train_test_split(other, test_size=.6, stratify=y[other], random_state=22021)
    small, full = [ExtraTreesClassifier(n_estimators=128, min_samples_leaf=4,
                                        random_state=s, n_jobs=1) for s in (22022,22023)]
    small.fit(x[train,:4],y[train])
    full.fit(x[train],y[train])
    data = {}
    for prefix, ix in [('pilot_',pilot),('',test)]:
        data.update({prefix+'x':x[ix,:4], prefix+'truth':y[ix],
                     prefix+'prob':small.predict_proba(x[ix,:4]), prefix+'expensive':full.predict(x[ix])})
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    for key in SOURCES:
        np.savez_compressed(args.folder / (key + ".npz"), **fit(key,args.folder))
