"""Rebuild the four development cohorts with frozen V20 models."""
import argparse
from pathlib import Path
import numpy as np
from data import inputs, NAMES
from models import full, fit, load

def prepare(root, cache, out):
    cache.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    for name in NAMES:
        if not (cache / (name + ".pkl")).exists():
            fit(root, name, cache)
        model, x, z, y = load(cache, name)
        a, b, cy = inputs(root, name)[1]
        np.savez_compressed(out / name, prob=model["cheap"].predict_proba(x),
                            truth=y, expensive=full(model, x, z), x=x,
                            pilot_prob=model["cheap"].predict_proba(a),
                            pilot_expensive=full(model, a, b), pilot_truth=cy, pilot_x=a)

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for k in ("data","cache","out"):
        parser.add_argument("--"+k, type=Path, required=True)
    args=parser.parse_args()
    prepare(args.data,args.cache,args.out)
