"""Apply V18 to the preserved source-video CH-SIMS split."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmark import METHODS, measures
from blocked import CELL_FRACTION, apply_scores, intersect, observations, score_limits, train_scores
from bounds import FIXED, policy_payoffs
from external_chsims import COSTS, MARGIN, block_key, empirical_groups, fit_modal, load_release
from har_experiment import train_predictions
from stream_certificate import Region, group_region


def replay(features, metadata, v17_result):
    groups, acoustic, visual, labels, _ = load_release(features, metadata)
    order = sorted(set(groups), key=block_key)
    train, heldout = order[:40], order[40:]
    if (train, heldout) != (v17_result["train_videos"], v17_result["heldout_videos"]):
        raise ValueError("The held-out release and video split must match V17")
    training = np.isin(groups, train)
    a = fit_modal(acoustic[training], labels[training]).predict(acoustic)
    v = fit_modal(visual[training], labels[training]).predict(visual)
    pilot = empirical_groups(groups, labels, a, v, train)
    joint = empirical_groups(groups, labels, a, v, heldout)
    pred = train_predictions(pilot.sum(axis=0), np.bincount(labels[training]).argmax())
    truth = (joint / joint.sum(axis=(1, 2, 3))[:, None, None, None]).mean(axis=0)
    cycle = np.arange(len(joint)) % 5
    a_panel = joint[np.isin(cycle, (0, 2))].sum(axis=3)
    v_panel = joint[np.isin(cycle, (1, 3))].sum(axis=2)
    paired = joint[cycle == 4]
    results = []
    for cost in COSTS:
        utility = policy_payoffs(pred, 2, cost)
        trained = train_scores(pilot, utility, FIXED)
        past = {}
        for n in (1, 2):
            aa, vv, pp = a_panel[:4*n], v_panel[:4*n], paired[:2*n]
            current = {}
            for mode in METHODS:
                if mode == "blocked_scores" and len(trained.directions):
                    base = group_region(aa, vv, pp, utility, FIXED, "betting_cells", .05 * CELL_FRACTION)
                    y = observations(aa, vv, pp[:n], trained)
                    extra = score_limits(y, trained.lower, trained.upper, .05 * (1 - CELL_FRACTION))
                    region = Region(np.vstack((base.matrix, trained.directions)), np.vstack((base.limits, extra)))
                else:
                    region = apply_scores(aa, vv, pp, utility, FIXED, trained, mode)
                if mode != "v17_cells":
                    region = intersect(past.get(mode), region)
                    past[mode] = region
                current[mode] = measures(region, utility, truth, MARGIN)
            results.append({"cost": cost, "blocks": n, "a_groups": len(aa), "v_groups": len(vv),
                            "paired_groups": len(pp), "methods": current})
    return {"release_sha256": v17_result["release_sha256"], "pilot_training_videos": len(train),
            "heldout_videos": len(heldout), "heldout_rows": int(np.isin(groups, heldout).sum()),
            "records": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--v17-evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.features, args.metadata, json.loads(args.v17_evidence.read_text()))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
