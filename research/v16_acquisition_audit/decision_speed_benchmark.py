"""Matched timing and exact-value checks for the specialized certificate."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from bounds import FIXED, certify
from decision import Replay, decision
from decision_cases import dsa_cases, har_cases, mhealth_cases
from decision_speed import certify_fast


def samples(cases):
    seen = set()
    for case in cases:
        replay = Replay(case, "witness")
        for stage in ("initial", "terminal"):
            if stage == "terminal":
                while replay.advance():
                    pass
            entries = []
            for c, ctx in replay.contexts.items():
                limits = ctx.limits / ctx.size
                key = (ctx.utilities.tobytes(), limits.tobytes(),
                       ctx.margins.total.tobytes(), ctx.margins.a_one.tobytes(), ctx.margins.v_one.tobytes())
                if key not in seen:
                    seen.add(key)
                    entries.append((c, ctx, limits))
            if entries:
                yield replay, stage, entries


def compare(cohorts):
    measurements = []
    for dataset, cases in cohorts.items():
        for replay, stage, entries in samples(cases):
            fast_upper = fast_robust = 0.
            replaced = set()
            for context, ctx, limits in entries:
                replaced.add(context)

                def legacy():
                    return certify(ctx.margins, ctx.utilities, overlap_limits=limits)

                def specialized():
                    return certify_fast(ctx.margins, ctx.utilities, limits)

                functions = {"legacy": legacy, "fast": specialized}
                times, results = {}, {}
                for method in (("legacy", "fast") if len(measurements) % 2 == 0 else ("fast", "legacy")):
                    start = perf_counter_ns()
                    results[method] = functions[method]()
                    times[method] = (perf_counter_ns() - start) / 1_000_000
                old = results["legacy"]
                fast, path = results["fast"]
                np.testing.assert_allclose([fast.lower, fast.upper, fast.deployable],
                                           [old.lower, old.upper, old.deployable], atol=1e-8, rtol=0)
                mixture = fast.policy_mix
                if min(mixture) < -1e-9 or abs(sum(mixture) - 1) > 1e-9:
                    raise AssertionError("Infeasible probability mixture")
                slope = mixture @ ctx.slopes - ctx.slopes[list(FIXED)]
                offset = mixture @ ctx.intercept - ctx.intercept[list(FIXED)]
                minimum = offset + np.minimum(slope * limits[:, 0], slope * limits[:, 1]).sum(axis=1)
                np.testing.assert_allclose(minimum.min(), fast.deployable, atol=1e-8, rtol=0)
                measurements.append({"dataset": dataset, "case": replay.case.name, "context": context,
                                     "stage": stage, "path": path, "legacy_ms": times["legacy"],
                                     "fast_ms": times["fast"]})
                fast_upper += fast.upper
                fast_robust += fast.deployable
            fast_upper += sum(cert.upper for context, cert in replay.certificates.items() if context not in replaced)
            fast_robust += sum(cert.deployable for context, cert in replay.certificates.items() if context not in replaced)
            last = replay.history[-1]
            if last["state"] != decision(fast_upper, fast_robust, replay.case.margin, last["used"], replay.budget):
                raise AssertionError("Specialized LP changed the stop decision")
    legacy = np.array([x["legacy_ms"] for x in measurements])
    fast = np.array([x["fast_ms"] for x in measurements])
    savings = 1 - fast.sum() / legacy.sum()
    return {
        "verified_inputs": len(measurements), "paths": dict(Counter(m["path"] for m in measurements)),
        "legacy": {"total_ms": legacy.sum(), "median_ms": np.median(legacy), "p95_ms": np.quantile(legacy, .95)},
        "fast": {"total_ms": fast.sum(), "median_ms": np.median(fast), "p95_ms": np.quantile(fast, .95)},
        "relative_savings": savings, "runtime_win": bool(savings >= .30), "measurements": measurements,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--har", required=True, type=Path)
    parser.add_argument("--mhealth", required=True, type=Path)
    parser.add_argument("--dsa", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cohorts = {"har": list(har_cases(args.har)), "mhealth": mhealth_cases(args.mhealth)[0],
               "dsa": dsa_cases(args.dsa)[0]}
    result = compare(cohorts)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({name: values for name, values in result.items() if name != "measurements"})


if __name__ == "__main__":
    main()
