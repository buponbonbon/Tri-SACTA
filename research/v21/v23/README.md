# V23 external evaluation

The [protocol](PROTOCOL.md), input hashes and V22 solver were committed in
00fb236 before fitting. This is a local lock, not a public preregistration.
From research/v21 with Python 3.12, NumPy 2.3.5, SciPy 1.17.0,
scikit-learn 1.8.0 and gzip, run

    export OPENBLAS_NUM_THREADS=1
    sha256sum -c v23/lock.sha256
    python v23/check.py
    python v23/run_external.py /tmp/tri-v23
    python v23/check.py

The first check only needs the stored pilot rates and block histograms.
The run downloads the five UCI files and verifies the bytes. The check
recomputes the three policies, checks all 51 totals per policy, and
independently bounds the pilot objective using the dual. The metric rows
are single, grouped and sequential. Columns give test savings in percent,
pilot expected skips in calls, max breach probability and max expected excess.

Implementation note: an initial assertion incorrectly ordered single
and grouped objectives. It stopped on the first split. Only sequential
contains both classes. We corrected the assertion without changing the
protocol, designs, seeds, or thresholds. The dual check was added after fitting.

| Comparator | Gain by seed (pp) | Macro gain | Wins | Gate |
|---|---|---:|---:|---|
| Randomized single | 0.426, 0.434, 0.451 | 0.437 | 4/5 | failed (1 pp) |
| Every five | 0.624, 0.602, 0.566 | 0.597 | 5/5 | passed (0.25 pp) |

Each seed produces 144 blocks. Leave-one-dataset-out ranges are
0.055–0.546 and 0.496–0.710 pp respectively. There is no independent
replication of the exploratory effect size. These classifiers simulate
feature acquisition. Query savings do not establish latency savings.
See [overlap review](OVERLAP.md) for scope.
