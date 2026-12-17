# The Cost of Verifying Early Exits

The revised manuscript links the count ceiling to an audited video batch.
See [video replay](video/README.md) and the exploratory [PPR comparator](v23/README.md).

See [V23 external evaluation](v23/README.md), [overlap review](v23/OVERLAP.md) and [V22 solver](v22/README.md).

V21 studies how much a system can save when its cheap predictions are
available and its full predictions must be purchased. The paper derives a
sharp ceiling for a fixed batch, evaluates a pilot-planned audit on six
datasets and tests an early-exit decoder on raw videos.

## ESWA revision

The revised manuscript adds a sharp tape-specific bound and two new
independent holdouts. See the [revision report](revision/README.md),
[format verification](submission/ESWA-Format.md) and the editable
[highlights](submission/Highlights.docx).

## Original V21 results

- [Manuscript](paper/main.pdf) and [source](paper/main.tex)
- [Per-batch comparison](results.csv), [evaluation protocol](PROTOCOL.md)
  and [novelty review](PRIOR_ART.md)
- [Video benchmark and local upload app](video/README.md)

| Acceptance criterion | Result |
|---|---|
| Six datasets and two new datasets | Six datasets, including seven batches from UCI Occupancy and AReM |
| Best matched control under a 20% sampling cap | Ten controls, including learned ranking, rank-based reuse and fixed-size targeted sampling |
| Gain at least five points on three datasets and five of seven new batches | Zero datasets and zero new batches. Four Occupancy batches have only 4.24–4.77 points of headroom under the sharp risk ceiling |
| Exact per-batch risk at most 5% for exceeding 2% disagreement | All eleven batches for the planned rule. The guarantee is over the audit draw |
| Video savings at least 25% on two tasks | 37.91% and 36.18% with early decoder termination, both using Kinetics-mini. Eager decoding saved 14.80% and 17.61% |
| Same held-out predictions as five-frame video reference | 40/40, with 37/40 correct against the ground truth. The video gate uses a heuristic margin on two binary tasks |
| Reproducible method, costs and claims | The finite-batch expectation and sharp ceiling pass exact enumeration checks. Physical execution verifies distinct full calls on the four original tasks. Replay code returns every planned and follow-up result |

The literature has substantial precedents for sampling, reuse, predictive
routing and statistical certification. The manuscript focuses on the sharp
bound under adaptive transcript-only access and an exact savings calculation
for planning. The published ESWA paper by Li and Pei was checked at the
bibliographic level. Full-method overlap remains unresolved.

## Run the video app

See [the video instructions](video/README.md). The local server uses a
CPU-compatible quantized CLIP release, a trained audio score and up to five
frames per 10-second window. Original videos and model weights are fetched
from their providers. The browser shows decisions, timing and comparison
with five-frame fusion and can export JSON.

## Reproduce the audit study

From this directory, use Python 3.10 and the requirements under support/v20.
Use a separate Python 3.12 environment for the video lab.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r support/v20/requirements.txt
    export PYTHONPATH="$PWD/support/v20"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    sha256sum -c plan.sha256 followup.sha256
    python -m unittest test_plan
    python report.py
    python video/verify.py

The V20 source under support/v20 rebuilds the original four benchmark
models. Obtain the source inputs described in [the dataset instructions](support/v20/README.md).
The outputs below go to scratch directories. The full-input predictions
are the replay oracle and original labels are used only for scoring.
Use locally created model caches.

    python prepare.py --data /tmp/v21inputs --cache /tmp/v21cache --out /tmp/v21data
    python external/prepare.py --sources /tmp/v21src --out /tmp/v21data
    python run.py /tmp/v21data --output /tmp/v21results
    diff -qr evidence /tmp/v21results
    python refine.py /tmp/v21data --out /tmp/v21refined.json
    cmp refined.json /tmp/v21refined.json
    python sparse.py /tmp/v21data /tmp/v21cache > /tmp/v21sparse.json
    cmp sparse.json /tmp/v21sparse.json

SAMPLE-CORRECTION.md describes the paired simulation update. Timings vary
with host load. The video benchmark measures decoding through prediction
from bytes already in memory. External audit batches use prepared features.
The deterministic means compare loaded reference models and leave pilot
collection costs to the sensitivity formula in the manuscript.

To rebuild the paper, run latexmk -pdf -interaction=nonstopmode
-halt-on-error main.tex from paper/. The Elsevier class and style come
from the included unmodified CTAN distribution.
