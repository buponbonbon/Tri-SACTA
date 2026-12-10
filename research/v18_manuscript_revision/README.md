# When Does Adaptive Sensing Pay?

| Deliverable | File |
| --- | --- |
| Main manuscript | [main.pdf](main.pdf) · [main.tex](main.tex) |
| References | [references.bib](references.bib) |
| Editable vector figures | [Pipeline](figures/pipeline.tex) · [Identification](figures/identification.tex) · [Simulation](figures/benchmark.tex) · [External evaluation](figures/external.tex) |
| Standalone LaTeX source package | [tri-sacta-v18-revised-source.zip](tri-sacta-v18-revised-source.zip) |

This revision brings the simulation controls, retrospective pairing
audits, CH-SIMS evidence and subject-held-out WISDM cohort into the main
manuscript alongside the proofs and protocols. The source archive includes
one LaTeX entry point, the bibliography and style, four editable TikZ
figures and the generated plot and table data. Use a TeX Live installation with
Latin Modern, natbib, TikZ, PGFPlots and latexmk.

## Build

    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

The paper is formatted as an anonymous manuscript. The submission files
for a specific journal will also need its author information and declarations.

## External comparison

The WISDM result assesses a two-sensor specialization of approximate
acquisition-conditioned oracle (AACO), an established baseline included in
KDD 2026 AFABench. It uses the same fitted terminal predictors as the
continuous-feature fixed and entropy-gated controls. This is an offline
cost-penalized comparison. The binary catalog has its own certificate in
the manuscript. Raw AACO policy utility and certificate interval width
are different outcomes. [Locked WISDM protocol](experiments/PROTOCOL.md) · [Per-subject and per-look evidence](evidence/wisdm.json)

The best catalog schedule uses the accelerometer alone at both tested
costs. AACO's observed utility difference changes sign across costs and
both exploratory bootstrap intervals include zero. All four confidence
procedures abstain at both costs on this WISDM split. [External results](main.pdf)

## Experimental records

| Question | Evidence and scope |
| --- | --- |
| Do blocked scores tighten gain intervals? | Matched V18 simulation on 108 known-law paths and four looks, with early losses and a near-threshold paired-score comparison. [Protocol](../v18_blocked_scores/PROTOCOL.md) · [Results](../v18_blocked_scores/evidence/benchmark.json) |
| Do group-aware controls cover the truth? | Earlier matched studies on 108 scalar and 72 vector paths include three concentration controls and the row-i.i.d. diagnostic. [Scalar](../v17_grouped_certificates/evidence/simulation.json) · [Vector](../v17_grouped_certificates/evidence/vector.json) · [Independent-panel calibration](../v16_acquisition_audit/evidence/panel_uncertainty.json) |
| How many pairs shrink finite-cohort bounds? | Budget curves for held-out UCI HAR subjects and reused CMU-MOSEI development predictions, with uniform, Fréchet and witness orderings. [HAR](../v16_acquisition_audit/evidence/har_pairing.json) · [MOSEI](../v16_acquisition_audit/evidence/mosei_pairing.json) |
| How many pairs reach a finite-cohort decision? | MHEALTH and Daily and Sports Activities compare decision-driven orderings with strong baselines. An exhaustive stress test checks worst-case ordering and a separate benchmark holds input pairs fixed to test exact solve times. [MHEALTH](../v16_acquisition_audit/evidence/decision_mhealth.json) · [DSA](../v16_acquisition_audit/evidence/decision_dsa.json) · [Minimax](../v16_acquisition_audit/evidence/decision_minimax.json) · [Runtime](../v16_acquisition_audit/evidence/decision_speed.json) |
| What happens on held-out groups? | Fully paired cohort utility and group confidence certificates on 20 CH-SIMS videos and 27 WISDM participants. [CH-SIMS](../v18_blocked_scores/evidence/chsims_replay.json) · [WISDM](evidence/wisdm.json) |

The V16 archive also contains [prototype checks](../v16_acquisition_audit/CLOSURE.md)
and the [historical V15 router analysis](../v16_acquisition_audit/evidence/v15_routers.json).

## Literature update

The literature check on 8 December 2026 covered the IJCAI 2026 proceedings,
KDD 2026 DOI metadata, and arXiv queries for active feature acquisition,
modality acquisition and anytime prediction-powered inference. The paper
uses the versions it links and identifies preprints in the bibliography.
Reviewed comparisons include the IJCAI survey, KDD AFABench, the November
2026 teacher and Bellman preprints, incomplete training data, conditional
calibration and the latest SemARC version found in that search.
[IJCAI survey](https://www.ijcai.org/proceedings/2026/0860) · [AFABench](https://doi.org/10.1145/3770855.3817493) · [Bibliography](references.bib)

## Reproduce the tables and data

From this folder in the full research workspace, use Python 3.10 with
NumPy 1.26.4, pandas 2.3.3, SciPy 1.15.3 and scikit-learn 1.7.2. Obtain
the checked archive from UCI. [WISDM release](https://doi.org/10.24432/C5HK59)

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    export PYTHONPATH=../v18_blocked_scores:../v17_grouped_certificates:../v16_acquisition_audit
    sha256sum -c evidence/wisdm-protocol.sha256
    ../../.venv/bin/python experiments/wisdm.py \
      --archive /path/to/wisdm-release.zip --output /tmp/wisdm-rebuilt.json
    cmp evidence/wisdm.json /tmp/wisdm-rebuilt.json
    python experiments/generate_tables.py

The renderer also reads the frozen simulation, retrospective audit and CH-SIMS outputs.
[Original V18 evidence](../v18_blocked_scores/CLOSURE.md) · [Original CH-SIMS evidence](../v17_grouped_certificates/evidence/chsims.json)
