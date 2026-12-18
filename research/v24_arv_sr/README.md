# V24 — Adaptive Rectifying Verification with Selective Release (`ARV-SR`)

Reproducible implementation, exact mathematical verification suite, real GPU Transformer NLP & Vision-Language cascade benchmarks, SOTA comparison scripts, and strict independent verifier for:

> **Selective-Release Verification for Model Cascades Under Distribution Shift** *(Target Venue: TMLR)*

> **Storage Policy:** This git branch (`research/v24-tmlr-arv-sr`) contains **only** code, locked protocols, exact proofs/tests, verification harnesses, and verified JSON benchmark outputs. All manuscript LaTeX/PDF files and vector figures are stored externally on Google Drive (`Tri-SACTA_Manuscripts/v24_TMLR_ARV_SR/`).

---

## Headline Verified Results (`verify_v24.py --strict` -> `PASS`)

| Benchmark Suite | `Uniform PPR` | `Spertus–Stark` | `ARV-SR-Static` | `LTT (i.i.d.)` | `SUPG` | `BARGAIN` | `ARV-SR-Anytime` (Thm 2) | **`ARV-SR-Exact` (Thm 3)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Clean 16 Corpora** (500 fast / 50 seq, Saved % / Br.) | 26.36 / 0.000 | 31.62 / 0.000 | 43.33 / 0.024 | 45.14 / **0.062** (max **1.00**) | 41.05 / 0.032 (max **0.134**) | 35.78 / 0.006 | 35.11 / 0.000 | **42.49 / 0.034** |
| **Shift 10 Batches** (500 fast / 50 seq, Saved % / Br.) | 9.15 / 0.000 | 14.24 / 0.000 | 14.25 / 0.031 | 46.97 / **0.600** (max **1.00**) | 7.15 / 0.015 | 6.69 / 0.004 | 16.01 / 0.000 | **21.61 / 0.042** |
| **RTX 2050 GPU IMDB** ($N=2000$, 1,000 trials, Wall %) | 1.84 | 15.96 | 41.76 (br 0.034) | 51.23 | 47.89 (**br 0.072**) | 32.89 | 22.93 (br 0.000) | **34.36 (br 0.043)** |
| **RTX 2050 GPU Yelp** ($N=2000$, 1,000 trials, Wall %) | 4.86 | 16.93 | 42.81 (br 0.034) | 51.97 | 47.40 (**br 0.106**) | 35.62 | 22.76 (br 0.000) | **36.38 (br 0.040)** |
| **RTX 2050 SST-2 Val** ($N=600$, unseen val only, Wall %) | 5.29 | 3.58 | 23.55 (br 0.039) | 36.76 | 47.80 (**br 0.251**) | -0.71 | 4.62 (br 0.000) | **24.28 (br 0.050)** |
| **RTX 2050 SST-2 Val → IMDB** (1,000 trials, Wall %) | 1.88 | 14.78 | 41.69 (br 0.040) | 6.97 | 47.82 (**br 0.074**) | 32.50 | 21.20 (br 0.000) | **36.35 (br 0.028)** |
| **RTX 2050 SST-2 Val → Yelp** (1,000 trials, Wall %) | 4.97 | 17.65 | 42.57 (br 0.027) | 13.54 | 48.67 (**br 0.121**) | 35.42 | 24.59 (br 0.000) | **36.26 (br 0.038)** |
| **RTX 2050 Multimodal VLM Macro (5)** (`SigLIP-B→L`, 1,000 trials, Wall %) | 28.42 | 37.81 | 67.22 (br 0.024) | 83.20 (**br 0.400**, **1.00** Art/Sketch) | 70.95 (**0.080** Art, **0.073** Sketch) | 51.83 | 38.69 (br 0.000) | **65.85 (br 0.029)** |

---

## Directory Contents (`research/v24_arv_sr/`)

- **Locked Governance & Audits:**
  - `G0_PRIOR_ART_AND_CLAIMS.md` — Pre-registered 13-paper method-level anti-overlap audit.
  - `PROTOCOL.md` & `protocol.sha256` — Locked `G0–G9` gate ladder and SHA-256 verification digest.
  - `G6_CLAIM_EVIDENCE_AUDIT.md` — 1-to-1 claim-to-artifact traceability ledger.
  - `G8_HOSTILE_TMLR_AUDIT.md` — Transparent post-repair hostile TMLR audit & readiness assessment.
- **Core Algorithms & Exact Tests:**
  - `arv_sr.py` — Theorem 1 sharp ceiling, hedged Beta-Binomial WoR & One-Sided Kelly `AlphaWoRMartingale`, exact $O(|S|\cdot C^2)$ min-plus DP certifier (`Theorem 2`), `ARV-SR-Anytime`, and `ARV-SR-Exact` (`Theorem 3`).
  - `test_g1_exact_enumeration.py` — 8 exact non-MC mathematical tests (including exhaustive enumeration over all $2^{10}=1{,}024$ adversarial tapes and Proposition 1 constructive counterexample).
- **Benchmarks & Comparators:**
  - `datasets_v24.py` — Deterministic SHA-256 verified loader for all 16 tabular/sensor/vision corpora.
  - `baselines_v24.py` — Zero-strawman implementations of `Uniform_PPR`, `SpertusStark_GlobalSM`, `ARV-SR-Static` (`run_v21_static_ranked`), `LTT_Calibration`, `SUPG_IS`, and `BARGAIN_Search`.
  - `g2_benchmark.py`, `g3_gpu_transformer_cascade.py`, `g3b_vlm_multimodal_cascade.py`, `g4_sota_showdown.py` — Full reproducible benchmark runners (tabular/sensor, GPU NLP Transformer, GPU Multimodal Vision-Language SigLIP, and `Exp 4D` budget sensitivity).
  - `results_g2_algorithm_strength.json`, `results_g3_gpu_transformer.json`, `results_g3b_vlm_multimodal.json`, `results_g4_sota_showdown.json`, `results_g4_excess_and_ablation.json` — Locked verified outputs.
- **Independent Verification & Manuscript Exporters:**
  - `verify_v24.py` — Strict independent verifier (`--strict` -> `v24_verification_report.json`).
  - `make_figures_v24.py` & `export_latex_tables.py` — Programmatic figure (`figure1..4`, `figureS1..S3`) and LaTeX table exporters writing solely to the external manuscript directory.

---

## Reproduction Commands

```powershell
# 1. Exact mathematical & exhaustive enumeration tests (~17s)
python -m unittest -v research/v24_arv_sr/test_g1_exact_enumeration.py

# 2. Strict independent verification of all locked artifacts & invariants (~20s)
python research/v24_arv_sr/verify_v24.py --strict
```
