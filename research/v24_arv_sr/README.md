# V24 — Adaptive Rectifying Verification with Selective Release (`ARV-SR`)

Reproducible implementation, exact mathematical verification suite, real GPU Transformer cascade benchmarks, SOTA comparison scripts, and strict independent verifier for:

> **Selective-Release Verification for Model Cascades Under Distribution Shift** *(Target Venue: TMLR)*

> **Storage Policy:** This git branch (`research/v24-tmlr-arv-sr`) contains **only** code, locked protocols, exact proofs/tests, verification harnesses, and verified JSON benchmark outputs. All manuscript LaTeX/PDF files and vector figures are stored externally on Google Drive (`Tri-SACTA_Manuscripts/v24_TMLR_ARV_SR/`).

---

## Headline Verified Results (`verify_v24.py --strict` -> `PASS`)

| Benchmark Suite | `Uniform PPR` | `Spertus–Stark` | `V21 Static` | `LTT (i.i.d.)` | `SUPG` | `BARGAIN` | `ARV-SR-Anytime` (Thm 2) | **`ARV-SR-Exact` (Thm 3)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Clean 16 Corpora** (800 trials, Saved % / Breach) | 26.35 / 0.000 | 31.86 / 0.000 | 43.73 / 0.030 | 45.14 / **0.062** (max **1.00**) | 41.06 / 0.030 (max 0.12) | 35.66 / 0.003 | 34.96 / 0.003 | **42.92 / 0.034** |
| **Shift 10 Batches** (500 trials, Saved % / Breach) | 9.14 / 0.000 | 14.19 / 0.000 | 14.56 / 0.042 | 46.97 / **0.600** (max **1.00**) | 7.33 / 0.024 | 6.58 / 0.000 | 12.13 / 0.000 | **21.14 / 0.042** |
| **RTX 2050 GPU IMDB** ($N=2000$, Real Wall-Time %) | 1.90 | 15.94 | 41.59 | 51.23 | 45.91 (br 0.062) | 34.84 | 29.70 | **36.00** |
| **RTX 2050 GPU Yelp** ($N=2000$, Real Wall-Time %) | 4.95 | 17.31 | 43.29 | 51.97 | 47.36 (br 0.087) | 36.04 | 27.67 | **35.20** (br 0.050) |
| **RTX 2050 SST-2 → IMDB Shift** (Real Wall-Time %) | 1.90 | 16.86 | 41.58 | 26.32 | 45.91 (br 0.062) | 34.84 | 23.17 | **31.56** (br 0.050) |
| **RTX 2050 SST-2 → Yelp Shift** (Real Wall-Time %) | 4.95 | 18.35 | 43.28 | 34.31 | 47.36 (br 0.087) | 36.04 | 29.58 | **34.04** (br 0.025) |
| **RTX 2050 Multimodal VLM Macro (5)** (`SigLIP-Base → Large`, Wall-Time %) | 28.42 | 37.61 | 65.74 | 83.20 (**br 0.400**, **1.00** Art/Sketch) | 70.31 (br 0.025) | 52.06 | 37.99 (br 0.000) | **66.17 (br 0.045)** |

---

## Directory Contents (`research/v24_arv_sr/`)

- **Locked Governance & Audits:**
  - `G0_PRIOR_ART_AND_CLAIMS.md` — Pre-registered 13-paper method-level anti-overlap audit.
  - `PROTOCOL.md` & `protocol.sha256` — Locked `G0–G9` gate ladder and SHA-256 verification digest.
  - `G6_CLAIM_EVIDENCE_AUDIT.md` — 1-to-1 claim-to-artifact traceability ledger.
  - `G8_HOSTILE_TMLR_AUDIT.md` — Transparent hostile TMLR reviewer audit & readiness assessment.
- **Core Algorithms & Exact Tests:**
  - `arv_sr.py` — Theorem 1 sharp ceiling, One-Sided Kelly `AlphaWoRMartingale`, closed-form $O(1)$ Beta-Binomial WoR, exact $O(K\cdot(m+64)^2)$ discrete DP certifier (`Theorem 2`), `ARV-SR-Anytime`, and `ARV-SR-Exact` (`Theorem 3`).
  - `test_g1_exact_enumeration.py` — 8 exact non-MC mathematical tests (including exhaustive enumeration over all $2^{10}=1{,}024$ adversarial tapes and Proposition 1 constructive counterexample).
- **Benchmarks & Comparators:**
  - `datasets_v24.py` — Deterministic SHA-256 verified loader for all 16 tabular/sensor/vision corpora.
  - `baselines_v24.py` — Zero-strawman implementations of `Uniform_PPR`, `SpertusStark_GlobalSM`, `V21_StaticRanked`, `LTT_Calibration`, `SUPG_IS`, and `BARGAIN_Search`.
  - `g2_benchmark.py`, `g3_gpu_transformer_cascade.py`, `g3b_vlm_multimodal_cascade.py`, `g4_sota_showdown.py` — Full reproducible benchmark runners (tabular/sensor, GPU NLP Transformer, GPU Multimodal Vision-Language SigLIP).
  - `results_g2_algorithm_strength.json`, `results_g3_gpu_transformer.json`, `results_g3b_vlm_multimodal.json`, `results_g4_sota_showdown.json`, `results_g4_excess_and_ablation.json` — Locked verified outputs.
- **Independent Verification & Manuscript Exporters:**
  - `verify_v24.py` — Strict independent verifier (`--strict` -> `v24_verification_report.json`).
  - `make_figures_v24.py` & `export_latex_tables.py` — Programmatic figure and LaTeX table exporters writing solely to the external manuscript directory.

---

## Reproduction Commands

```powershell
# 1. Exact mathematical & exhaustive enumeration tests (Gate G1, ~10s)
python -m unittest -v research/v24_arv_sr/test_g1_exact_enumeration.py

# 2. Strict independent verification of all locked artifacts & invariants (Gate G5, ~15s)
python research/v24_arv_sr/verify_v24.py --strict

# 3. Full re-execution of benchmarks (optional — results already locked in JSON)
python research/v24_arv_sr/g2_benchmark.py
python research/v24_arv_sr/g3_gpu_transformer_cascade.py
python research/v24_arv_sr/g4_sota_showdown.py
```
