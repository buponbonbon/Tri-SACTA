# ARV-SR: Distribution-Free Verification for Shifted Model Cascades

Official reproducible code, exact exhaustive non-Monte Carlo verification suite (12 proofs), real GPU NLP, Vision-Language, and Generative LLM cascade benchmarks, and independent strict verification harness for:

> **ARV-SR: Distribution-Free Verification for Shifted Model Cascades**  
> Tran An Khang — FPT University, Ho Chi Minh City, Vietnam

---

## Core Theoretical & Algorithmic Components

- **Theorem 1 (`arv_sr.py:sharp_ceiling`):** Exact finite-batch information-theoretic converse and batch-size phase transition $\bar{S}(N, m, \alpha)$ attained by hypergeometric mixing (proving small-batch collapse $\mathbb{E}_{\mathbf{0}}[S] \le \alpha N$ whenever $m=0$).
- **Proposition 1 (`test_g1_exact_enumeration.py`):** Constructive counterexample showing that adaptive post-rectification continuation at unadjusted $\alpha$ violates risk ($0.75 > 0.50$).
- **Theorem 2 (`arv_sr.py:run_arv_sr` — `ARV-SR-Anytime`):** Simultaneous $2^K$-subset anytime-valid selective release via exact $O(|S|\cdot C^2)$ min-plus dynamic programming integrating arbitrary non-decreasing tail penalties $\psi(R_\tau)$ over stratum-wise without-replacement (WoR) test supermartingales.
- **Lemma 1 & Theorem 3 (`arv_sr.py:run_arv_sr_exact` — `ARV-SR-Exact`):** Two-stage conditional exact selective release via a stratified Stage-1 scout ($\mathcal{F}_1$) and fresh Stage-2 uniform WoR hypergeometric rank-crossing, eliminating $2^K$ union-bound overhead across all $f \in \{0,1\}^N$.
- **Theorem 4 (`arv_sr_continuous.py:run_arv_sr_anytime_continuous` — `ARV-SR-Anytime-Cont`):** Exact zero-discretization-error continuous anytime min-plus DP for bounded losses $\ell_i \in [0,1]$ via closed-form analytic interval minimization of Continuous ALPHA-WoR martingales.
- **Lemma 2 & Theorem 5 (`arv_sr_continuous.py:run_arv_sr_exact_continuous` — `ARV-SR-Exact-Cont`):** Two-stage continuous Hinge-Hypergeometric rank-crossing via WoR convex-order extremality and integer-knot hinge tail bounds.

---

## Headline Verified Results (`verify_v24.py --strict` -> `PASS`)

### 1. Binary Cascades: Tabular, Shift, Real GPU NLP, and Real GPU VLM ($\varepsilon=0.02, \alpha=0.05$)

| Benchmark Suite | `Uniform PPR` | `Spertus-Stark` | `ARV-SR-Static` | `LTT (i.i.d.)` | `SUPG` | `BARGAIN` | `ARV-SR-Anytime` (Thm 2) | **`ARV-SR-Exact` (Thm 3)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Clean 16 UCI Corpora** (500 fast / 50 seq, Calls % / Br.) | 26.36 / 0.000 | 31.62 / 0.000 | 43.33 / 0.024 | 45.14 / **0.062** (max **1.00**) | 41.05 / 0.032 (max **0.134**) | 35.78 / 0.006 | 35.11 / 0.000 | **42.49 / 0.034** |
| **Shift 10 Batches** (500 fast / 50 seq, Calls % / Br.) | 9.15 / 0.000 | 14.24 / 0.000 | 14.25 / 0.031 | 46.97 / **0.600** (max **1.00**) | 7.15 / 0.015 | 6.69 / 0.004 | 16.01 / 0.000 | **21.61 / 0.042** |
| **GPU NLP: IMDB** ($N=2000$, 1,000 trials, Wall %) | 1.8 / 0.000 | 16.0 / 0.000 | 41.8 / 0.034 | 51.2 / 0.000 | 47.9 / **0.072** | 32.9 / 0.003 | 22.9 / 0.000 | **34.4 / 0.043** |
| **GPU NLP: Yelp** ($N=2000$, 1,000 trials, Wall %) | 4.9 / 0.000 | 16.9 / 0.000 | 42.8 / 0.034 | 52.0 / 0.000 | 47.4 / **0.106** | 35.6 / 0.008 | 22.8 / 0.000 | **36.4 / 0.040** |
| **GPU NLP: SST-2 Val** ($N=600$, unseen val only, Wall %) | 5.3 / 0.000 | 3.6 / 0.000 | 23.6 / 0.039 | 36.8 / 0.000 | 47.8 / **0.251** | -0.7 / 0.000 | 4.6 / 0.000 | **24.3 / 0.050** |
| **GPU NLP: SST-2 Val -> IMDB** (1,000 trials, Wall %) | 1.9 / 0.000 | 14.8 / 0.000 | 41.7 / 0.040 | 7.0 / 0.000 | 47.8 / **0.074** | 32.5 / 0.001 | 21.2 / 0.000 | **36.4 / 0.028** |
| **GPU NLP: SST-2 Val -> Yelp** (1,000 trials, Wall %) | 5.0 / 0.000 | 17.6 / 0.000 | 42.6 / 0.027 | 13.5 / 0.000 | 48.7 / **0.121** | 35.4 / 0.009 | 24.6 / 0.000 | **36.3 / 0.038** |
| **GPU VLM Macro (5)** (`SigLIP-B -> L`, 1,000 trials, Wall %) | 28.4 / 0.000 | 37.8 / 0.000 | 67.2 / 0.024 | 83.2 / **0.400** (**1.00** Art/Sketch) | 71.0 (**0.080** Art, **0.073** Sketch) | 51.8 / 0.007 | 38.7 / 0.000 | **65.9 / 0.029** |

### 2. Bounded Continuous-Loss Generative LLM Cascade (`Flan-T5-Small 77M -> Flan-T5-Large 783M`, $\ell_i = 1 - \mathrm{F1}$, $\varepsilon=0.05, B=50.0, \alpha=0.05$)

| Generative QA Scenario | `Cont. LTT` (Calls % / Br.) | `Cont. Spertus-Stark` | `Binary Naive` | `ARV-SR-Static-Cont` | `ARV-SR-Anytime-Cont` (Thm 4) | **`ARV-SR-Exact-Cont` (Thm 5)** | Thm 4 Excess ($\beta=0.10$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SQuAD In-Domain** | 38.6 / 0.000 | 15.3 / 0.000 | 24.3 / 0.036 | 31.5 / 0.005 | 18.6 / 0.000 (+3.4% wall) | **27.9 / 0.006 (+14.7% wall)** | **0.0000** |
| **SQuAD Mid-Shift** | 38.6 / 0.000 | 12.3 / 0.000 | 22.1 / 0.034 | 25.2 / 0.005 | 16.3 / 0.000 (+1.1% wall) | **24.3 / 0.004 (+10.4% wall)** | **0.0000** |
| **SQuAD Top-Hallucination** | 38.6 / **1.000** | 8.0 / 0.000 (-7.2% wall) | 11.2 / 0.043 (-2.1% wall) | 9.3 / 0.004 (-4.8% wall) | 13.4 / 0.000 (-1.6% wall) | **15.6 / 0.006 (+2.1% wall)** | **0.0000** |
| **SQuAD -> AdversarialQA** | 12.3 / **1.000** | 4.8 / 0.000 | 6.0 / 0.048 | 6.6 / 0.009 | 5.0 / 0.000 | **6.1 / 0.011** | **0.0000** |

---

## Directory Contents (`research/v24_arv_sr/`)

- **Core Algorithms:**
  - `arv_sr.py` — Binary suite: Theorem 1 sharp ceiling, hedged Beta-Binomial WoR & One-Sided Kelly `AlphaWoRMartingale`, exact $O(|S|\cdot C^2)$ min-plus DP certifier (`Theorem 2`), `ARV-SR-Anytime`, and `ARV-SR-Exact` (`Theorem 3`).
  - `arv_sr_continuous.py` — Continuous suite ($\ell_i \in [0,1]$): exact analytic interval minimization & zero-discretization-error min-plus DP (`Theorem 4`), exact integer-knot Hinge-Hypergeometric bound (`Lemma 2`), `ARV-SR-Anytime-Cont`, `ARV-SR-Exact-Cont` (`Theorem 5`), and continuous comparators.
- **Exact Exhaustive Proofs & Independent Verifier:**
  - `test_g1_exact_enumeration.py` — 12 exact non-Monte Carlo proofs (including all $2^{10}=1{,}024$ binary tapes, $6!=720$ continuous WoR permutations, 576-trajectory Theorem 4 tree, and $\binom{12}{6}=924$ Hinge-Hypergeometric verification).
  - `verify_v24.py` — Independent strict SHA-256 verification harness (`--strict` -> `v24_verification_report.json`).
  - `PROTOCOL.md`, `G0_PRIOR_ART_AND_CLAIMS.md`, `protocol.sha256` — Locked protocol specification and SHA-256 digests.
- **Benchmarks, Baselines, and Exporters:**
  - `datasets_v24.py`, `baselines_v24.py` — Deterministic SHA-256 corpus loader and comparator implementations (`Uniform_PPR`, `SpertusStark_GlobalSM`, `ARV-SR-Static`, `LTT`, `SUPG`, `BARGAIN`).
  - `g2_benchmark.py`, `g4_sota_showdown.py` — 16 UCI corpora, 10 shift stress batches, budget sensitivity, expected-excess scaling, and 500-trial heterogeneous-cost ablations.
  - `g3_gpu_transformer_cascade.py`, `g3b_vlm_multimodal_cascade.py`, `g3c_generative_llm_cascade.py` — Real GPU NLP (`DistilBERT -> RoBERTa-Large`), Multimodal VLM (`SigLIP-B -> SigLIP-L`), and Generative QA (`Flan-T5-Small -> Flan-T5-Large`) profiling & evaluation scripts.
  - `results_*.json` — Locked verified benchmark results.
  - `make_figures_v24.py`, `export_latex_tables.py` — Programmatic figure and LaTeX table generators (controlled via `ARV_SR_FIG_OUT` / `ARV_SR_TAB_OUT` environment variables).

---

## Quick Verification & Reproduction

```bash
# 1. Run all 12 exact exhaustive non-Monte Carlo mathematical proofs (~18 s)
python -m unittest -v research/v24_arv_sr/test_g1_exact_enumeration.py

# 2. Run the independent strict SHA-256 verification harness (~20 s)
python research/v24_arv_sr/verify_v24.py --strict
```

Optional environment variables for full re-execution from raw datasets/models:
- `ARV_SR_CACHE_DIR`: cache directory for downloaded datasets and GPU forward-pass profiles (default: `~/.cache/arv_sr_data`).
- `ARV_SR_FIG_OUT`: output directory for vector figures (default: `~/.cache/arv_sr_figures`).
