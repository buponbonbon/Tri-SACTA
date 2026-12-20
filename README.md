# ARV-SR: Distribution-Free Verification for Shifted Model Cascades

Official implementation, exact exhaustive mathematical verification suite, and reproducible benchmark code for:

> **ARV-SR: Distribution-Free Verification for Shifted Model Cascades**  
> **Author:** Tran An Khang (`khangtase201860@fpt.edu.vn`)  
> **Affiliation:** FPT University, Ho Chi Minh City, Vietnam

All primary code, exact mathematical proofs, locked benchmark JSON outputs, and the independent SHA-256 verification harness are located in **[`research/v24_arv_sr/`](research/v24_arv_sr/)**.

---

## Overview

Model cascades pair a fast proxy with an expensive oracle to cut serving cost, yet existing risk-control methods either rely on calibration-set exchangeability (breaking under distribution shift) or perform all-or-nothing global batch audits (collapsing when a single confidence stratum degrades). **ARV-SR** (*Adaptive Rectifying Verification with Simultaneous Selective Release*) provides exact, distribution-free finite-batch risk control for both **binary discrepancies** ($f_i \in \{0,1\}$) and **bounded continuous losses** ($\ell_i \in [0,1]$, e.g., $1 - \mathrm{F1}$ for generative LLM cascades):

1. **Exact Finite-Batch Converse & Phase Transition (Theorem 1):** Sharp adaptive transcript-only upper bound on expected oracle savings $\bar{S}(N, m, \alpha)$, proving small-batch collapse ($\le \alpha N$ at $m=0$) and sharp recovery at $N \ge 5/\varepsilon$.
2. **Post-Rectification Continuation Counterexample (Proposition 1) & Anytime Tail-Penalty DP (Theorem 2):** Proves why adaptive post-rectification continuation at unadjusted $\alpha$ violates risk ($0.75 > 0.50$), and certifies arbitrary non-decreasing tail penalties $\mathbb{E}[\psi(R_\tau(S^*_\tau))] \le \beta$ simultaneously across all $2^K$ strata subsets via exact $O(|S|\cdot C^2)$ min-plus DP.
3. **Two-Stage Conditional Exact Selective Release (Lemma 1 & Theorem 3):** Stratified Stage-1 scout ($\mathcal{F}_1$) selecting subset $A$, cost-aware ordering $\pi_A$, and Stage-2 budget $b_2$, paired with fresh uniform without-replacement hypergeometric rank-crossing to eliminate $2^K$ union-bound overhead.
4. **Bounded Continuous Losses for Generative LLM Cascades (Theorems 4--5 & Lemma 2):** Extends both controllers to $\ell_i \in [0,1]$ via exact zero-discretization-error continuous anytime min-plus DP (Theorem 4) and exact two-stage continuous Hinge-Hypergeometric rank-crossing via WoR convex-order extremality (Lemma 2 & Theorem 5).

---

## Headline Verified Benchmarks

| Suite | Modalities / Models | Valid Risk ($\alpha=0.05$) | Verified Savings (`ARV-SR-Exact` / `Exact-Cont`) | Key Comparator Failure Under Shift |
|---|---|---:|---:|---|
| **16 Clean UCI Corpora** | Tabular, sensor, vision ($N=809$--$8160$) | `0.034` mean breach | **42.49%** calls (+16.1 pp vs. PPR, +10.9 pp vs. Spertus-Stark) | `SUPG` max breach `0.134`; `LTT` max breach `1.000` |
| **10 Shifted Batches** | Mid-stratum & adversarial top-poisoning | `0.042` mean breach | **21.61%** calls (vs. `14.25%` Static, `6.69%` BARGAIN) | `LTT` **60% breach** (104.8 excess/batch) |
| **Real GPU NLP Cascade** | `DistilBERT-66M -> RoBERTa-Large-355M` (RTX 2050 FP16) | `0.028`--`0.050` (1,000 trials) | **24.3%--36.4%** true end-to-end GPU wall-time | `SUPG` breaches on 5/5 tasks (`0.072`--`0.251`) |
| **Real GPU VLM Cascade** | `SigLIP-Base-224 -> SigLIP-Large-384` (RTX 2050 FP16) | `0.029` macro breach | **65.9%** macro GPU wall-time (+28.1 pp vs. Spertus-Stark) | `LTT` **100% breach** on `PACS Art` & `Sketch` |
| **Real GPU Generative QA** | `Flan-T5-Small 77M -> Large 783M` (`bfloat16`, $1-\mathrm{F1}$) | `0.004`--`0.011` (`0.000` Thm 4 excess) | **27.9%** calls / **+14.7%** wall on SQuAD; **+2.1%** wall on Top-Halluc. | `Cont. LTT` **100% breach** on `Top-Halluc.` & `AdversarialQA` |

See [`research/v24_arv_sr/README.md`](research/v24_arv_sr/README.md) for the full per-scenario comparison tables and script inventory.

---

## Quick Start & Independent Verification

Requires Python 3.10+ with `numpy`, `scipy`, `scikit-learn` (and `torch`, `transformers`, `datasets` for re-profiling raw GPU cascades).

```bash
# 1. Run all 12 exact exhaustive non-Monte Carlo proofs (~18 s)
python -m unittest -v research/v24_arv_sr/test_g1_exact_enumeration.py

# 2. Run the independent strict SHA-256 verification harness (~20 s)
python research/v24_arv_sr/verify_v24.py --strict
```

---

## Repository Structure

- `research/v24_arv_sr/` — **Primary ARV-SR release**: binary & continuous algorithms (`arv_sr.py`, `arv_sr_continuous.py`), 12 exact mathematical proofs (`test_g1_exact_enumeration.py`), all 5 benchmark runners (`g2_benchmark.py`, `g3_gpu_transformer_cascade.py`, `g3b_vlm_multimodal_cascade.py`, `g3c_generative_llm_cascade.py`, `g4_sota_showdown.py`), locked verified JSON results, and the strict independent verifier (`verify_v24.py`).
- Earlier exploratory directories (`research/v*`, `src/`, `scripts/`, `docs/`, `results/`) preserve prior development lineage in this repository and are separate from the self-contained ARV-SR suite under `research/v24_arv_sr/`.
