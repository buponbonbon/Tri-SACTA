# V24 Locked Experimental & Acceptance Protocol (`G0–G9`)

**Branch:** `research/v24-tmlr-arv-sr`  
**Target Venue:** *Transactions on Machine Learning Research (TMLR)*  
**Risk Specification (Primary):** $\alpha = 0.05$, batch allowance $m = \lfloor \varepsilon N \rfloor$ with primary $\varepsilon = 0.02$ (sensitivity across $\varepsilon \in \{0.01, 0.02, 0.05\}$, $\alpha \in \{0.01, 0.05, 0.10\}$).  
**Secondary Tail-Severity Specification:** $\mathbb{E}_f[(R_\tau - m)_+] \le \beta = 0.05$ on 50-record blocks (matching V22/V23) and $\beta = 0.05$ scaled on larger batches.

## Mandatory Gate Ladder (Strict Sequential Unlock)

- **G0 (Anti-Overlap Lock):** `G0_PRIOR_ART_AND_CLAIMS.md` written & frozen before algorithm tuning.
- **G1 (Exact Math & Exhaustive Verification):**
  - Exhaustive enumeration over ALL hidden binary error vectors $D \in \prod_{g=1}^K \{0,\dots,N_g\}$ on small multi-stratum populations ($N \in \{6, 8, 10, 12\}$, $K \in \{2, 3\}$) verifying:
    - $\max_{\mathbf{D}} \Pr_{\mathbf{D}}(R_\tau(S^*_\tau) > m) \le \alpha + 10^{-9}$ for EVERY valid `ARV-SR` variant (Simultaneous $\mathcal{C}_t$, Drag-Free Weighted Prefix, and Hybrid).
    - Exact $O(K\cdot m)$ DP certifier matches brute-force subset enumeration to `< 1e-12` across 1,000 random test states.
    - Explicit constructive counterexample test proving naive unweighted ascending fixed-sequence testing CAN violate $\alpha$ under dynamic rectification (justifying Theorem 2's protection!).
- **G2 (Algorithm Strength Gate — MUST PASS BEFORE G3/G4):**
  - Benchmark across all 13 locked tabular/multimodal datasets (8 V21/revision corpora + 5 V23 UCI external corpora, with exact pilot/target splits & zero leakage) PLUS synthetic & real covariate/concept-shift stress tests:
    - **G2.1 (Strict Validity):** Empirical breach rate $\le \alpha = 0.05$ (within Monte Carlo 99% upper bound for finite trials, and exact theoretical proof $\le 0.05$) on 100% of clean AND adversarially shifted batches.
    - **G2.2 (Dominance over Uniform Audits):** Beat `Uniform Sequential LP` and `Calibrated PPR` by $\ge +15$ percentage points macro-average saved calls on multi-stratum batches ($N \ge 200$).
    - **G2.3 (Resilience vs V21 Static Ranked):** Outperform `V21 Static Ranked Planner` on $\ge 75\%$ of datasets AND eliminate catastrophic pilot-shift failures (no loss $> 3$ pp on shift-heavy batches such as `HAR` or `Dry Bean`, and decisive wins under target shift).
- **G3 (Real Modern GPU Cascade & Phase Transition Gate):**
  - Real open-weights **GPU Transformer/NLP Cascade** on NVIDIA RTX 2050 (`DistilBERT` / `MiniLM` proxy → `RoBERTa-large` / `DeBERTa-v3-large` or multi-task SST-2 + AG-News + IMDB / Yelp) with:
    - True measured per-item GPU inference latency (ms) and heterogeneous token-length oracle costs $w_i$,
    - Batch-size phase transition sweep $N \in \{20, 50, 100, 200, 500, 1000, 2000\}$ confirming:
      - Small-batch collapse at $N=20, m=0$ ($\le 5\%$ savings, matching Theorem 1),
      - **$\ge 30\%$ verified real wall-time & cost reduction** with $\le 5\%$ risk at $N \ge 500$.
  - Real **Multimodal Cascade** (CMU-MOSEI / Kinetics-mini scaled analysis) confirming identical phase-transition physics.
- **G4 (SOTA Baseline Showdown Gate — Unlocked ONLY after G2 & G3 PASS):**
  - Implement and evaluate on identical splits, identical oracle costs $w_i$, and both clean & distribution-shifted batches:
    1. `SUPG` (score-calibrated oracle sampling),
    2. `BARGAIN` (rectifying threshold search targeting collection accuracy),
    3. `Learn Then Test (LTT)` (fixed-sequence calibration-split risk control),
    4. `Spertus–Stark Global Product-SM RLA` (adaptive stratified WoR product supermartingale without selective release),
    5. `Waudby-Smith & Ramdas PPR` (standard $a=0.05$ & calibrated),
    6. `V22 Uniform Sequential LP`,
    7. `V21 Static Pilot Ranked Audit`,
    8. `ARV-SR` (ours: Simultaneous, Drag-Free Prefix, Cost-Weighted).
  - Verify two-axis superiority: (i) i.i.d. baselines (`SUPG`/`BARGAIN`/`LTT`) suffer severe breach inflation under distribution shift while `ARV-SR` stays $\le 5\%$; (ii) among all distribution-free finite-batch methods, `ARV-SR` achieves the Pareto-dominant verified cost savings.
- **G5 (Reproducibility & Independent Verification Gate):**
  - Independent `verify_v24.py --strict` checks protocol SHA-256, mathematical invariants, Monte Carlo / exact replay reproducibility, zero target-label leakage into stratum construction, and unit tests (`EXIT_CODE=0`).
- **G6 (Anti-Overlap Post-Audit):** Every quantitative claim in the manuscript mapped 1-to-1 to verified JSON/CSV artifacts and checked against `G0`.
- **G7 (TMLR Publication-Grade Manuscript on Google Drive):** Complete LaTeX package using official `tmlr.sty` formatting (~12–15 pages main body + full proof & experimental Appendices + vector figures), compiled-ready Overleaf `.zip` uploaded to Google Drive `Tri-SACTA_Manuscripts/v24_TMLR_ARV_SR/` (NOT committed to git).
- **G8 (Hostile TMLR Reviewer Audit):** Transparent self-audit rubric verifying soundness, novelty, and reader appeal.
- **G9 (Clean PR Branch Ready for Merge):** Commit all V24 code, proofs, experiments, tests, and verifier reports cleanly on `research/v24-tmlr-arv-sr` (zero manuscript files in git) + PR summary ready for user push & merge.
