# V24 Gate G6 — Post-Results Anti-Overlap & Claim-to-Evidence Ledger

**Date:** 2026-12-18  
**Branch:** `research/v24-tmlr-arv-sr`  
**Target Venue:** *Transactions on Machine Learning Research (TMLR)*  
**Strict Verification Status:** `PASS` (`research/v24_arv_sr/v24_verification_report.json`, `EXIT_CODE=0`)

Every quantitative claim, theorem, table, and figure in the TMLR manuscript is mapped below to its exact verified artifact and checked against the pre-registered `G0_PRIOR_ART_AND_CLAIMS.md` anti-overlap boundaries.

---

## 1. Theorem-to-Code & Proof-Verification Traceability

| Theoretical Claim | Mathematical Statement | Independent Verification Artifact | Anti-Overlap Boundary (`G0`) |
|---|---|---|---|
| **Theorem 1** (Exact Converse & Batch-Size Phase Transition) | For any adaptive transcript-only verifier with worst-case breach $\le \alpha$ over all $f \in \{0,1\}^N$, $\mathbb{E}_{\mathbf{0}}[S] \le \bar{S}(N, m, \alpha)$ attained by exact hypergeometric mixing; for $m=0$, $\mathbb{E}_{\mathbf{0}}[S] \le \alpha N$. | `arv_sr.py:sharp_ceiling`, `test_g1_exact_enumeration.py:test_6`, `g3_gpu_transformer_cascade.py` ($N=20, m=0$ collapse). | Explicitly credits Aslam et al. (2008) for static precinct-cost LP and Aaronson (2008) for candidate-anchored verification; claims adaptive transcript coupling + paid rectification + exact $N_{\min}$ phase boundary. |
| **Proposition 1** (Post-Rectification Continuation Counterexample) | Strict ascending fixed-sequence testing halts at $\emptyset$ when $G_1$ is corrupted, whereas adaptive post-rectification continuation reusing full $\alpha$ after rectifying $G_1$ violates risk ($N_1=2, N_2=2, m=0, \alpha=0.5 \implies \text{breach} = 0.75 > 0.50$). | `test_g1_exact_enumeration.py:test_5` (exact analytical + programmatic counterexample). | Explicitly distinguishes static calibration-split fixed-sequence testing (Angelopoulos et al. 2025, LTT) from adaptive post-rectification subset continuation. |
| **Theorem 2** (Generalized Anytime Penalty Integration + Simultaneous $2^K$-Subset & Drag-Free Prefix Release) | If $\widehat{B}_\tau(S^*_\tau; C) \le \beta$ via exact $O(|S|\cdot C^2)$ min-plus DP ($O(|S|\cdot m^2)$ for exceedance, $O(|S|\cdot(m+64)^2)$ for expected excess) over per-stratum WoR martingales (hedged Beta-Binomial WoR or One-Sided Kelly ALPHA-WoR), then $\mathbb{E}_{\mathbf{D}}[\psi(R_\tau(S^*_\tau))] \le \beta$ simultaneously over all stopping times $\tau \le N$ and all $2^K$ subsets. | `test_g1_exact_enumeration.py`: `test_1` (`<1e-12` Beta-Binomial WoR), `test_2` (`<1e-11` DP vs brute force across 200 states), `test_3` & `test_4` (exhaustive ALL $\mathbf{D}$ exceedance & expected excess), `test_7` (exhaustive binary tree Kelly ALPHA-WoR $|\mathbb{E}[M_\tau]-1| < 10^{-11}$). | Explicitly credits Spertus & Stark (2022, 2024) for stratum-product supermartingales, Stark (2023) for ALPHA, and Waudby-Smith & Ramdas (2020) for WoR PPR; claims post-rectification residual accounting $R_g = D_g - h_g$, simultaneous $2^K$ selective release, $O(|S|\cdot C^2)$ min-plus DP certifier, and generalized penalty integration $\psi(R_\tau)$. |
| **Theorem 3** (Two-Stage Conditional Exact Selective Release — `ARV-SR-Exact` & Single-Stage Ablation `ARV-SR-Static`) | Conditioned on $\mathcal{F}_1 = \sigma(Q_1, \{f_i: i \in Q_1\})$, any $\mathcal{F}_1$-measurable unqueried subset $A \subseteq [N]\setminus Q_1$, cost-aware ordering $\pi_A$, and Stage-2 budget $b_2$ with exact hypergeometric rank-crossing quota $q_2$ (Lemma 1) satisfies $\Pr_f(R_{\text{total}} > m) \le \alpha$ for EVERY adversarial tape $f \in \{0,1\}^N$ with ZERO union bound over $2^K$ subsets. | `test_g1_exact_enumeration.py:test_8` (EXACT exhaustive enumeration over ALL $2^{10} = 1{,}024$ adversarial binary tapes $f \in \{0,1\}^{10}$ proving $\max_f \Pr_f(R>m) \le \alpha$). | Distinct from i.i.d. threshold search (SUPG, BARGAIN, LTT) and global all-or-nothing RLA (Spertus–Stark); transparently includes single-stage pilot-planned `ARV-SR-Static` ($b_1 = 0$) as an explicit ablation across every benchmark table. |

---

## 2. Quantitative Claim-to-Artifact Mapping (High-Precision 500–1,000 Trial Verification)

| Claim in TMLR Manuscript | Exact Verified Value | Source File & Field |
|---|---|---|
| Clean 16-corpora macro (`ARV-SR-Exact`, 500 trials/corpus) | **`42.49%`** (`mean_breach = 0.0335 <= 0.05`, `max_breach = 0.0640`) | `results_g4_sota_showdown.json -> clean_macro.ARV_SR_Exact` |
| Clean macro gains of `ARV-SR-Exact` | **`+16.13 pp`** vs `Uniform_PPR` (`26.36%`), **`+10.87 pp`** vs `SpertusStark` (`31.62%`), **`+6.71 pp`** vs `BARGAIN` (`35.78%`), **`+1.44 pp`** vs `SUPG` (`41.05%`, max breach `0.134`); `-0.84 pp` vs single-stage `ARV-SR-Static` (`43.33%`) | `results_g4_sota_showdown.json -> clean_macro` |
| Clean 16-corpora macro (`ARV-SR-Anytime`, 50 seq trials/corpus) | **`35.11%`** (`mean_breach = 0.0000`, `max_breach = 0.0000`), **`+3.49 pp`** vs matched-martingale `SpertusStark` (`31.62%`) | `results_g4_sota_showdown.json -> clean_macro.ARV_SR_Anytime` |
| Shift 10-batch macro (`ARV-SR-Exact`, 500 trials/batch) | **`21.61%`** (`mean_breach = 0.0418 <= 0.05`, `max_breach = 0.0600`) vs `ARV-SR-Static 14.25%` (`+7.36 pp`), `SpertusStark 14.24%` (`+7.37 pp`), `PPR 9.15%` (`+12.46 pp`), `SUPG 7.15%` (`+14.46 pp`), `BARGAIN 6.69%` (`+14.92 pp`) | `results_g4_sota_showdown.json -> shift_macro` |
| Shift 10-batch macro (`ARV-SR-Anytime`, 50 seq trials/batch) | **`16.01%`** (`mean_breach = 0.0000`, `max_breach = 0.0000`) — beats BOTH `SpertusStark` (`14.24%`, `+1.77 pp`) and `ARV-SR-Static` (`14.25%`) | `results_g4_sota_showdown.json -> shift_macro.ARV_SR_Anytime` |
| `LTT_Calibration` failure under shift & sensor drift | Clean `mean_breach = 0.0625`, `max_breach = 1.0000`, `mean_excess = 9.625`; Shift **`mean_breach = 0.6000` (60%)**, `max_breach = 1.0000`, `mean_excess = 104.80` | `results_g4_sota_showdown.json -> clean_macro/shift_macro.LTT_Calibration` |
| Exp 4D `SUPG` & `BARGAIN` budget sensitivity (`5%/10%/15%`, 200 trials) | `SUPG` breaches clean at ALL budgets (`max_br = 0.330 / 0.125 / 0.120`); `BARGAIN` caps at `12.25% / 35.70% / 36.38%` clean; BOTH collapse to `6.23%–7.79%` under shift across all 3 budgets | `results_g4_excess_and_ablation.json -> exp4d_budget_sensitivity` |
| Real RTX 2050 GPU NLP (`DistilBERT` bs=32 vs `SiEBERT-RoBERTa-Large`, 1,000 fast / 80 seq trials, zero `SST-2` train leakage) | `ARV-SR-Exact` real wall-time: IMDB **`34.4%`** (`br=0.043`), Yelp **`36.4%`** (`br=0.040`), SST-2 Val $N=600$ **`24.3%`** (`br=0.050`, > `Static 23.6%` & `BARGAIN -0.7%`), SST-2 Val→IMDB **`36.4%`** (`br=0.028`, `+29.4 pp` vs `LTT 7.0%`), SST-2 Val→Yelp **`36.3%`** (`br=0.038`, `+22.7 pp` vs `LTT 13.5%`). `ARV-SR-Anytime` beats `SpertusStark` on 5/5 scenarios (`0.000` br); `SUPG` breaches on 5/5 scenarios (`0.072–0.251`). | `results_g3_gpu_transformer.json -> scenarios[*]` |
| Real GPU small-batch collapse ($N=20, m=0$) & medium-batch dominance | `ceiling = 5.00%`; IMDB `wall = -4.99%`, Yelp `wall = -6.81%`; IMDB $N=100$: `ARV-SR-Exact 28.93%` vs `ARV-SR-Static 5.00%` (`5.8×`) | `results_g3_gpu_transformer.json -> phase_transition` |
| Real Multimodal VLM GPU cascade (`SigLIP-Base-224` $\to$ `SigLIP-Large-384`, 9.5× RTX 2050 ratio, 1,000 fast / 80 seq trials) | `ARV-SR-Exact`: **`65.9%`** macro wall-time (`macro_breach = 0.029 <= 0.05`, max `0.054` on Art inside 1,000-trial 99% envelope `0.068`, $p=0.29$), `+37.4 pp` vs `PPR`, `+28.1 pp` vs `SpertusStark`. `ARV-SR-Static`: `67.2%` (`br=0.024`). `ARV-SR-Anytime`: **`38.7%`** (`br=0.000`, beats `SpertusStark 37.8%` macro, `+6.6 pp` on Pets, `+6.0 pp` on Art). `LTT` breaches **`100%`** on Art & Sketch; `SUPG` breaches `0.080` on Art & `0.073` on Sketch. | `results_g3b_vlm_multimodal.json -> scenarios[*]` |
| Theorem 2 Expected Excess scaling ($\beta = 0.05$, $N=50 \to 2000$) | `mean_excess = 0.0000 <= 0.05` across all 15 `(dataset, N)` cells; up to **`71.78%`** (`Occupancy_1 N=1000`, `118 ms`) & **`62.88%`** (`DryBean N=2000`, `979 ms`) | `results_g4_excess_and_ablation.json -> exp4a_expected_excess` |
| Heterogeneous cost-aware ordering ablation (CV $\approx 0.9$) | Macro gain **`+0.72 pp`** over cost-blind (`PageBlocks +2.52 pp`, `Spambase +2.02 pp`, `AReM_1 +1.57 pp`, `DryBean +0.71 pp`) | `results_g4_excess_and_ablation.json -> exp4b_heterogeneous_cost` |
| Sensitivity sweep ($\varepsilon=0.01, \alpha=0.05$) | `ARV-SR-Exact = 52.50%` (`br=0.033`) > `ARV-SR-Static 52.05%`, `PPR 14.01%` (`+38.49 pp`), while `LTT` breaches **`0.250`** | `results_g4_excess_and_ablation.json -> exp4c_sensitivity` |

---

## 3. Non-Overclaiming & Scope Discipline Check

- **Zero SST-2 calibration leakage:** Strictly restricted `SST-2` to its 872 unseen validation sentences (eliminating any DistilBERT train-set overlap).
- **Transparent `ARV-SR-Static` positioning:** Reported alongside `ARV-SR-Exact` in every table (including Table 2); explicitly states that `ARV-SR-Static` edges `ARV-SR-Exact` on large monotonic batches ($N \ge 1000$), while `ARV-SR-Exact` dominates under non-monotonic/localized shift and small-to-medium batches ($N \in [50, 500]$).
- **Scope honesty:** Explicitly scoped to binary-discrepancy classification and zero-shot multimodal cascades ($f_i \in \{0,1\}$), with transparent Limitations discussion on continuous bounded losses $\ell_i \in [0,1]$ and datacenter GPU (A100/H100) kernel-launch batching.
- **Zero leakage & git boundary verified:** `verify_v24.py --strict` (`8/8 PASS`).
- **Quarantined CMU-MOSEI holdout:** Completely untouched.
