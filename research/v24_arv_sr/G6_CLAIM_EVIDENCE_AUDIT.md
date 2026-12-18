# V24 Gate G6 — Post-Results Anti-Overlap & Claim-to-Evidence Ledger

**Date:** 2026-12-18  
**Branch:** `research/v24-tmlr-arv-sr`  
**Target Venue:** *Transactions on Machine Learning Research (TMLR)*  
**Strict Verification Status:** `PASS` (`research/v24_arv_sr/v24_verification_report.json`, `EXIT_CODE=0`)

Every quantitative claim, theorem, table, and figure in the V24 TMLR manuscript is mapped below to its exact verified artifact and checked against the pre-registered `G0_PRIOR_ART_AND_CLAIMS.md` anti-overlap boundaries.

---

## 1. Theorem-to-Code & Proof-Verification Traceability

| Theoretical Claim | Mathematical Statement | Independent Verification Artifact | Anti-Overlap Boundary (`G0`) |
|---|---|---|---|
| **Theorem 1** (Exact Converse & Batch-Size Phase Transition) | For any adaptive transcript-only verifier with worst-case breach $\le \alpha$ over all $f \in \{0,1\}^N$, $\mathbb{E}_{\mathbf{0}}[S] \le \bar{S}(N, m, \alpha)$ attained by exact hypergeometric mixing; for $m=0$, $\mathbb{E}_{\mathbf{0}}[S] \le \alpha N$. | `arv_sr.py:sharp_ceiling`, `test_g1_exact_enumeration.py:test_6` (verified exact across all operating regimes), `g3_gpu_transformer_cascade.py` ($N=20, m=0$ collapse). | Explicitly credits Aslam et al. (2008) for static precinct-cost LP and Aaronson (2008) for candidate-anchored verification; claims only adaptive transcript coupling + paid rectification + exact $N_{\min}$ phase boundary. |
| **Theorem 2** (Generalized Anytime Penalty Integration + Simultaneous $2^K$-Subset & Drag-Free Prefix Release) | If $\sum_{k=m+1}^{U(S)} \Delta\psi(k)/E_\tau(S;k) \le \beta$ via $O(K\cdot m)$ exact DP over per-stratum WoR martingales, then $\mathbb{E}_{\mathbf{D}}[\psi(R_\tau(S^*_\tau))] \le \beta$ simultaneously over all stopping times $\tau \le N$ and all $2^K$ subsets (with tail cap $C = \min(U, m+64)$ valid by monotonicity). | `test_g1_exact_enumeration.py`: `test_1` (`<1e-12` Beta-Binomial WoR), `test_2` (`<1e-11` DP vs brute force across 200 states), `test_3` & `test_4` (exhaustive ALL $\mathbf{D}$ exceedance & expected excess), `test_7` (exhaustive binary tree Kelly ALPHA-WoR $|\mathbb{E}[M_\tau]-1| < 10^{-11}$). | Explicitly credits Spertus & Stark (2022, 2024) for stratum-product supermartingales, Stark (2023) for ALPHA, and Waudby-Smith & Ramdas (2020) for WoR PPR; claims post-rectification residual accounting $R_g = D_g - h_g$, simultaneous $2^K$ selective release, $O(K\cdot m)$ DP certifier, and generalized penalty integration $\psi(R_\tau)$. |
| **Proposition 1** (Ascending Fixed-Sequence Rectification Fallacy) | Naive unweighted ascending fixed-sequence testing across strata violates $\alpha$ under dynamic rectification ($N_1=2, N_2=2, m=0, \alpha=0.5 \implies \text{breach} = 0.75 > 0.50$). | `test_g1_exact_enumeration.py:test_5` (exact analytical + programmatic counterexample). | Explicitly distinguishes static calibration-split fixed-sequence testing (Angelopoulos et al. 2025, LTT) from dynamic in-batch rectification. |
| **Theorem 3** (Two-Stage Conditional Exact Selective Release — `ARV-SR-Exact`) | Conditioned on $\mathcal{F}_1 = \sigma(Q_1, \{f_i: i \in Q_1\})$, any $\mathcal{F}_1$-measurable unqueried subset $A \subseteq [N]\setminus Q_1$, cost-aware ordering $\pi_A$, and Stage-2 budget $b_2$ with exact hypergeometric rank-crossing quota $q_2$ satisfies $\Pr_f(R_{\text{total}} > m) \le \alpha$ for EVERY adversarial tape $f \in \{0,1\}^N$ with ZERO union bound over $2^K$ subsets. | `test_g1_exact_enumeration.py:test_8` (EXACT exhaustive enumeration over ALL $2^{10} = 1{,}024$ adversarial binary tapes $f \in \{0,1\}^{10}$ proving $\max_f \Pr_f(R>m) \le \alpha$). | Distinct from pilot-only static planning (V21), i.i.d. threshold search (SUPG, BARGAIN, LTT), and global all-or-nothing RLA (Spertus–Stark). |

---

## 2. Quantitative Claim-to-Artifact Mapping

| Claim in TMLR Manuscript | Exact Verified Value | Source File & Field |
|---|---|---|
| Clean 16-corpora macro verified call savings (`ARV-SR-Exact`) | **`42.92%`** (`mean_breach = 0.0338 <= 0.05`, `max_breach = 0.0800`) | `results_g4_sota_showdown.json -> clean_macro.ARV_SR_Exact` |
| Clean macro gain of `ARV-SR-Exact` over `Uniform_PPR` (`26.35%`) | **`+16.57 pp`** | `results_g4_sota_showdown.json -> clean_macro` |
| Clean macro gain of `ARV-SR-Exact` over `SpertusStark_GlobalSM` (`31.86%`) | **`+11.06 pp`** | `results_g4_sota_showdown.json -> clean_macro` |
| Clean macro gain of `ARV-SR-Exact` over `BARGAIN_Search` (`35.66%`) & `SUPG_IS` (`41.06%`) | **`+7.26 pp`** / **`+1.86 pp`** | `results_g4_sota_showdown.json -> clean_macro` |
| Clean 16-corpora macro (`ARV-SR-Anytime`) | **`34.96%`** (`mean_breach = 0.0025`, `max_breach = 0.0400`, `mean_excess = 0.0088`) | `results_g4_sota_showdown.json -> clean_macro.ARV_SR_Anytime` |
| Shift 10-batch macro (`ARV-SR-Exact`) vs all comparators | **`21.14%`** (`mean_breach = 0.0420 <= 0.05`, `max_breach = 0.0600`) vs `V21 14.56%` (`+6.58 pp`), `SpertusStark 14.19%` (`+6.95 pp`), `PPR 9.14%` (`+12.00 pp`), `SUPG 7.33%` (`+13.81 pp`), `BARGAIN 6.58%` (`+14.56 pp`) | `results_g4_sota_showdown.json -> shift_macro` |
| `LTT_Calibration` failure under shift & real sensor shift | Clean `max_breach = 1.0000`, `mean_excess = 9.625`; Shift **`mean_breach = 0.6000` (60%)**, `max_breach = 1.0000`, `mean_excess = 104.80` | `results_g4_sota_showdown.json -> clean_macro/shift_macro.LTT_Calibration` |
| Real RTX 2050 GPU hardware profiling (`DistilBERT` bs=32 vs `SiEBERT-RoBERTa-Large`) | IMDB `3.32 vs 34.65 ms` (`10.43×`), Yelp `2.30 vs 34.13 ms` (`14.86×`), SST-2 `0.53 vs 32.43 ms` (`61.74×`) | `results_g3_gpu_transformer.json -> scenarios[*]` |
| Real end-to-end GPU wall-time savings (`ARV-SR-Exact`) | IMDB **`36.00%`**, Yelp **`35.20%`** (`br=0.050`), SST2→IMDB **`31.56%`** (`br=0.050`), SST2→Yelp **`34.04%`** (`br=0.025`) | `results_g3_gpu_transformer.json -> scenarios[*].methods.ARV_SR_Exact` |
| Real GPU small-batch collapse ($N=20, m=0$) | `ceiling = 5.00%`; IMDB `wall = -4.98%`, Yelp `wall = -6.80%` (negative net wall-time return!) | `results_g3_gpu_transformer.json -> phase_transition` |
| Real GPU `SST2_InDomain` breach separation | `LTT_Calibration` **`breach = 1.000` (100%)**, `SUPG_IS` `0.087`, while `ARV-SR-Exact = 0.025` & `ARV-SR-Anytime = 0.000` | `results_g3_gpu_transformer.json -> scenarios[2]` |
| Real Multimodal VLM GPU cascade (`SigLIP-Base-224` $\to$ `SigLIP-Large-384`, 9.5× RTX 2050 ratio) | **`66.2%`** macro real GPU wall-time saved (`mean_breach = 0.045 <= 0.05`): `OxfordPets 61.2%` (> `V21 59.8%`), `PACS Photo 73.8%`, `Photo→Art 62.4%`, `Photo→Cartoon 75.7%`, `Photo→Sketch 57.7%` (`br=0.050`, > `V21 52.0%` by `+5.7 pp`); beats `PPR` by **`+37.8 pp`** and `Spertus-Stark` by **`+28.6 pp`**; `LTT` breaches **`100%`** on BOTH `Art` & `Sketch` | `results_g3b_vlm_multimodal.json -> scenarios[*]` |
| Theorem 2 Expected Excess scaling ($\beta = 0.05$, $N=50 \to 2000$) | `mean_excess = 0.0000 <= 0.05` across all 15 `(dataset, N)` cells; up to **`71.78%`** (`Occupancy_1 N=1000`, `118 ms`) & **`62.88%`** (`DryBean N=2000`, `979 ms`) | `results_g4_excess_and_ablation.json -> exp4a_expected_excess` |
| Heterogeneous cost-aware ordering ablation (CV $\approx 0.9$) | Macro gain **`+0.72 pp`** over cost-blind (`PageBlocks +2.52 pp`, `Spambase +2.02 pp`, `AReM_1 +1.57 pp`, `DryBean +0.71 pp`) | `results_g4_excess_and_ablation.json -> exp4b_heterogeneous_cost` |
| Sensitivity sweep ($\varepsilon=0.01, \alpha=0.05$) | `ARV-SR-Exact = 52.50%` (`br=0.033`) > `V21 52.05%`, `PPR 14.01%` (`+38.49 pp`), while `LTT` breaches **`0.250`** | `results_g4_excess_and_ablation.json -> exp4c_sensitivity` |

---

## 3. Non-Overclaiming & Scope Discipline Check

- **Never claim** `ARV-SR` beats i.i.d. thresholds (`LTT`) when pilot and target are strictly i.i.d. without distribution shift — we explicitly acknowledge that `LTT` achieves zero audit cost when exchangeability holds exactly, whereas `ARV-SR` pays a small audited insurance cost (~1–8%) to guarantee worst-case finite-batch fidelity under arbitrary shift.
- **Never claim** `ARV-SR` eliminates Theorem 1's small-batch barrier at $m=0$ — we explicitly highlight the negative wall-time return at $N=20, m=0$ as a core empirical confirmation of Theorem 1.
- **Post-G0 Anti-Overlap Addendum (Conformal Risk Control & VLM/Conformal Cascades):** Checked against Angelopoulos et al. (ICLR 2024, *Conformal Risk Control*) and 2024–2026 conformal cascade / selective conformal risk control (SCRC) works for VLM/LLM deferral. All such methods calibrate prediction sets or deferral thresholds on a held-out calibration split assuming exchangeability between calibration and target batches; as directly demonstrated on `PACS Photo -> Art` (36× shift) and `PACS Photo -> Sketch` (21× shift), exchangeability-based calibration suffers **100% breach rates** under real visual domain shift. Adding the SigLIP multimodal benchmark **strictly strengthens empirical breadth without weakening or altering any locked theoretical claim** from `G0`.
- **Zero leakage verified:** `verify_v24.py --strict` (`8/8 PASS`) confirmed `build_pilot_strata` takes zero target labels, G3/G3b latency weights `w_hat` use strictly pilot information, and zero `.tex`/`.pdf` manuscript files reside in git.
- **Quarantined CMU-MOSEI holdout:** Completely untouched in V24.
