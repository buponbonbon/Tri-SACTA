# V15 R4.1 — Source-Verified Prior-Art Review & External Validation Inventory

## 1. Hostile Prior-Art Review (Verified Primary Sources)
1. **A2MT — Active Acquisition for Multimodal Temporal Data: A Challenging Decision-Making Task**  
   - **Authors & Venue:** Jannik Kossen, Cătălina Cangea, Eszter Vértes, Andrew Jaegle, Viorica Patraucean, Ira Ktena, Nenad Tomasev, Danielle Belgrave; *Transactions on Machine Learning Research (TMLR)*, `arXiv:2211.05039`, DOI: `10.48550/arXiv.2211.05039`.  
   - **Overlap:** Establishes the sequential multimodal active feature acquisition formulation under cost budgets.

2. **DynMM — Dynamic Multimodal Fusion**  
   - **Authors & Venue:** Zihui Xue, Radu Marculescu; *CVPR 2023 MULA Workshop*, `arXiv:2204.00102`, DOI: `10.48550/arXiv.2204.00102`.  
   - **Overlap:** Input-dependent dynamic multimodal gating and budgeted multimodal computation.

3. **GMU — Gated Multimodal Units for Information Fusion**  
   - **Authors & Venue:** John Arevalo, Thamar Solorio, Manuel Montes-y-Gómez, Fabio A. González; `arXiv:1702.01992`, DOI: `10.48550/arXiv.1702.01992`.  
   - **Overlap:** Directly subsumes sigmoid multiplicative gating (`E8`, `E9`) over multimodal representations.

4. **Positive-Congruent Training: Towards Regression-Free Model Updates**  
   - **Authors & Venue:** Sijie Yan, Yuanjun Xiong, Kaustav Kundu, Shuo Yang, Siqi Deng, Meng Wang, Wei Xia, Stefano Soatto; *IEEE/CVF CVPR 2021*, pp. 14299–14308, `arXiv:2011.09161`, DOI: `10.48550/arXiv.2011.09161`.  
   - **Overlap:** Penalizing "negative flips" on previously correct predictions directly overlaps with `L_R2` (`E4`) and correctness-weighted CE (`E5`). Combined with our gradient identity `∇z L_R2 = c_S * p * (softmax(z) - onehot(y))` and empirical comparison against `E6_SharedExtraDestCE`, V15 R4.1 claims no novel learning principle for `L_R2`.

## 2. Claim-Subsumption Disposition
- **`L_R2` Harm Objective (`E4`):** Subsumed by Positive-Congruent Training & probability-weighted CE; empirically matched or outperformed by extra destination CE (`E6 = 0.4886` vs `E4 = 0.4831`, `E4-E6 = -0.0055`, CI `[-0.0320, +0.0168]`).
- **Gated Residual Fusion (`E8`/`E9`):** Subsumed by GMU/DynMM architectural gating; development `TAV_f1` gain over `E0` (`E9-E0 = +0.0228`, CI `[-0.0081, +0.0496]`) is exploratory and does not yield downstream matched-resource policy superiority.
- **Deployable JOV (`P7`):** Validated Bellman continuation via OOF Ridge produces zero matched-resource gain over greedy `P6` (`delta_sq_f1 = 0.0` at val-matched operating points).

## 3. External Validation Inventory
- **CMU-MOSEI Protected Holdout (4,131 utterances / 617 videos) & Historical Test (500 utterances):** Permanently retired / quarantined; NOT accessed or evaluated in R4.1.
- **CMU-MOSI (Multimodal Opinion Sentiment Intensity):** Eligible future candidate dataset (3-class sentiment mapping via sign of sentiment score, `768/74/35` aligned SDK dimensions), subject to speaker/video deduplication against CMU-MOSEI and a separate future confirmation protocol.
- **Status:** `EXTERNAL_VALIDATION_PENDING` (development-only closure in R4.1).
