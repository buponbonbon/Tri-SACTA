# TRI-SACTA V15 R4.2 — Final Scientific Closure & Targeted Integrity Freeze

**Branch:** `research/v15-r4-final-scientific-closure`  
**Run ID:** `v15_r4_2_20261207T1044Z`  
**No Full Backbone Retraining:** Validated and reused all 30 R4.1 checkpoints (`E0`, `E2–E9` valid S2 OOF, all 60 `val`/`cal` `.npz` banks, and `S0/S1/S2` scaling); regenerated ONLY `E1_LateFusion_OOF` policy OOF via genuine 5-outer × 5-inner nested GroupKFold (`349.26s`, 15 outer folds, zero overlap) plus H1–H7 fixes across 8 CPU workers (`OMP/MKL/OPENBLAS=1`).

## 1. Key Repaired Findings (All Programmatically Recomputed)
- **Exact `T->TAV` Rescue / Harm (3 seeds on `cal`, H04 Fixed):**
  - `E9_GatedResidualR2`: **`rescue = 0.090667`**, **`harm = 0.092000`**, `net_delta_acc = -0.001333`.
  - `E0_IndependentMLP`: **`rescue = 0.081333`**, **`harm = 0.121333`**, `net_delta_acc = -0.040000`.
  - `E1_LateFusion_OOF`: **`rescue = 0.136000`**, **`harm = 0.094667`**, **`net_delta_acc = +0.041333`**.
- **Per-Transition Gain (`H01`) & Full 60,480-Cell Primitive Replay (`H06`):**
  - Lossless primitive `.npz` shards persisted for all `30` bank × seed pairs (`60,480` cells / `15,120,000` requests, `541.61s`).
  - `P7` (learned OOF Ridge JOV across 7 transitions) vs `P6` (OOF Ridge Greedy): utility **`0.4304` vs `0.4305`**, **action/path disagreement = `0.002378` (`0.238%`)**, **prediction disagreement = `0.000467` (`0.047%`)**.
  - Privileged Oracle `P8`: **`0.4896`** mean utility (headroom uncaptured by observable linear gain/continuation estimators).
- **Nontrivial `val`-Matched Resource Comparison (`H03`, `nontrivial_resource_matched.csv`):**
  - Across `27` context cells (`E0, E4, E9 × 3 seeds × 3 RTTs` where nontrivial `val_cost >= 1.05, acq >= 0.05` holds): **`17/27` `MATCHED`** (`cal_cost_diff <= 0.03`, costs `1.2504–2.7764`) and **`10/27` `OUT_OF_TOLERANCE_VAL`**.
  - Across the `17` matched nontrivial pairs: **mean `delta_sq_f1(P7 - P6) = -0.000027`** (~`0.0`, no incremental JOV benefit over greedy).
- **Regression & Integrity Gate (`H05`, `H07`):** `103/103` unit, mechanism recovery (`P7` strictly beats myopic `P6` on unseen synthetic tree), and adversarial verifier mutation tests pass (`Ran 103 tests in 19.652s OK`, `EXIT_CODE=0`).

## 2. Supporting R4.2 Handover Documents
- [V15_R4_2_CORRECTION_NOTICE.md](V15_R4_2_CORRECTION_NOTICE.md) — Retraction & correction notice for R4/R4.1 defects `H01–H07`
- [V15_CLAIM_EVIDENCE_MATRIX.md](V15_CLAIM_EVIDENCE_MATRIX.md) — Claim-to-artifact & verifier mapping (`M01–M12`)
- [V15_R4_2_PRIOR_ART_AND_HANDOVER.md](V15_R4_2_PRIOR_ART_AND_HANDOVER.md) — Prior-art overlap, external validation scope & `(a)–(g)` handover index
- [V15_REPRODUCTION.md](V15_REPRODUCTION.md) — Exact reproduction & verification commands

## 3. Publication Scope & V16 Boundary
- **`execution_acceptance`:** `PASS` (local `C01–C16`; remote `C17` recorded separately via two-step receipt).
- **`scientific_disposition`:** `V15_COMPLETED_NO_ROBUST_ACQUISITION_BENEFIT_PREDICTOR_EFFECT_EXPLORATORY_ONLY`.
- **`publication_readiness`:** `NOT_READY_DEVELOPMENT_CLOSURE_ONLY` (`EXTERNAL_VALIDATION_PENDING`, `REAL_TRANSPORT_NOT_RUN`, `OVERLAP_IDENTIFIED`). Novelty >8/10 target belongs to a future theory-first V16 authorization.
