# TRI-SACTA V15 R4.1 — Final Scientific Closure

**Branch:** `research/v15-r4-final-scientific-closure`  
**Run ID:** `v15_r4_1_20261206T1258Z`  
**Verdicts:**
- **Execution Acceptance:** `PASS` (all `C01–C16` independently verified by [verify.py](file:///c:/Users/ASUS/Desktop/Tri-SACTA/scripts/v15_r4_1_research/verify.py))
- **Development Cycle:** `CLOSED`
- **Scientific Disposition:** `V15_COMPLETED_NO_ROBUST_ACQUISITION_BENEFIT_PREDICTOR_EFFECT_EXPLORATORY_ONLY`
- **Publication Readiness:** `NOT_READY_DEVELOPMENT_CLOSURE_ONLY` (`EXTERNAL_VALIDATION_PENDING`, `REAL_TRANSPORT_NOT_RUN`, `OVERLAP_IDENTIFIED`)

## 1. Authoritative Evidence Summary
### 1.1 Predictor Evaluation (`cal`, `n=250`, 3 seeds `[42, 100, 2026]`, saved local checkpoints)
- `E6_SharedExtraDestCE`: **0.4886** TAV Macro-F1 (beats `E4_SharedR2Harm = 0.4831`).
- `E9_GatedResidualR2`: **0.4863** TAV Macro-F1 (`E0_IndependentMLP = 0.4634`, `E8_GatedResidualCE = 0.4404`, `E1_LateFusion_OOF = 0.4617`).
- **3-Seed Paired Video-Group Bootstrap (`B=2000`, seed `1320`):**
  - `E4 - E6`: **`-0.0055`** (95% CI `[-0.0320, +0.0168]`) → **`L_R2` gives no advantage once extra destination CE exposures are controlled.**
  - `E4 - E5` (WCE): **`+0.0209`** (95% CI `[-0.0039, +0.0455]`) → CI includes 0.
  - `E8 - E7` (Gate specificity): **`-0.0229`** (95% CI `[-0.0543, +0.0127]`) → no gate benefit over residual CE.
  - `E9 - E0`: **`+0.0228`** (95% CI `[-0.0081, +0.0496]`) → CI includes 0; exploratory only.
  - `E9 - E8`: **`+0.0459`** (95% CI `[+0.0098, +0.0784]`) → reflects recovery over `E8`'s weaker baseline rather than beating `E6`.

### 1.2 Full 60,480-Cell Acquisition Policy Factorial & Resource Matching
- **Dimensions:** `10` predictor banks × `3` seeds × `14` policies (`P0..P8`) × `8` real perturbed/masked workloads × `3` RTT × `2` deadlines × `3` budgets = **`60,480` cells** (`15,120,000` simulated request outcomes).
- **`P7` (OOF Ridge JOV) vs `P6` (OOF Ridge Greedy):** Mean utility `0.4289` vs `0.4292` (action disagreement rate `0.088%`). At val-matched cost (`tol <= 0.03`), **`delta_sq_f1 = 0.0`** across `E0`, `E4`, and `E9` (`P6` and `P7` collapse to `cost=1.0`).
- **Privileged Oracle (`P8`) vs Learned Policies:** `P8` utility **`0.4896`** vs `P6`/`P7` **`0.4292` / `0.4289`** — genuine headroom exists in the environment, showing learned observable-only Ridge estimators cannot reliably predict downstream value on this task/sample budget.
- **Workloads & Boundary:** `BLACKOUT` strictly produces `sq_macro_f1 = 0.0` and `coverage = 0.0`. Across all deployable combinations, simple `E0_IndependentMLP + P0` (`0.4143` mean SQ-F1 at `0.9000` cost) remains competitive with or stronger than acquired adaptive policies.

## 2. Retracted Prior Snapshot
All execution/policy claims from `20d0020` and `d404fee` are retracted and superseded (see [V15_R4_1_CORRECTION_NOTICE.md](file:///c:/Users/ASUS/Desktop/Tri-SACTA/docs/v15_r4_1/V15_R4_1_CORRECTION_NOTICE.md)). V13.2 historical Phase II artifacts remain untouched and preserved.
