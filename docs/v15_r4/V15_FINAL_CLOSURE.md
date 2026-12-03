# TRI-SACTA V15 R4 — FINAL SCIENTIFIC CLOSURE

## Executive Summary
- **Branch:** `research/v15-r4-final-scientific-closure`
- **Primary Decision:** `V15_R4_RESIDUAL_FUSION_SUPPORTED_PREDICTOR_LEVEL_ONLY`
- **Hardware:** `NVIDIA GeForce RTX 2050` (`4155.74s` for M3–M6 full pipeline)
- **External Validation:** `EXTERNAL_VALIDATION_PENDING` (protected MOSEI Phase II holdout `4,131` / `617` videos untouched)
- **Real Transport:** `REAL_TRANSPORT_NOT_RUN` (results reflect simulated nominal cost and modeled latency)

## Key Quantitative Findings (Development `cal`, `n=250`, 3 seeds `[42, 100, 2026]`)
- **Gated Residual Fusion (`E8`, `E9`)** improves predictor-level `TAV_f1` (`E9 = 0.5183`, `E8 = 0.5007` vs `E0 = 0.4634`, `E2 = 0.4420`) and reduces harm (`E9 = 0.0760`, `E8 = 0.0693` vs `E0 = 0.1213`).
- **Paired Video-Group Bootstrap (`B=2000`, seed 42):** `E8-E2` = `+0.1165` (95% CI `[+0.0489, +0.1892]`), `E4-E5` = `+0.0090` (`[-0.0449, +0.0688]`), `E9-E0` = `+0.0279` (`[-0.0280, +0.0846]`).
- **Acquisition-Policy Factorial (18 cells):** `P7_DeployableJOV` is identical to `P6_Greedy` across all banks (`0.4939` on `E0`, `0.4571` on `E4`, `0.4815` on `E9`). `E0_IndependentMLP` with `P0_LocalOnly` (`0.5110` at cost `1.0`) remains strongest in downstream `sq_macro_f1`.

## Supported vs Rejected Claims
- **Supported:** Pre-encoder masking isolates `NaN`/`Inf` unacquired inputs; Gated Residual Fusion (`E8`/`E9`) improves static `TAV_f1` over `SharedCE` (`E2`) and reduces transition harm.
- **Rejected:** `P7_DeployableJOV` does not outperform `P6_Greedy`; `E4`/`E9` do not improve downstream acquisition `sq_macro_f1` over `E0` `P0_LocalOnly`.
