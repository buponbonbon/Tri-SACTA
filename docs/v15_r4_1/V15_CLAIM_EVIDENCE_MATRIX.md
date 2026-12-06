# V15 R4.1 Claim-to-Evidence Matrix

| Claim / Question | Status | Quantitative Evidence | Source Artifact |
|---|---|---|---|
| Data & split provenance clean, no Phase II / test use | **VERIFIED_COMPLETE** | `S0=1000/112`, `S1=2010/261`, `S2=4014/525`, `val=250/29`, `cal=250/46` | [frozen_protocol.json](file:///c:/Users/ASUS/Desktop/Tri-SACTA/results/v15_r4_1/protocol/frozen_protocol.json) |
| `L_R2` offers unique gain beyond extra destination CE (`E4` vs `E6`) | **NOT_SUPPORTED** | `E4-E6 = -0.0055`, 95% CI `[-0.0320, +0.0168]` | [paired_bootstrap_3seed.json](file:///c:/Users/ASUS/Desktop/Tri-SACTA/results/v15_r4_1/analysis/paired_bootstrap_3seed.json) |
| Residual gating (`E8` vs `E7`) improves `TAV_f1` | **NOT_SUPPORTED** | `E8-E7 = -0.0229`, 95% CI `[-0.0543, +0.0127]` | [paired_bootstrap_3seed.json](file:///c:/Users/ASUS/Desktop/Tri-SACTA/results/v15_r4_1/analysis/paired_bootstrap_3seed.json) |
| `E9` beats `E0` in `TAV_f1` reliably across groups | **INCONCLUSIVE / EXPLORATORY** | `E9-E0 = +0.0228`, 95% CI `[-0.0081, +0.0496]` (crosses 0) | [paired_bootstrap_3seed.json](file:///c:/Users/ASUS/Desktop/Tri-SACTA/results/v15_r4_1/analysis/paired_bootstrap_3seed.json) |
| Deployable JOV (`P7`) improves matched-cost SQ-F1 over Greedy (`P6`) | **VERIFIED_NEGATIVE** | `delta_sq_f1 = 0.0` at val-matched cost (`tol <= 0.03`); `0.4289` vs `0.4292` across 60,480 cells | [resource_matched_comparison.csv](file:///c:/Users/ASUS/Desktop/Tri-SACTA/results/v15_r4_1/analysis/resource_matched_comparison.csv) |
| Independent metric recomputation matches primary pipeline | **VERIFIED_COMPLETE** | `max_abs_diff = 5.55e-17` | [independent_recomputation.json](file:///c:/Users/ASUS/Desktop/Tri-SACTA/results/v15_r4_1/validation/independent_recomputation.json) |
| External validation / Real transport | **PENDING / NOT_RUN** | Development-only closure (`cal` exposed); simulated nominal costs | [V15_R4_1_PRIOR_ART_AND_EXTERNAL.md](file:///c:/Users/ASUS/Desktop/Tri-SACTA/docs/v15_r4_1/V15_R4_1_PRIOR_ART_AND_EXTERNAL.md) |
