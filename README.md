# Tri-SACTA — Resource-Aware Multimodal Feature Acquisition Under Service Constraints

**Tri-SACTA** is a research system and empirical evaluation framework for resource-aware multimodal feature acquisition under explicit per-request cost budgets, latency deadlines, and modality-fault workloads.

> [!IMPORTANT]
> **Scientific Status Summary (Authoritative as of V15 R4.1 Closure):**
> - **V13.2 Experimental Foundation (Historical Confirmatory — Preserved):** `V13_2_FOUNDATION_USABLE_WITH_DOCUMENTED_LIMITATIONS` (Phase II `CONFIRMATORY_SUPPORTED` on `4,131` CMU-MOSEI utterances / `617` videos; permanently retired from V14/V15 reuse).
> - **V14–V14.3 Decision-Mechanism Research:** Established predictor bottleneck and data-scaling hypothesis (`V14_3_PREDICTOR_BOTTLENECK_SUPPORTED_DATA_EXPANSION_JUSTIFIED`).
> - **V15 R4 (Retracted Incomplete Execution at `20d0020` & `d404fee`):** Prior claims of `"strict acceptance PASS"` and `"VERIFIED_COMPLETE"` in `20d0020` are formally retracted ([V15_R4_1_CORRECTION_NOTICE.md](docs/v15_r4_1/V15_R4_1_CORRECTION_NOTICE.md)).
> - **V15 R4.1 Final Development Closure (`research/v15-r4-final-scientific-closure`, Run `v15_r4_1_20261206T1258Z`):**
>   - **`execution_acceptance`: `PASS`** (independent verifier [verify.py](scripts/v15_r4_1_research/verify.py) passed `C01–C16`)
>   - **`development_cycle`: `CLOSED`**
>   - **`scientific_disposition`: `V15_COMPLETED_NO_ROBUST_ACQUISITION_BENEFIT_PREDICTOR_EFFECT_EXPLORATORY_ONLY`**
>   - **`publication_readiness`: `NOT_READY_DEVELOPMENT_CLOSURE_ONLY`** (`EXTERNAL_VALIDATION_PENDING`, `REAL_TRANSPORT_NOT_RUN`, `OVERLAP_IDENTIFIED`)

---

## V15 R4.1 Quantitative Findings (Exposed Development `cal`, `n=250`, `46` Videos, 3 Seeds `[42, 100, 2026]`)

| Finding Axis | Observed Result | Verdict |
|---|---|---|
| **Predictor (`E6_SharedExtraDestCE` vs `E4_SharedR2Harm`)** | `0.4886` vs `0.4831` (`E4-E6 = -0.0055`, 95% CI `[-0.0320, +0.0168]`) | `L_R2` subsumed by extra destination CE & Positive-Congruent Training |
| **Gated Residual (`E9` vs `E0`, `E8` vs `E7`)** | `E9=0.4863`, `E0=0.4634` (`+0.0228`, CI `[-0.0081, +0.0496]`); `E8-E7 = -0.0229` | Exploratory only; CI crosses 0 |
| **60,480-Cell Policy Factorial (`10x3x14x8x18`)** | `P7` (OOF Ridge JOV) = `0.4289` vs `P6` (Greedy) = `0.4292` utility (`0.088%` disagree) | **No robust JOV gain** (`delta_sq_f1 = 0.0` at val-matched cost) |
| **Privileged Oracle (`P8`) Headroom** | `0.4896` mean utility (`E0+P8 SQ-F1 = 0.4782` vs `E0+P0 = 0.4143`) | Headroom exists, uncaptured by observable Ridge estimators |

Full report: [docs/v15_r4_1/V15_FINAL_CLOSURE.md](docs/v15_r4_1/V15_FINAL_CLOSURE.md) · Claim matrix: [docs/v15_r4_1/V15_CLAIM_EVIDENCE_MATRIX.md](docs/v15_r4_1/V15_CLAIM_EVIDENCE_MATRIX.md)

---

## Reproduction Instructions (V15 R4.1)
1. **CPU-Only Synthetic & Verifier CI Suite:**
   ```powershell
   python -m unittest -v tests/test_v15r4_synthetic.py tests/test_v15r41_synthetic_and_verifier.py tests/test_v15r3_phase_a.py tests/test_v14_3_synthetic_env.py
   ```
2. **Full Resumable R4.1 Pipeline (uses local S0/S1/S2/val/cal caches; no protected test/Phase II access):**
   ```powershell
   python -m scripts.v15_r4_1_research.run --stage all --resume
   ```
3. **Strict Independent Acceptance Verifier:**
   ```powershell
   python -m scripts.v15_r4_1_research.verify --strict --run-dir results/v15_r4_1
   ```
