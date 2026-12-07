# Tri-SACTA — Resource-Aware Multimodal Feature Acquisition Under Service Constraints

**Tri-SACTA** is a research system and empirical evaluation framework for resource-aware multimodal feature acquisition under explicit per-request cost budgets, latency deadlines, and modality-fault workloads.

> [!IMPORTANT]
> **Scientific Status Summary (Authoritative as of V15 R4.2 Targeted Final Freeze):**
> - **V13.2 Historical Confirmatory Foundation (Preserved Untouched):** `V13_2_FOUNDATION_USABLE_WITH_DOCUMENTED_LIMITATIONS` (Phase II `CONFIRMATORY_SUPPORTED` on `4,131` CMU-MOSEI utterances / `617` videos; retired from V14/V15 reuse).
> - **V15 R4 / R4.1 Provisional/Retracted Audits (`20d0020`, `9551298`):** Superseded by R4.2 (`docs/v15_r4_2/V15_R4_2_CORRECTION_NOTICE.md`).
> - **V15 R4.2 Final Development Freeze (`research/v15-r4-final-scientific-closure`, Run `v15_r4_2_20261207T1044Z`):**
>   - **`execution_acceptance`:** `PASS` ([verify.py](scripts/v15_r4_2_research/verify.py) independently verified `C01–C16`)
>   - **`scientific_disposition`:** `V15_COMPLETED_NO_ROBUST_ACQUISITION_BENEFIT_PREDICTOR_EFFECT_EXPLORATORY_ONLY`
>   - **`publication_readiness`:** `NOT_READY_DEVELOPMENT_CLOSURE_ONLY` (`EXTERNAL_VALIDATION_PENDING`, `REAL_TRANSPORT_NOT_RUN`, `OVERLAP_IDENTIFIED`)

---

## V15 R4.2 Verified Summary (`cal`, `n=250`, `46` Videos, 3 Seeds `[42, 100, 2026]`)

| Finding Axis | Exact Recomputed Result | Disposition |
|---|---|---|
| **Predictor (`E6_SharedExtraDestCE` vs `E4_SharedR2Harm`)** | `0.4886` vs `0.4831` (`E4-E6 = -0.0055`, 95% CI `[-0.0320, +0.0168]`) | `L_R2` subsumed by extra destination CE & Positive-Congruent Training |
| **Exact `T->TAV` Rescue / Harm (`E9` vs `E0`)** | `E9`: `0.090667 / 0.092000`; `E0`: `0.081333 / 0.121333` | Modest exploratory reduction in harm, net `-0.0013` |
| **Nontrivial Resource Matching (`P7` vs `P6`)** | `17/27` contexts `MATCHED` (`tol <= 0.03`, costs `1.25–2.78`), mean `delta_sq_f1 = -0.000027` | **No robust JOV incremental benefit** |
| **60,480-Cell Primitive Replay (`15.12M` requests)** | `P7` vs `P6` utility `0.4304` vs `0.4305` (action diag `0.238%`, oracle `P8 = 0.4896`) | Oracle headroom uncaptured by linear OOF policies |

See [docs/v15_r4_2/V15_FINAL_CLOSURE.md](docs/v15_r4_2/V15_FINAL_CLOSURE.md) and [docs/v15_r4_2/V15_REPRODUCTION.md](docs/v15_r4_2/V15_REPRODUCTION.md).

---

## Reproduction Instructions (V15 R4.2)
1. **CPU-Only CI Suite:**
   ```powershell
   python -m unittest -v tests/test_v15r3_phase_a.py tests/test_v15r4_synthetic.py tests/test_v15r41_synthetic_and_verifier.py tests/test_v15r42_integrity_and_mutations.py
   ```
2. **Full R4.2 Pipeline & Strict Verifier:**
   ```powershell
   python -m scripts.v15_r4_2_research.run --stage all --workers 8 --resume
   python -m scripts.v15_r4_2_research.verify --strict --run-dir results/v15_r4_2
   ```
