# Tri-SACTA — Resource-Aware Multimodal Feature Acquisition Under Service Constraints

**Tri-SACTA** is a research system and empirical evaluation framework for resource-aware multimodal feature acquisition under explicit per-request cost budgets, latency deadlines, and modality-fault workloads.

> [!NOTE]
> **Current Scientific Status:**
> - **V13.2 Experimental Foundation:** `V13_2_FOUNDATION_USABLE_WITH_DOCUMENTED_LIMITATIONS` (Phase II `CONFIRMATORY_SUPPORTED` on `4,131` CMU-MOSEI utterances / `617` videos; retired from V14/V15 confirmation).
> - **V14–V14.3 Decision-Mechanism Research:** `V14_3_PREDICTOR_BOTTLENECK_SUPPORTED_DATA_EXPANSION_JUSTIFIED`.
> - **V15 Scalable Predictor Foundation & Acquisition-Aware Fusion (`research/v15-scalable-predictors-and-acquisition-aware-fusion`):**
>   - **Decision:** **`V15_DATA_SCALING_SUPPORTED_PREDICTOR_FOUNDATION_IMPROVED`** ([results/v15/final_decision.json](results/v15/final_decision.json))
>   - **Data Expansion (`S0: 1,000 -> S1: 2,010 -> S2: 4,014`):** `Track A` (`SimpleMLP`) `A3_Seq_0.55_0.45` improves `0.5403 -> 0.5580` SQ-F1 (`1.4824` cost); `A0_Text` improves `0.5349 -> 0.5494`.
>   - **Architecture & `L_harm`:** `TrackC_SharedAcqAware` achieves `0.5556` `T`-only SQ-F1 and halves harm (`0.0627` vs `0.1000`), but suppresses rescue (`0.0613` vs `0.1187`).
>   - **Corrected JOV (`A8`):** Matches `A7_JointGreedy` (`0.5530` on `P2`) because `I(feasible_V) = 0` at `RTT=20ms, D=30ms`.

---

## Reproduction Instructions (No Protected Holdout Rerun)
1. **CI Synthetic Regression Tests (CPU-only, no cache required):** `python -m unittest -v tests/test_v13_2_evaluator_regression.py tests/test_v13_2_runtime_safety.py tests/test_v13_2_verifier_adversarial.py tests/test_v13_2_phase2_pipeline.py tests/test_phase3_audit_integrity.py tests/test_phase3_network_emulation.py tests/test_phase3_rectified_transport.py tests/test_v14_1_formal_and_synthetic.py tests/test_v14_2_formal_and_controls.py tests/test_v14_3_synthetic_env.py tests/test_v15_synthetic.py`
2. **V15 Pipeline:** `python scripts/v15_research/extract_v15_train_features.py && python scripts/v15_research/train_v15_predictors.py && python scripts/v15_research/train_and_eval_tracks.py && python scripts/v15_research/run_v15_policy_factorial.py`
