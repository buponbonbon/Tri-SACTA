# Tri-SACTA — Resource-Aware Multimodal Feature Acquisition Under Service Constraints

**Tri-SACTA** is a research system and empirical evaluation framework for resource-aware multimodal feature acquisition under explicit per-request cost budgets, latency deadlines, and modality-fault workloads.

> [!NOTE]
> **Current Scientific Status:**
> - **V13.2 Experimental Foundation:** `V13_2_FOUNDATION_USABLE_WITH_DOCUMENTED_LIMITATIONS` ([docs/V13_2_FOUNDATION_CLOSURE.md](docs/V13_2_FOUNDATION_CLOSURE.md))
>   - **Phase II Confirmatory (`SequentialConfidence_0.55_0.45`):** `PHASE_II_COMPLETED` (`CONFIRMATORY_SUPPORTED` on `4,131` CMU-MOSEI utterances / `617` videos; permanently exposed and retired from V14/V15 confirmation).
>   - **Phase III Supplementary Network Emulation:** Historical pilot (`pilot_v1/`, `4,224` requests) and rectified benchmark (`rectified/`, `26,136` requests across `99` dev utterances / `12` videos).
> - **V14.3 Predictor Generalization & Decision Feasibility (`research/v14.3-predictor-generalization-and-decision-feasibility`):**
>   - **Decision:** **`V14_3_PREDICTOR_BOTTLENECK_SUPPORTED_DATA_EXPANSION_JUSTIFIED`** ([results/v14_3/final_decision.json](results/v14_3/final_decision.json))
>   - **Milestone 1 (Predictor Learning Curves):** Diagnostic `SimpleMLP` training on `20%–100%` of `train` (`186` to `1,000` samples) shows upward-sloping, unsaturated dev Macro-F1 (`T`: `0.3608 -> 0.4546`; `TA`: `0.3301 -> 0.4793`).
>   - **Milestone 3 (Learned Synthetic Recovery):** `Ridge` JOV recovers `+0.0904` utility over `Greedy` (`0.4787` vs `0.3883`) when genuine continuation structure exists.
>   - **Milestones 4–5 (Network-Conditioned Execution, `225,000` simulated queries):** On `val+cal` (`500` utterances, `75` videos, `3` seeds), `B3_Seq_0.55_0.45` (`0.5153` SQ-F1 at `RTT=20ms`) still outperforms `B8_JointCont_JOV` (`0.5118` SQ-F1, `Δ = -0.0033`, `95% CI [-0.0119, +0.0052]`).

---

## Reproduction Instructions (No Protected Holdout Rerun)
1. **CI Synthetic Regression Tests (CPU-only, no cache required):** `python -m unittest -v tests/test_v13_2_evaluator_regression.py tests/test_v13_2_runtime_safety.py tests/test_v13_2_verifier_adversarial.py tests/test_v13_2_phase2_pipeline.py tests/test_phase3_audit_integrity.py tests/test_phase3_network_emulation.py tests/test_phase3_rectified_transport.py tests/test_v14_1_formal_and_synthetic.py tests/test_v14_2_formal_and_controls.py tests/test_v14_3_synthetic_env.py`
2. **V14.3 Milestones 1, 3, 4–5:** `python scripts/v14_3_research/run_milestone1_predictors.py && python scripts/v14_3_research/run_milestone3_synthetic_recovery.py && python scripts/v14_3_research/run_milestone4_5_network_policies.py`
