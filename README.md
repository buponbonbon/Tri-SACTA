# Tri-SACTA — Resource-Aware Multimodal Feature Acquisition Under Service Constraints

**Tri-SACTA** is a research system and empirical evaluation framework for resource-aware multimodal feature acquisition under explicit per-request cost budgets, latency deadlines, and modality-fault workloads.

> [!NOTE]
> **Current Scientific Status:**
> - **V13.2 Experimental Foundation:** `V13_2_FOUNDATION_USABLE_WITH_DOCUMENTED_LIMITATIONS` ([docs/V13_2_FOUNDATION_CLOSURE.md](docs/V13_2_FOUNDATION_CLOSURE.md))
>   - **Phase II Confirmatory (`SequentialConfidence_0.55_0.45`):** `PHASE_II_COMPLETED` (`CONFIRMATORY_SUPPORTED` on `4,131` CMU-MOSEI utterances / `617` videos; permanently exposed and retired from V14/V15 confirmation).
>   - **Phase III Supplementary Network Emulation:** Historical pilot (`pilot_v1/`, `4,224` requests) and rectified benchmark (`rectified/`, `26,136` requests across `99` dev utterances / `12` videos).
> - **V14.2 Failure Attribution & Objective Audit (`research/v14.2-failure-attribution-and-objective-reformulation`):**
>   - **Decision:** **`V14_2_CONTINUATION_BENEFIT_NOT_DEMONSTRATED`** ([docs/v14_2/V14_2_FAILURE_ATTRIBUTION_AND_DECISION.md](docs/v14_2/V14_2_FAILURE_ATTRIBUTION_AND_DECISION.md))
>   - **Key Finding:** Nested `GroupKFold` continuation targets fixed V14.1's zero-clipping artifact, and `VoF` (`0.075`) + generic Bellman parity (`0.0` diff) are verified on synthetic controls; however, on `val+cal` (`N=500`, `75` videos), `B10_JointCont` (`0.5414` SQ-F1 at `lam=0.01`) does not outperform `SequentialConfidence_0.55_0.45` (`0.5458` SQ-F1). V15 is **not** initiated.

---

## Reproduction Instructions (No Protected Holdout Rerun)
1. **CI Synthetic Regression Tests (CPU-only, no cache required):** `python -m unittest -v tests/test_v13_2_evaluator_regression.py tests/test_v13_2_runtime_safety.py tests/test_v13_2_verifier_adversarial.py tests/test_v13_2_phase2_pipeline.py tests/test_phase3_audit_integrity.py tests/test_phase3_network_emulation.py tests/test_phase3_rectified_transport.py tests/test_v14_1_formal_and_synthetic.py tests/test_v14_2_formal_and_controls.py`
2. **Read-Only Phase II Verification:** `python scripts/publication_audit/verify_phase2_integrity.py`
3. **V14.2 Dev-Only Attribution (`val+cal`):** `python scripts/v14_2_research/run_v14_2_attribution.py`
