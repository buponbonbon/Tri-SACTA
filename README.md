# Tri-SACTA — Resource-Aware Multimodal Feature Acquisition Under Service Constraints

**Tri-SACTA** is a research system and empirical evaluation framework for resource-aware multimodal feature acquisition under explicit per-request cost budgets, latency deadlines, and modality-fault workloads.

> [!NOTE]
> **Current Scientific Status:**
> - **V13.2 Experimental Foundation:** `V13_2_FOUNDATION_USABLE_WITH_DOCUMENTED_LIMITATIONS` ([docs/V13_2_FOUNDATION_CLOSURE.md](docs/V13_2_FOUNDATION_CLOSURE.md))
>   - **Phase II Confirmatory (`SequentialConfidence_0.55_0.45`):** `PHASE_II_COMPLETED` (`CONFIRMATORY_SUPPORTED` on `4,131` CMU-MOSEI utterances / `617` videos; permanently exposed and retired from V14/V15 confirmation).
>   - **Phase III Supplementary Network Emulation:** Historical pilot (`pilot_v1/`, `4,224` requests) and rectified benchmark (`rectified/`, `26,136` requests across `99` dev utterances / `12` videos).
> - **V14.1 Formal Validity & Identifiability Audit (`research/v14.1-formal-validity-and-identifiability`):**
>   - **Decision:** **`V14_1_CONTINUATION_VALUE_NOT_IDENTIFIABLE`** ([docs/v14_1/V14_1_14_FINAL_RESEARCH_DECISION.md](docs/v14_1/V14_1_14_FINAL_RESEARCH_DECISION.md))
>   - **Physical Training Cache:** `1,000` utterances / `112` videos (correcting V14's `16,327` raw-partition figure).
>   - **Key Finding:** V14-06's `iff` proposition is **WITHDRAWN**; out-of-group continuation value from `S_0={T}` is not identifiable on `val+cal` (`N=500`), and learned probes (`P4–P7`: `0.5349` SQ-F1) do not beat `SequentialConfidence_0.55_0.45` (`0.5458` SQ-F1). V15 is **not** implemented.

---

## Reproduction Instructions (No Protected Holdout Rerun)
1. **CI Synthetic Regression Tests (CPU-only, no cache required):** `python -m unittest -v tests/test_v13_2_evaluator_regression.py tests/test_v13_2_runtime_safety.py tests/test_v13_2_verifier_adversarial.py tests/test_v13_2_phase2_pipeline.py tests/test_phase3_audit_integrity.py tests/test_phase3_network_emulation.py tests/test_phase3_rectified_transport.py tests/test_v14_1_formal_and_synthetic.py`
2. **Read-Only Phase II Verification:** `python scripts/publication_audit/verify_phase2_integrity.py`
3. **V14.1 Dev-Only Diagnostics (`val+cal`):** `python scripts/v14_1_research/state_graph_and_oracles.py && python scripts/v14_1_research/learnability_and_probes.py`
