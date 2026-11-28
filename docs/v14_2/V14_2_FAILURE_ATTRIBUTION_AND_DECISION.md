# Tri-SACTA V14.2 — Failure Attribution, Objective Reformulation & Decision Analysis

- **Branch:** `research/v14.2-failure-attribution-and-objective-reformulation`
- **Decision:** **`V14_2_CONTINUATION_BENEFIT_NOT_DEMONSTRATED`**
- **Formal Corrections (Stage B):**
  - Corrected `VoF = 0.675 - max(0.600, 0.580) = 0.075` (fixing V14.1's `0.095`).
  - Constructed a valid counterexample to V14-06's `iff` proposition where all stated assumptions hold (`D=50ms >= 13ms`, `lhs=0.65 > rhs=0.01`), yet `AV_PARALLEL` strictly outperforms sequential (`0.675` vs `0.5238`).
  - Verified generic recursive Bellman solver against exhaustive policy enumeration across 20 random 2-stage trees (`max_abs_diff = 0.0`).
- **Failure Attribution (`H1–H6`, `val + cal`, `N = 500`, `75` videos):**
  - **H3 (Objective Mismatch — `SUPPORTED`):** `lambda >= 0.04` collapses both `B9_JointGreedy` and `B10_JointCont` to `Text-only` (`1.00–1.04` cost).
  - **H2 (Estimation — `PARTIALLY_SUPPORTED`):** Nested `GroupKFold` Ridge continuation targets fixed V14.1's zero-clipping artifact (`11.35%` positive at `lam=0.02`, `17.65%` at `lam=0.01`), yet `B10_JointCont` (`0.5414` SQ-F1 at `lam=0.01`, `0.5254` at `lam=0.02`) still trails `SequentialConfidence_0.55_0.45` (`0.5458` SQ-F1).
  - **H4 (Network Context — `SUPPORTED`):** At `D=30ms` and `RTT=10–20ms`, parallel `TAV` adds `+2.6%` oracle accuracy (`0.700` vs `0.674`) over sequential-only.
  - **I6 (In-Sample Backbone Optimism):** `train` (`N=1,000`) has `0.716` (`T`) / `0.752` (`TAV`) accuracy vs `0.542` / `0.528` on `val+cal`.
- **Recommendation:** Do **not** implement V15 JOV on CMU-MOSEI. Proceed with the **V13.2 Empirical Systems Evaluation** manuscript (`CONDITIONAL_MANUSCRIPT_READY_WITH_EXPLICIT_LIMITATIONS`).
