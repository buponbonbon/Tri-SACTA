# V14.1-14: Final Research Decision

- **Primary Research Decision:** **`V14_1_CONTINUATION_VALUE_NOT_IDENTIFIABLE`**
- **Key Empirical Evidence (`val + cal`, `N = 500`, `75` video clusters):**
  1. **Exact Monotonic Oracle (`stage_cd_oracles_and_transitions.json`):** Flexible sequential ordering (`T -> TV` or `T -> TA`) adds `+0.0272` (`CLEAN`), `+0.0871` (`AUDIO_FEATURE_MASKING`), and `+0.0676` (`COMPOUND_FAULT`) oracle-associated Macro-F1 over fixed `T->TA->TAV`. Parallel `T->TAV_PAR` adds `0.0000` under nominal deadlines, appearing only when RTT makes 2 sequential hops exceed `D`.
  2. **Continuation Value & Probes (`stage_hij_learnability_and_probes.json`):** Out-of-group predicted continuation value `Q_hat(S_next)` from `S_0={T}` is **not identifiable** (`P7_JointCont` == `P6_JointGreedy` identically at `0.5349` SQ-F1, `1.0596` cost; binary `cont_ta_tr > 0.01` had 0 positives), and greedy probes `P4–P7` (`0.5349` SQ-F1) fail to beat `P2_Seq_0.55_0.45` (`0.5458` SQ-F1).
  3. **Theoretical Status:** V14-06's `iff` sequential-vs-parallel proposition is **WITHDRAWN**.
- **Next-Stage Prerequisites:** Do **not** launch full V15 JOV implementation on `val+cal` (`N=500`). Either (a) pivot back to V13.2 Empirical Systems Evaluation (`CONDITIONAL_MANUSCRIPT_READY_WITH_EXPLICIT_LIMITATIONS`) or (b) extract/train on a larger independent dataset (`>5,000` dev utterances) with separate author approval before testing any learned continuation-value policy.
