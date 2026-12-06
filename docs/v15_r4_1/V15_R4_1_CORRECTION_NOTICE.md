# V15 R4.1 Retraction & Correction Notice

**Date (UTC):** `2026-12-06T13:00:00Z`  
**Branch:** `research/v15-r4-final-scientific-closure`  
**Superseded Snapshot:** `20d00209f1be72091bda4e4a181d1c94e3c1e813` (and `d404fee8378a7a0979b975acd5ff2b6185512970`)

## Retracted Claims
Commit `20d0020` stated `"strict acceptance PASS"` in its commit message while `results/v15_r4/completion/acceptance_final.json` reported `INCOMPLETE` (`C15=NOT_RUN`, `C17=NOT_RUN`), and `final_decision_completion.json` reported `execution_completeness=VERIFIED_COMPLETE` despite proxy formulas in `policy_factorial_full.csv` (D01–D03), absent OOF policy fitting (D04), mean-averaged `E1_LateFusion_OOF` (D05), groupby-only resource matching (D09), and missing oracle/lambda-sweep outputs (D10–D11).

All policy factorial, resource-matching, oracle, OOF, and `execution_completeness` claims from `20d0020` are hereby formally retracted and marked `INVALIDATED_SUPERSEDED_BY_R4_1`. Historical V13.2 confirmatory artifacts remain preserved and untouched. Clean R4 predictor CSV metrics (`E0`–`E9`) are treated strictly as provisional until reconciled/reproduced with saved checkpoints, exact row IDs, and workload perturbations under `results/v15_r4_1/`.
