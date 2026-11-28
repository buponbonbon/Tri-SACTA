# V14.1-00: Independent Audit Resolution (F1–F8)

- **F1 (Training Provenance):** Reconciled physical `data/cmu_mosei/features_cache/train` = **`1,000` utterances / `112` videos** (not `16,327`, which was raw `mosei.pkl["train"]`). Corrected in `results/v14_1/dataset_inventory.json` and `corrected_exposure_ledger.json`.
- **F2 & F3 (Reachable Oracle & Valid Counterfactuals):** `scripts/v14_1_research/state_graph_and_oracles.py` enforces monotonic transitions from `S_0 = T` (`T->TA`, `T->TV`, `T->TAV_PAR`, `TA->TAV`, `TV->TAV`) and excludes unavailable modalities/budget-infeasible paths BEFORE computing rescue/harm counts.
- **F4 (Oracle Terminology):** Pointwise correctness oracles are explicitly labeled `oracle_associated_macro_f1` (not global Macro-F1 upper bounds).
- **F5 (Withdrawn V14-06 Proposition):** Falsified by executable counterexample (`counterexample_v14_06_iff_false()` in `formal_counterexamples.py`: at `D=25ms`, `T_A=15ms`, `T_V=15ms`, sequential `T->A->V` is infeasible while parallel `T->AV_PAR` is feasible). V14-06 `iff` proposition is **WITHDRAWN**.
- **F6 (Learnability & Probes):** Evaluated `F0`–`F5` and `P0`–`P7` via 5-fold `GroupKFold` on `val+cal` (`500` utterances, `75` video clusters).
- **F7 (Prior Art):** `novelty_status = OVERLAP_IDENTIFIED` retained; classic AFA/POMDP/SPINN/DynMM/A2MT subsume elementary Bellman & VoF inequalities.
- **F8 (Synthetic CI):** Added `tests/test_v14_1_formal_and_synthetic.py` (CPU-only, zero local cache dependency) to `.github/workflows/regression-v13-2.yml`.
