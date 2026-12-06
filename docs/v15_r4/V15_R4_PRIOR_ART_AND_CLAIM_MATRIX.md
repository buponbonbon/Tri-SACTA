# V15 R4 — Hostile Prior-Art Review & Claim-Subsumption Matrix

## 1. Closest Prior Art
1. **A2MT (Anytime Adaptive Multimodal Transformer)** — Dynamic modality acquisition under resource budgets. Overlaps with adaptive multimodal acquisition and early-exit/anytime prediction.
2. **DynMM (Dynamic Multimodal Fusion, Xue & Marculescu, CVPR 2023)** — Input-dependent dynamic gating across modality branches. Overlaps with gated multimodal fusion.
3. **GMU (Gated Multimodal Units, Arevalo et al., 2017)** — Sigmoid gating over modality representations. Subsumes basic scalar evidence gating (`E8`).
4. **Positive-Congruent Training (Yan et al., CVPR 2021)** — Penalizing regressions on previously correct predictions ("negative flips") when updating models. Directly overlaps with `L_harm` (`R2`) and correctness-weighted CE (`E5`).

## 2. Claim-Subsumption Matrix
| Mechanism | Status | Notes |
|---|---|---|
| Shared subset masked pooling (`E2`) | **Established** | Standard modality-dropout / masked pooling. |
| R2 harm penalty (`E4`) | **Directly subsumed** | Gradient identity `∇z L_R2 = c_S * p * (softmax(z) - onehot(y))` is probability-weighted CE on source-correct samples; no robust gain over `E5` (WCE). |
| Gated residual evidence (`E8`/`E9`) | **Straightforward adaptation** | Subsumed by GMU/DynMM at predictor level; improves static `TAV_f1` over `E2` but does not yield downstream acquisition-policy superiority over `E0`. |
| Deployable JOV (`P7`) | **Not supported** | No robust incremental benefit demonstrated over greedy/baselines in 60,480-cell factorial. |
