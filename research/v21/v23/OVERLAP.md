# What the evidence supports

This is a targeted review. We searched OpenAlex for sequential rectifying
inspection, average outgoing quality, finite population optimal group sequential
tests, linear programming for discrete stopping, and semantic filtering.
Crossref title searches included "optimal acceptance sampling plans average
outgoing quality limit", "sequential rectifying inspection sampling plans"
and "optimal sequential sampling inspection finite lots". We compared the
following records with the V22 and V23 methods. Earlier screens are in
../revision/REVISION-PRIOR-ART.md and ../v22/OVERLAP.md.

| Evidence inspected | Shared element and claim boundary |
|---|---|
| [Chung 1950](https://doi.org/10.1080/01621459.1950.10501147), abstract | Sequential finite-lot sampling predates this work. |
| [Wu et al. 2001](https://doi.org/10.1080/00207540010011018), abstract | Optimizing average total inspection with outgoing quality constraints is a direct conceptual antecedent. Full mathematical equivalence remains unresolved. |
| [Yeesa et al. 2025](https://doi.org/10.28924/2291-8639-23-2025-235), full text, Eqs. 2.1–2.2 | Rectification and average outgoing quality for single and double sampling. Our expected excess discounts the first residual mismatch and applies separately at every fixed total. A residual count always equal to one and a 50:50 mixture of zero and two have the same mean but excesses zero and 0.5. |
| [Fauß and Zoubir](https://arxiv.org/abs/1501.05870), full text | LP and dual optimization for sequential testing are established. Their two-hypothesis decision loss differs from charging residual errors on each tape. |
| [Falcon](https://arxiv.org/abs/2611.36385), §2.1 Eq. 2, and [CascadeFilter](https://arxiv.org/abs/2611.08367), full texts | Both study oracle-efficient filtering. Score-based threshold selection and collection-level quality guarantees have precedent. Uniform-order residual stopping has different actions and loss. Neither was beaten in this experiment. |
| [Li and Pei](https://doi.org/10.1016/j.eswa.2026.134067) | Publisher route returned 403. Method-level equivalence could not be checked. |

Claim only the stated combination of fixed-total excess constraints,
policy recovery, an auditable numerical upper bound and measured cadence
effects. Backward recursion is standard LP duality. The scheduled comparator
is optimized over a fixed grid. It does not represent all batched policies.
The test does not establish first publication, general dominance, ground
truth accuracy or a wall-time gain. More coverage of operations research
archives and the unresolved full texts would be needed for priority claims.

## External comparator added after review

We implemented the current confidence set in Theorem 2.1 of Waudby-Smith
and Ramdas (arXiv:2006.04347v4), using pilot-centered beta-binomial
weights. The residual stopping rule and the randomized calibration are
our adaptations. Run python v23/check_ppr.py for an independent check
using posterior mass ratios rather than mixture likelihoods.
The calibrated comparator saved 4.204% and the LP saved 5.076%. This
contrast is exploratory, conditional on uniform ordering and the chosen
prior. We also inspected BARGAIN (arXiv:2509.02896v2, section 4.1,
Algorithm 3). Its threshold search uses confidence scores and a
collection-wide accuracy target. It is relevant to the ranked audit,
but its published accuracy guarantee alone does not imply the
expected-excess constraint. We did not run it or Falcon. Keep this
limitation explicit. Li and Pei is cited for the topic identified
by the bibliographic record only.
