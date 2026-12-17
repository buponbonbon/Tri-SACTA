# Fresh held-out comparison

Locked before fitting either pair or inspecting outcome labels.
Use UCI Dry Bean and Letter Recognition. Both are new to the V21 audit.
Split stratified with seed 22021 into 50% training, 20% pilot, 30% held out.
Cheap classifier uses the first four numeric features. Full classifier uses
all sixteen. Both are 128-tree ExtraTrees classifiers, minimum leaf size
4, seeds 22022 and 22023. No cost claim about acquiring physical features.

For each batch define m=floor(.02N), alpha=.05 and an audit cap floor(.2N).
Calculate the V21 planner and all its controls, including both planning
ablations. Compare a prespecified two-region rule sharing the same cap.
For each ranking try two deterministic fractions, 35% and 65%, to split
it. Each disjoint region has its own residual rank rule and error allowance.
Use risk 1-sqrt(.95) independently in both regions, and the global cap on
their combined sample size. Search region allowance shares 25, 50 and 75%
of m. For each region search the first qualifying sample size for quotas
0,1,2,4,8,16,32 and 64, plus the deterministic no-audit fallback. Optimize
the combined exact expected number of saved calls on the rescaled pilot
outcomes. All ranks, splits and allocations are frozen before opening
target full predictions.

Score exact expected savings on the realized target tape and exact
individual and simultaneous regional breach probabilities. Report the
strongest comparator across all admissible single-region residual rules
in the V21 suite and the original design. A useful empirical improvement
is >=5 percentage points with no risk relaxation. Report both corpora,
even if only one meets the target or neither does. Exact expectations
remove Monte Carlo selection error. The experiment is an additional
held-out comparison, not a replacement for the original V21 evidence.
