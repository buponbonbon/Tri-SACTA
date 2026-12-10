# V18 locked evaluation

V18 combines a running intersection of group-panel confidence regions
with a bounded, control-variate utility score observed in disjoint
blocks of unpaired and paired groups. The manuscript retains all V16
and V17 outcomes. This experiment tests the additional score on fresh
simulations.

## Method

Freeze the V16 binary payoffs. From a separate pilot of 32 paired
groups, fit a pair of linear marginal control variates for each
nonconstant V17 policy direction. Minimize the pilot residual
variance plus one quarter of each marginal component variance and
ridge coefficient 0.001. Shrink toward zero until the guaranteed
range of the combined score is at most 1.15 times the unsplit
score range. Freeze the coefficients. Each inference block uses
four A groups, four V groups and one paired group. Its score is
the paired residual plus the mean of each corresponding marginal
component. Assign 80% of alpha to cell constraints and 20% to
the block-score directions. Intersect all observed checkpoint
constraints before solving the policy certificate.

Use the existing frozen V17 betting grid for every method. Include
the pilot groups in the cell inference of **all** methods. The
V18 block scores exclude all pilot groups. The paired-score
ablation may use the pilot rows because its directions are fixed
and it fits no coefficients to the pilot.

## Primary comparison

Use the three V17 joint laws and concentrations 0.3, 3 and 30,
with 12 new replicates per cell and NumPy seed sequence rooted at
20261808. All groups contain 64 dependent observations from the
V17 Dirichlet-multinomial model. The three streams are independent
at the group level. Evaluate after 32, 128, 512 and 1024 inference
blocks, with the same 32 additional paired pilot groups at each
look. Set the practical utility threshold to 0.02 and alpha to
0.05. Use the exact common-law LP at each checkpoint.

- V17 cell-wise betting at the current checkpoint.
- V17 cell-wise betting with the same running intersection.
- Unsplit paired utility scores with the same error split and
  running intersection, to isolate the control variates.
- V18 blocked control-variate scores with the same running
  intersection.

A win requires at least 10% smaller mean final width than a
comparator, zero additional wrong decisions and valid comparable
final intervals on all 108 paths. Report each comparator, all
empty and unresolved cases, and empirical coverage over all four
looks. Report both the original V17 independent CH-SIMS result
and any V18 replay of it as different evidentiary records.
