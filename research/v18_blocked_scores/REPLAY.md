# V18 replay of the existing CH-SIMS evaluation

Reuse the V17 source-video split, predictors and preprocessing from
the released feature arrays. Treat training video groups as the
pilot for the control variates. No held-out outcome enters the fit.
Use the same held-out assignment of A, V and paired groups. Two
inference blocks are possible. At look t, the comparison has 4t
groups per separate arm and 2t paired groups. The blocked component
uses the first t paired groups to form the blocks. Its cell component
uses all 2t paired groups, as do the baseline and paired-score
ablation. Evaluate both V17 costs and both looks.

The comparison is a replay of 20 previously evaluated held-out
videos, with a common alpha and the previously frozen decisions.
Report the relative width and any decisions as descriptive evidence.
The independent external result in the paper uses the original V17
evaluation and the V18 follow-up tables are labeled as reused data.
