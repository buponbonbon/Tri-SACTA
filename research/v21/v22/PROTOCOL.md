Exploratory reanalysis of the 13 previously inspected tapes, no new holdout.
Use consecutive nonoverlapping blocks of 50 in stored order, omit final short blocks.
No ranks. Uniform sampling without replacement. One free disagreement, risk .05,
expected excess disagreements at most .05 for EVERY possible total, both arms.
Optimize expected skipped calls under Binomial(50,p) where p is pilot mismatch rate.
Compare sequential stopping with the optimal randomized single look (mixtures
of sample sizes, arbitrary hit-dependent release, otherwise leave one unpaid).
Evaluate exact block expectations, average blocks within tape then tapes within dataset.
Success requires >=1 percentage point macro gain and positive gains on >=5/8 datasets,
all risk bounds verified within 1e-8 and exhaustive small-case checks.
Also report dropping severity control as a diagnostic. No claim against ranked controls.
