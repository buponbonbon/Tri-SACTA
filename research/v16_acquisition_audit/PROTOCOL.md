# Read-only acquisition audit prototype

## Question and estimand

Can separate logs of two optional signals establish a utility gain from
waiting for the first signal before deciding whether to buy the second?
The estimand is the difference between the best two-stage policy and the
best fixed schedule conditional on the free context. Both use the same
frozen terminal predictors, costs, and feasible actions. A second
estimand measures what a single policy can guarantee across all joint
laws consistent with the logs.

The initial study uses finite empirical histograms. It assumes exact
compatible marginal masses, complete retrospective labels, a fixed
population, and no feature interference from acquisition. Its bounds
are statements about joint distributions that fit those inputs.

## Predeclared checks

1. Exhibit compatible laws with different optimal adaptivity gains.
2. Compare sharp endpoints against dense enumeration for small cases and
   validate endpoint witnesses and an optimal robust policy independently.
3. Confirm the identified interval collapses to the observed gain when all
   joint cells are revealed. Confirm that selectively revealing compatible
   cells can only narrow the interval.
4. Use the public UCI Human Activity Recognition Using Smartphones data as
   a separate sensor-domain demonstration. The dataset's original
   subject-disjoint train/test split is fixed. Fit encoders and terminal
   predictors on train only, then freeze them before analyzing test.
   The paired test table acts as a retrospective reference for checking
   bounds produced from its separate label-conditioned marginals.

## Sensor-domain configuration

- Use the six activity classes. Use the three mean body-acceleration axes
  as free features, the remaining acceleration features as the first
  optional group, and gyroscope features as the second optional group.
- Standardize features using the training observations. Map each feature
  group to the first training principal component, using four quantile
  bins for the free context and two bins per optional group. Resolve
  classifier ties in increasing label order. Fit the same empirical
  conditional mode rule for every terminal feature subset, backing off
  to its lower-information rule for unseen training cells.
- Score correctness minus the number of optional groups measured times
  a common cost. Evaluate costs 0, 0.01, 0.03, and 0.05. Compare the exact
  adaptive and best fixed schedule classes, their distribution-free
  worst-case gap within the logs, and a conditional independence baseline
  that uses the same marginal logs to impute the coupling.
- Report all four costs and both the aggregate and per-context identified
  intervals. Report test subjects and rows. A threshold of 0.01 utility
  is used only as an illustrative practical margin.
- Separately fit schedules on the training histograms and score them on the
  held-out subjects. Compare the panel-robust schedule, conditional
  independence plug-in, full-pair lookahead, best fixed schedule, and
  one-step greedy with the same frozen terminal predictions. Show the
  per-subject paired utility differences from greedy for the two
  lookahead approaches. These evaluation schedules are frozen using
  training rows only.

This separate sensor experiment checks identification and measurement
behavior. It provides neither a population confidence interval nor
new evidence about the original V15 predictor or policy effectiveness
on sentiment data. The historical sentiment evaluation splits remain
outside this experiment.

As a follow-up sensitivity summary, resample the nine held-out subjects
together with their paired utility differences, using 20,000 draws and
seed 20261208. Report the subject-weighted mean and percentile interval
for both lookahead comparisons over all costs. This analysis was added
after the empirical identification experiment and is exploratory.

## V15 development transfer

Use the pinned R4.2 commit, its canonical data manifest, and only the
reused `val` and `cal` probability artifacts in its inventory. Check
the probability-file hashes, the manifest's row identifiers, the three
feature hashes for every retained row, and the recovered three-seed
rescue/harm summaries before analyzing the results. Exposed development
cal is the evaluation split for this transfer exercise.

Use E0, E4, and E9, each with seeds 42, 100, and 2026, on CLEAN.
The free context is the T predicted class; the two optional
signals are the exact TA and TV predicted classes. The T, TA, and TV
decisions retain their original predictions. The joint decision
table uses the original TAV probabilities averaged within each
(T, TA, TV) cell on val. For empty cells, back off to the
within-T mean TAV probabilities or the T class if the context is empty.
Measure how often this distilled TAV decision agrees with the original
TAV decision on cal.

Use optional acquisition costs 1.2 and 1.3 and cost multipliers 0,
0.02, 0.08. Evaluate every listed bank/seed/cost, use the same
policy families in both domains, and report the empirical sharp bounds,
paired gain, independence plug-in gain, and held-out-within-development
utility of the train-fitted robust, independence, lookahead, and fixed
schedules. All optional sequences in this study are feasible and use
nominal acquisition costs. The design measures a categorical policy
class with a distilled terminal predictor; it does not retest V15's
learned JOV estimator or measured transport.

As a separate follow-up diagnostic on the original frozen routers,
reconstruct P7 minus P6 utility from the hash-verified R4.2 shards.
Use the same 27 CLEAN contexts covered by the resource-matching
analysis, retaining the factorial policies at their original
multiplier 0.02. Check the exact nominal costs inferred from terminal
subsets against their stored float16 values. Average the paired
request-level differences over contexts, then bootstrap the 46 video
groups together 20,000 times using seed 20261208. This retrospective
interval is exploratory and describes the original factorial policies
on development cal.

## Partial pairing experiment

At cost 0.03 on the public sensor data, measure the width of the empirical
gain interval when 0%, 5%, 10%, 25%, 50%, and 100% of the evaluation
rows have been jointly audited. Treat an audited row as a known count
in the joint table of the same finite cohort and use the two complete
marginal histograms. Compare uniform row pairing to a rule that samples
within strata where the lower and upper witnesses disagree most about
the missing signal. Also compare a rule that prioritizes maximal
Fréchet cell width without using policy utilities. All rules access only the optional signal A,
label, free context, and previously audited V when choosing a new row.
Update the targeted rule every approximately 5% of total cohort size.
Repeat the randomized selection with seeds 7, 42, 100, 2026, and 2048.
Report every checkpoint. The audit strategy is exploratory and is
separate from the held-out policy comparison.

Repeat this pairing comparison on the nine V15 development cases at
cost multiplier 0.02. Use pairing seeds 7, 42, and 100. Report
checkpoints at 0%, 5%, 10%, 25%, and 100%. Use the same fixed
computational protocol and count every case, including ties.

For both datasets, compute the whole-stratum pairing design that
identifies every schedule margin relative to the stop action for
all compatible pair outcomes. Verify the design on the observed
paired table. Compare its cost with the minimum whole-stratum cost
of reconstructing the entire joint law under the same fractional
coupling assumption.

## Separately estimated panel marginals

Simulate the two panels independently from the marginal probabilities
of the analytical counterexample. Use 200, 1,000 and 5,000 i.i.d.
rows per panel, 100 repetitions each, seed 1208, and simultaneous
error level 0.05. Report coherence of the exact plug-in marginals,
coverage of the true marginal cells, coverage of the entire exact
identified interval, and width. This uses synthetic categorical rows,
so the i.i.d. binomial intervals apply. Production sensor windows
grouped by participant would require a cluster-aware method.
