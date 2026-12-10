# V16 decision challenge protocol

The first independent MHEALTH study remains the primary practical-margin
record. It reached a decision before any audit in 27 of 30 cases, and
the new ordering used more pairs than the strongest control in the
three informative cases. This follow-up tests sample efficiency under
an observable stress condition on a separate public sensor domain.

## Cases

Use the UCI Daily and Sports Activities archive, with the published
125-sample segments and location order. Use the torso accelerometer
for the cheap context, the left arm for A, and the left leg for V.
Summarize each accelerometer axis by the segment mean and standard
deviation. Form four folds in consecutive pairs of subject IDs.
Fit the existing frozen terminal and binning procedures on the other
six subjects only. Use per-signal costs 0.005, 0.02 and 0.05.

For each fold and cost, compute the initial sharp empirical upper
gain U and the initial robust gain R from the two marginal tables.
Set B = max(0.001, R), and include a design block if U minus B is
at least 0.001 utility. Use three margins at 25%, 50% and 75% of the
way from B to U. This selects unresolved deployment decisions from
the two unpaired panels. The paired outcomes never enter the choice
of cases or margins. Report excluded blocks and all resulting cases.

## Fair comparison and closure

Use the same certificates, rows, query cap and tie permutation for
all methods. Use the smaller of 60 rows and 10% of the cohort
rounded up, and row permutation seed 42. Compare the lookahead rule
to uniform, Fréchet, the extremal-witness rule, and the earlier
threshold-directed method. The case metric remains paired records
to decision, with cap plus one for unresolved states.

A challenge win requires at least 10% fewer total penalized records
than the strongest comparator, at least as many decisions, zero
contradicted certifications and at least five decisions after
pairing across at least three held-out folds. Report computation
time and preserve the MHEALTH result. A challenge win is scoped to
thresholds constructed from the unresolved region.

## Ordering rule locked before DSA

Shortlist the five highest earlier decision-directed strata and the
three highest witness strata. For each shortlisted stratum, imagine
pairing up to six records or all its remaining records if fewer.
The number of ones found in the other channel has a hypergeometric
ordering weight computed from the remaining label-specific marginal.
This is an ordering model. Recompute the exact upper and robust gains
for every feasible batch outcome. Rank by the weighted chance of
resolving the decision per record. Break ties by the expected decrease
in decision slack per record weighted by the earlier priority, then
by the earlier priority and the common row permutation. Purchase
only one pair and recalculate. Decisions use exact certificates
after the actual observations.

HAR and the three previously exposed noninitial MHEALTH cases served
as development. Three-row, six-row and twelve-row forecasts used
respectively 125, 121 and 123 records on HAR, and 19, 19 and 25
on those MHEALTH cases. Choose six rows based on these development
outcomes. The DSA outcomes remain unobserved at this lock.

## Optional-channel replay

The app tests a selected row using the frozen decision table.
The first optional channel is read only when called for by the
schedule. The second is read only when the first signal meets the
continuation rule. Report nominal acquisition cost, observe the
number of calls, and record HTTP round-trip timing. Timing of
file-backed replay and local HTTP measures the prototype path.
