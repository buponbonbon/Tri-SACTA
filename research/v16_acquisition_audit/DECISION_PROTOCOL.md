# V16 decision and app protocol

This experiment tests whether decision-directed pairing can certify a
deployment decision with fewer paired records than established
uncertainty-directed pairing. It uses the finite, same-cohort panel
setting from V16. Retrospective labels, the cheap context, each row's
first optional signal, and the two marginal tables are available before
pairing. An audit reveals the other optional signal for one chosen row.

## Decision and cost

- Certify retention of the fixed schedule class if the sharp upper gain
  over that class is below the positive practical margin.
- Certify an adaptive switch if a single randomized schedule guarantees
  more than the margin against every fixed schedule on every compatible
  law. The remaining states request another pair or report unresolved
  after consuming the audit budget.
- Accuracy less acquisition costs is the utility. Policy certificates
  concern the specified finite cohort and policy class. An ordinal
  scheduling cost represents paired records requested.

## Development and locked evaluation

1. Use the previously exposed UCI HAR split to develop ordering rules.
   Compare uniform, Fréchet, and extremal-witness orderings under the
   same decision thresholds and row budgets. All ordering rules receive
   the same panel information and update after each paired record.
2. Use the official public UCI MHEALTH archive as the independent
   evaluation data. Its three sensor locations define the free chest
   context, optional ankle signal, and optional arm signal. Use only
   labeled activity sequences. From each contiguous labeled run, take
   nonoverlapping blocks of 100 samples. Summarize the three axes from
   each sensor's accelerometer by mean and standard deviation. Use the
   existing standardization, PCA binning, and terminal-prediction scheme
   with four context bins and two bins per optional signal.
3. Hold out two consecutive subject IDs in each of five folds. Fit PCA,
   bin edges, and frozen terminal predictors on the eight other subjects.
   Evaluate all folds at per-signal utility costs 0.005, 0.02, and 0.05
   and practical utility margins 0.003 and 0.01, yielding 30 cases.
   Use audit random seed 42, and a cap of the smaller of 60 rows and
   10% of the cohort rounded up. Tie ordering uses the same random
   permutation of row IDs in each method.

## Closure criterion

The primary metric is total paired records to stop, using cap plus one
for unresolved cases. A win requires at least 10% fewer penalized
records than the strongest of uniform, Fréchet, and witness, at least
as many decisions as that comparator and zero decisions contradicted by
the complete paired cohort. Count all 30 cases, including initial
certificates and unresolved cases. Require at least five cases with a
noninitial decision in the winning method, spread across at least
three held-out folds. Report switches, retentions, undecided cases and
computation time for each method. Treat the fold summaries as
descriptive because the training folds overlap.

Print and save the complete algorithm and evaluation protocol before
reading results on held-out MHEALTH folds. Keep any later evaluation
separate if the algorithm changes after that read. A successful local
web-app check covers starting an audit, requesting pairs, budget
exhaustion, stopping with a valid decision, and observing the same
decision as the command-line procedure from the same case and seed.
The app uses retrospectively paired data to replay sensing on request.

## Locked ordering rule

Use a Fréchet width multiplied by `1 + N × expected slack reduction`,
where N is the cohort size. The decision slack is the smaller of
the two nonnegative distances from the practical margin to the
current upper and guaranteed gains. For each feasible paired outcome,
evaluate the upper bound from the current LP dual on the tightened
overlap box, and the guarantee of the current mixture on that box.
Average the predicted slack after the pair using the other panel's
remaining class proportions as the neutral query-ordering weights.
Break score ties using extremal witness disagreement, then the common
random row permutation. Obtain both stopping certificates from fresh
exact solves after the observed pair. The weighting model is used
only for ordering.

Development on HAR used six cases and two analytical demo cases.
Ranking by the dual change alone missed a certificate reached by
the witness comparator. Adding Fréchet width as the base improved
the HAR penalized record count to 129 versus 138 for witness and
176 for Fréchet. Those figures describe development, including
comparison of ordering variants. They were used to select this rule
before evaluating MHEALTH.
