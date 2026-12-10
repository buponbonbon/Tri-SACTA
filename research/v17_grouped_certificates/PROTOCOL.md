# V17 verification protocol

## Claim

Construct confidence regions for the joint categorical law from
separate streams of labeled group histograms and optionally paired
groups. Propagate the same feasible law into the frozen V16 exact
certificate. Directions are specified from frozen utilities and
can constrain both cell probabilities and paired utility contrasts.
Show uniform-in-prefix coverage under the stated sampling
assumptions. Compare decision interval widths and actions at equal
observations and common error budget.

## Controls and criteria

- Use group Hoeffding with alpha spending, stitched group Hoeffding,
  empirical Bernstein with alpha spending, and a cell-only betting
  mixture with the same fixed grid as the proposed method.
- Use the same separate-arm and paired observations, policy bank,
  costs, prefixes and alpha 0.05 in every valid comparison.
  Compare a row-IID Hoeffding negative control separately because the
  simulations have dependent rows within groups.
- Primary outcome is the mean width of the identified gain interval
  at the final synthetic checkpoint. A win over a valid comparator
  requires at least 10% smaller mean width and zero additional
  wrong actions across all simulated checkpoints. Report smaller
  differences, ties, losses, coverage and unresolved cases.
- Any definitive population decision requires an exact outer-law
  certificate. The held-out paired empirical joint table is a
  retrospective reference; its empirical policy gap is a separate
  quantity.

## Known-law group simulation

Use the V16 binary prediction tables and cost 0.12 for both optional
channels. Use the labeled marginal masses and the counterexample
joint laws with overlap masses (0.20, 0.00), (0.10, 0.10), and
(0.13, 0.04). Use 0.02 as the practical gain margin. Generate
groups by drawing a Dirichlet frequency vector on the positive joint
support with total concentrations 0.3, 3 and 30 and then 64
measurements from that vector. Simulate independent streams of groups
for the two panels and the paired arm, with seed 20261208 and 12
replicates per joint-law and concentration setting. Evaluate prefixes
32, 128, 512 and 2048 in each separate arm and one quarter as many
paired groups. Use fixed alpha splitting of 75% to cells and 25%
to paired directions for the proposed contrast method.

## Independent sentiment domain

Use the original CH-SIMS pretrained acoustic and visual feature
file linked by MMSA and check the published SHA-256 before loading it.
Link records to the accompanying metadata and assign entire
source videos by a deterministic hash of their identifiers.
The official row splits overlap by video, so use a new blocked split.
Use the first 40 of 60 hash-ordered videos for fitting and the
remaining 20 for a single held-out experiment. Apply the source
video identifier as the group proxy.

The task is sign-of-sentiment classification on non-neutral
segments with two optional channels. The free decision is the
training majority label. Mean-pool acoustic and visual embeddings
within the reported sequence lengths, fit separate standardized
logistic classifiers (C=0.3), and use the two modal predictions
as categorical signals. Fit the frozen two-signal terminal decision
table on training video groups only. Compare the stop, acoustic,
visual, and two-signal modes, the best fixed schedule and adaptive
oracle in the frozen representation, and an early-fusion logistic
classifier using the pooled vectors as an accuracy reference.
Report both utility costs 0.02 and 0.08 with practical margin 0.01.
The early-fusion accuracy reference is outside the binary-signal
policy class.

Use the held-out count tables normalized equally per video. For
the separate-stream check, assign hash-ordered held-out videos in
cycle (A, V, A, V, paired) before accessing held-out outcome values.
Report all methods at the same number of groups. The coverage
interpretation depends on the population sampling rule; source-video
disjointness is checked directly. Report interval widths and
unresolved decisions even when population utility superiority
cannot be established.
