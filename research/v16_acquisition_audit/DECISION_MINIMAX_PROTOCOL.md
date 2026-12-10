# Exact worst-case pairing experiment

This controlled experiment measures the maximum number of queries needed
to settle a decision over **every** eligible sequence of paired outcomes.
The two real-data results in the preceding protocols stay in the final
record. The maximum count complements the actual number of queries on
particular observed couplings.

## Problem and evaluation

Use 24 small finite-panel instances from NumPy seed 826171. Draw a
2 × 2 × 2 table of integer counts uniformly from 0, 1, 2 and 3 per
cell. Keep totals between 8 and 20 and both labels represented.
Draw the frozen binary predictors independently and use nominal
per-channel costs from 0.035, 0.075 and 0.12. From the two marginal
tables compute the starting exact upper gain U and robust gain R.
The cohort is eligible if U exceeds max(0.001, R) by at least
0.003. Take the first 24 eligible instances and set their thresholds
at fraction √2 − 1 of that initial interval. The eligibility rule
uses only the information available to all methods before pairing.

For each instance, compute the exact adversarial stopping count for
the minimax planner, uniform, Fréchet, witness, directed, and batch
lookahead. All methods use the same continuous-law certificate.
Evaluate the comparators with favorable tie-breaking for their ranks:
among tied strata they may choose the one whose worst case stops
soonest. The uniform comparator retains a worst case over all of
its equally probable actions. A full cohort with no decision counts
as total rows plus one. Record all counts and the number of cached
states explored.

The controlled win criterion is at least 10% fewer total worst-case
queries than the strongest comparator, at least three strict
per-instance improvements against it, and zero instances where the
planner exceeds a comparator. Verify the planner's result through
direct expansion of every feasible outcome branch on representative
small cases. Keep app and benchmark execution on the same planner.
