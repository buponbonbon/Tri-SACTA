# Certified decisions with a pairing budget

The running input is a same-cohort pair of marginal tables with
retrospective labels. For each context, one row's label and first
optional channel identify its stratum. A paid query reveals its
second optional channel. Utility is classification correctness
less the nominal costs of the channels read by a schedule.

## Residual overlap box

For a binary channel pair and label y, let a and v be the residual
counts of ones in the two panels, m the common residual label count,
and z the number of already paired records with both signals one.
The feasible total (1,1) count ranges from z + max(0,a + v − m)
to z + min(a,v). This follows by subtracting paired rows, applying
the Fréchet bounds to the residual table and adding the known count.
The remaining cells are affine functions of this count. The same
two-panel LP therefore applies throughout the audit.

## Stopping rules

Let U be the exact upper endpoint of the possible adaptive gain
over the best fixed schedule. Let R be the best guarantee of
a single randomized schedule over all compatible laws, comparing
it with every fixed schedule. For a practical margin δ:

- U below δ certifies retaining the fixed class. A fixed schedule
  chosen on training data can be replayed by the app.
- R above δ certifies switching to the returned mixture. Its
  guarantee applies to each compatible law, including the actual
  finite cohort. The policy receives the context and acquired signals
  during execution.
- Other states request further pairs until the budget ends. An
  exhausted budget without either certificate is unresolved.

At every update the compatible set shrinks. Thus U is nonincreasing,
and R is nondecreasing. The bounds on future decisions hold for
adaptively chosen rows because each query adds a true constraint
to the same finite-cohort set. The rule includes a strict numerical
tolerance around the threshold. The ex-post best gain's lower
endpoint cannot replace R in the switch rule, because its maximizing
policy can change with the joint law.

## Ordering queries

The first directed ordering starts from conditional Fréchet width.
Current LP dual variables majorize each adaptive schedule's
optimistic gain under a tightened box. For the candidate mixture
already chosen, the worst margin under the new box can be computed
directly from the signs of its affine payoff coefficients. The
model ranks bids by Fréchet width weighted by the expected improvement
of the smaller distance to either certificate.

The batch lookahead takes a short list from that ordering and the
extreme-witness ordering. For a tentative batch of k rows in one
stratum, each feasible number of revealed ones defines an exact
updated box. Give these outcomes hypergeometric ordering weights
under random matching of that label's marginal counts. The rank uses
predicted probability of reaching a certificate per planned pair,
then expected progress in decision slack. Recompute exact certificates
from observed data after each actual pair. The ordering model affects
which evidence is bought, while validity of the returned decision
depends on the exact panel constraints and observed pairs.

When a session switches, the app draws a policy independently of the
replay row's hidden signals. It reads the first requested signal and
executes the second read only if the frozen continuation rule calls
for it. It then uses the corresponding frozen terminal lookup table.
The per-request trace reports local file-backed replay and HTTP
timing. It also reports nominal utility costs for the optional reads.
