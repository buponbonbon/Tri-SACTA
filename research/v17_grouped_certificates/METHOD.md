# V17 certificates over independently sampled groups

## Estimand and observation model

A group is the statistical unit. Normalize its count vector to a
histogram before averaging across groups. The estimand is the law
of drawing a group with equal weight and then drawing a record from
that group. The within-group records may be arbitrarily dependent.
Each declared stream must have a common conditional mean at every
prefix. I.i.d. draws of groups in each stream from the same target
population suffice. The A and V streams observe the respective
projections of one unknown joint law. A declared paired stream
observes complete group histograms. Cross-stream dependence is
allowed by the union bound. A sampling process that changes the
target mean requires another justification.

Fix the utility tensor, reference schedules, tested directions and
error allocation before looking at the inference groups. Freezing
these objects on disjoint training data is sufficient if the
inference assumptions hold conditionally on training. Paired groups
give confidence constraints on the target law; their histograms
are observations for estimation.

## Scalar confidence sequences

For a fixed bounded direction, let Xᵢ in [0,1] be its group value
and μ its conditional mean. For each fixed stake λ in the finite
grid in the implementation, both

```text
W⁺ₙ(μ;λ) = ∏ᵢ [1 + λ(Xᵢ − μ)]
W⁻ₙ(μ;λ) = ∏ᵢ [1 + λ(μ − Xᵢ)]
```

are nonnegative martingales at the true μ. Mix the grid within
each sign, then invert the two crossing tests at threshold 2/αⱼ.
The tests are monotone in μ and Ville's inequality bounds the
probability of either crossing by αⱼ over all prefixes. Allocate
the sum of αⱼ across all declared directions to at most α. Reserve
the paired-arm budget from the start even if its prefix is empty.
A common fixed linear payoff contrast on the paired alphabet is
rescaled to [0,1] before the same construction.

The two Hoeffding controls and the empirical-Bernstein control use
the same inference unit and total error allocation. The empirical
Bernstein control applies the fixed-sample bound for i.i.d. groups
with a summable prefix budget. Dyadic stitching applies a fixed exponential tilt
on each epoch with a summable epoch budget.
[Betting confidence sequences](https://arxiv.org/abs/2010.09686) ·
[Empirical Bernstein](https://arxiv.org/abs/0907.3740)

## Convex vector e-process and valid outer cuts

Let Xᵢ be the entire group histogram and p its conditional mean.
Let wᵢ be any predictable simplex forecast. For a constant
η in (0,1), form the product of factors

```text
fᵢ(p) = (1 − η) + η ∑ⱼ wᵢⱼ Xᵢⱼ / pⱼ.
```

At the true p, only indices with pⱼ > 0 matter, because Xᵢⱼ = 0
almost surely on zero-mean cells. Conditional expectation of fᵢ
is then at most 1 since the weights sum to one. The product is a
nonnegative supermartingale. Per-stream budget α/S and Ville's
inequality bound any crossing of S/α across all S streams by α.

On the positive orthant, log fᵢ is a log-sum-exp of constant terms
and terms of the form log(η wᵢⱼ Xᵢⱼ) − log pⱼ. It is convex.
Write ℓ(p) for the sum of these logs and z for the cutoff. At any
positive anchor p₀, every point with ℓ(p) ≤ z obeys

```text
∇ℓ(p₀)ᵀ p ≤ z − ℓ(p₀) + ∇ℓ(p₀)ᵀ p₀.
```

This supporting inequality extends to finite boundary values by
continuity from the positive side. Each true panel can satisfy
all generated cuts simultaneously on the no-crossing event. The
anchors may be selected using the observed data and LP witnesses
because each individual inequality is a deterministic implication
of the same e-process sublevel set. A finite set of cuts provides
a valid outer approximation. Its tightness depends on the anchors.

## Decision guarantee

Let Q be the region of nonnegative normalized joint tables that
pass every retained constraint. Let U be the upper bound on the
gain of the best adaptive schedule over the best fixed schedule
over Q. Let R be the robust gain of one deployable mixture
compared with every fixed schedule over Q. The frozen V16 LP
calculates U, the identified lower endpoint and R on this one
shared region. The inequality tests using the scalar construction
and using the vector construction each imply that Q contains the
true joint table at every prefix with probability at least 1−α.

On that event, retaining when U < δ and switching to the returned
mixture when R > δ cannot contradict the true utility criterion.
These statements concern values in the frozen policy class. They
allow abstention when the observed groups are insufficient. An
empty region is reported without issuing a decision. The guarantees
do not assume an estimated coupling as if it were the known truth.
[V16 exact LP proof](../v16_acquisition_audit/METHOD.md)
