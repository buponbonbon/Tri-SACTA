# Bounding the value of adaptive acquisition from separate logs

## Observable information

In each observed context \(t\), a policy can stop, acquire \(A\) or \(V\),
and after seeing the first acquisition decide whether to acquire the
other. Terminal predictors and all path utilities are fixed before the
audit. The label \(Y\) is available for retrospective logging. The
policy's decision uses \(t\) and any acquired signal only.

The panel data give \(p(y,a\mid t)\) and \(p(y,v\mid t)\). The feasible
joint laws \(P\) are the nonnegative tables \(q(y,a,v\mid t)\) with those
marginals. When some rows from the same cohort have been paired, their
mass table \(q_0\) provides the constraint \(q\ge q_0\). This constraint
imposes exactly the additional information from those rows when the
available logs contain only the stated histograms and audited counts.
Equivalently, solve the transportation problem on \(q-q_0\) with both
panel masses reduced by the corresponding projections of \(q_0\).

For binary \(A,V\), each label has one free overlap mass
\(\theta_y=q(y,1,1\mid t)\). With label mass \(m_y\) and one-signal masses
\(a_y,v_y\), its exact range is
\([\max(0,a_y+v_y-m_y),\min(a_y,v_y)]\).

## The identified interval and a uniform policy

Let \(D\) be the finite class of adaptive schedules and \(F\subset D\)
be the schedules fixed after observing the context. The utility vector
\(u_d\) lists each schedule's net utility for every \((y,a,v)\) cell.
Both classes use the same terminal predictors, costs, and resources.
A fixed schedule completes or stops at the same point regardless of
the first signal. Define

\[
G(q)=\max_{d\in D}u_d^\top q-\max_{f\in F}u_f^\top q.
\]

**Proposition.** The identified set for \(G\) is the closed interval
\([L,U]\), with

\[
L=\min_{f\in F}\min_{q\in P}\max_{d\in D}(u_d-u_f)^\top q,
\qquad
U=\max_{d\in D}\max_{q\in P}\min_{f\in F}(u_d-u_f)^\top q.
\]

The lower formula expands the subtraction of the fixed optimum as a
minimum over fixed schedules. Two minima commute. The upper formula
commutes two maxima. For a fixed outer schedule, an epigraph or
hypograph variable makes the remaining problem a linear program. The
optimizing laws are feasible and attain the two endpoints. The gain is
continuous and the feasible polytope is compact and connected, so every
intermediate gain is attainable. Solving both endpoints requires
\(|D|+|F|\) programs per context. The policy catalogue contains
\(1+2^{|A|}+2^{|V|}\) schedules. The method targets small discrete
observation alphabets.

A deployable policy uses one mixture \(w\) across all compatible laws.
Its best uniform margin against a fixed schedule optimized separately
in each law is

\[
R=\max_{w\in\Delta(D)}\min_{q\in P,\,f\in F}
\left(\sum_d w_d u_d-u_f\right)^\top q.
\]

For residual law \(x=q-q_0\), write the equality constraints as
\(Mx=b\). For each comparator \(f\), set
\(d_f=\sum_d w_du_d-u_f\). The minimum over residual laws is
\(d_f^\top q_0+\max_{z_f:M^\top z_f\le d_f} b^\top z_f\) by linear
programming duality. Requiring a common margin to be below each of
these dual objectives gives one linear program in \(w,z_f\) and the
margin. By the minimax inequality \(R\le L\le U\).

A negative \(R\) expresses possible regret relative to the best fixed
schedule in the unknown law. Against a single incumbent that is fixed
in advance and included in \(D\), the achievable uniform margin is at
least zero. Contextwise results can be combined with the observed
context weights because both the compatible-law sets and the policies
factor by context.

## A separation with legal schedules

Take two equiprobable labels, binary signals, and a per-acquisition
cost of 0.12. The masses of \(A=1\) within the two labels are 0.2 and
0.2, and those of \(V=1\) are 0.4 and 0.1. The root predicts 0.
The A-only terminal predicts 1. The V-only terminal predicts V. The
joint terminal predicts 1 exactly when both signals are 0.

Write \(d=\theta_1-\theta_0\), which ranges over \([-0.2,0]\).
The best fixed schedule scores \(\max(0.50,0.56+d)\).
The best adaptive schedule scores \(\max(0.50,0.608+d)\).
The adaptive contender in the second term acquires A and acquires V
only when A is 0. All other schedules are dominated. The endpoints
are \(L=0\) and \(U=0.048\), at identical logged marginals.

A single law-independent policy need only mix stopping and the
adaptive contender. If the latter has mixture weight \(w\), the
worst margin is \(\min(-0.092w,-0.06+0.108w)\), attained at an
endpoint of the allowed values of \(d\). Equalizing these terms proves
\(w=0.3\) and \(R=-0.0276\). The best deterministic policy's worst
margin is \(-0.06\). This example separates the gain under
the least helpful coupling, the gain under the most helpful coupling,
and the uniform margin a single policy can guarantee.

## Choosing what to pair

Adding correctly paired rows shrinks \(P\), raises \(L\) and \(R\),
and lowers \(U\). Full pairing collapses all three values to the paired
gain. The upper endpoint can fall below a practical threshold before
full pairing.

The experimental selection rule takes a lower-endpoint witness and an
upper-endpoint witness. For each remaining \((t,y,a)\) stratum it ranks
candidate rows by the total variation distance between the residual
conditional laws for V under those two witnesses. The algorithm uses
previously observed pairings and imputes neither individual labels nor
unqueried channel values. This ranking is a heuristic. Tied or
nonunique witnesses can change the ranking, and no optimal sample
efficiency claim is made.

## A minimum budget guarantee for whole-stratum pairing

For each label inside a context, consider pairing all remaining rows
in selected A categories. Fix an incumbent \(f_0\in F\). For a positive
mass A category \(a\), form a vector from the contrasts
\(g_d=u_d-u_{f_0}\) across all schedules \(d\) and positive mass V
categories \(v\):

\[
S(a)_{d,v}=g_d(y,a,v)-g_d(y,a,v_0).
\]

Here \(v_0\) is any positive mass V category. **Proposition.** With
exact marginal masses and no support restrictions beyond those
marginals, all schedule margins are identified for every possible
outcome of the selected audits exactly when the retained positive
mass A categories have identical signatures in each label stratum.
Thus the minimum-cost whole-stratum guarantee keeps a most expensive
signature class unpaired, independently for each label and context.

For sufficiency, equal signatures make each retained contrast
additively separable into row and column terms. Its conditional mean
on the residual table can be calculated from just the residual
marginals. All terms in the gain and the uniform margin can
therefore be compared on the same identified scale. For necessity,
choose the strictly positive conditional-independence table on the
positive marginal support. If two retained rows differ on a
signature coordinate, perturb their two-by-two subtable in opposite
directions around the corresponding cycle. Both feasible laws
retain the same marginals and all audited rows. The affected policy
contrast changes by a nonzero amount.

This is a guarantee for identifying the vector of margins under
fractional joint laws and whole-stratum audits. The optimum gain
alone may be identified with fewer pairings because ambiguous margins
can belong to schedules that are never optimal. Nonuniform audit costs
are handled by weighting each retained signature class by total
audit cost rather than by row mass.

The interval is about a finite cohort and specified utilities.
Curves on retrospectively masked rows use exact same-cohort panel
marginals.

## Separate sampling of the two panels

If each panel consists of i.i.d. rows from the same target population,
each cell count within a panel is binomial. Give every cell a
Clopper–Pearson interval at error probability \(\alpha/K\), where
\(K\) is the total number of reported cells. A union bound gives
simultaneous coverage of at least \(1-\alpha\). Replace the panel
equalities by their interval inequalities while keeping a common
normalized joint law. On the simultaneous coverage event this
enlarged feasible set contains every coupling of the true panel
marginals. The resulting interval therefore contains the exact-panel
identified interval. Its lower uniform margin also remains a valid
guarantee on that event.

The optimization adds nonpositive dual variables for the upper
inequalities in the residual-law minimization. The optimizer stays
sharp over the specified enlarged polytope. The statistical regions
can be conservative, particularly for many cells. Clustered sampling
requires a simultaneous panel region built for its sampling unit.
