"""Sequential decision certificates for a finite, separately logged cohort."""

from dataclasses import dataclass
from math import comb
from time import perf_counter

import numpy as np

from bounds import FIXED, POLICIES, Margins, certify


STRATEGIES = ("lookahead", "directed", "frechet", "witness", "uniform")
EPS = 1e-9


def counts(y, a, v, labels):
    table = np.zeros((labels, 2, 2), dtype=int)
    np.add.at(table, (y, a, v), 1)
    return table


def residual_limits(a, v, paired):
    """Integer overlap range after removing all observed paired records."""
    low = np.maximum(0, a[:, 1] + v[:, 1] - a.sum(axis=1))
    high = np.minimum(a[:, 1], v[:, 1])
    return np.column_stack((low, high)) + paired[:, 1, 1, None]


@dataclass(frozen=True)
class Case:
    name: str
    title: str
    utilities: dict
    t: np.ndarray
    y: np.ndarray
    a: np.ndarray
    v: np.ndarray
    margin: float
    budget: int
    source: str
    models: dict
    incumbents: dict
    cost: float


class Context:
    def __init__(self, joint, utilities, size, solver="legacy"):
        self.utilities = utilities
        self.size = size
        self.a = joint.sum(axis=2)
        self.v = joint.sum(axis=1)
        self.paired = np.zeros_like(joint)
        self.margins = Margins(self.a.sum(axis=1) / size, self.a[:, 1] / size, self.v[:, 1] / size)
        self.intercept, self.slopes = self.margins.affine_payoffs(utilities)
        self.memo = {}
        self.solver = solver

    @property
    def limits(self):
        return residual_limits(self.a, self.v, self.paired)

    def certificate(self, limits=None):
        if limits is None:
            limits = self.limits
        key = tuple(limits.ravel())
        if key not in self.memo:
            normalized = limits / self.size
            if self.solver == "fast":
                from decision_speed import certify_fast

                self.memo[key] = certify_fast(self.margins, self.utilities, normalized)[0]
            else:
                self.memo[key] = certify(self.margins, self.utilities, overlap_limits=normalized)
        return self.memo[key]

    def reveal(self, y, a, v):
        if self.a[y, a] <= 0 or self.v[y, v] <= 0:
            raise ValueError("The revealed pair contradicts a remaining panel count")
        self.a[y, a] -= 1
        self.v[y, v] -= 1
        self.paired[y, a, v] += 1

    def possible_updates(self, y, a):
        """Endpoint updates and neutral ordering probabilities for a candidate pairing."""
        row = self.a[y].copy()
        col = self.v[y].copy()
        total = row.sum()
        row[a] -= 1
        for v in np.flatnonzero(col):
            remaining = col.copy()
            remaining[v] -= 1
            known = self.paired[y, 1, 1] + (a == 1 and v == 1)
            lo = known + max(0, row[1] + remaining[1] - (total - 1))
            hi = known + min(row[1], remaining[1])
            yield lo, hi, col[v] / total

    def batch_updates(self, y, a, size):
        """Exact feasible boxes and neutral probabilities for a virtual batch."""
        row = self.a[y].copy()
        col = self.v[y]
        total = int(row.sum())
        row[a] -= size
        zero, one = map(int, col)
        normalizer = comb(total, size)
        for ones in range(max(0, size - zero), min(size, one) + 1):
            remaining_ones = one - ones
            known = self.paired[y, 1, 1] + (ones if a == 1 else 0)
            low = known + max(0, row[1] + remaining_ones - (total - size))
            high = known + min(row[1], remaining_ones)
            probability = comb(one, ones) * comb(zero, size - ones) / normalizer
            yield low, high, probability

    def attainable_gain(self, overlap):
        means = self.intercept + self.slopes @ overlap
        return means.max() - means[list(FIXED)].max()


def decision(upper, robust, margin, used, budget):
    if upper < margin - EPS:
        return "retain"
    if robust > margin + EPS:
        return "switch"
    return "budget_exhausted" if used == budget else "pair"


def frechet_width(context, y, a):
    n = context.a[y, a]
    col = context.v[y]
    lower = np.maximum(0, n + col - context.a[y].sum())
    return (np.minimum(n, col) - lower).sum() / (2 * n)


def execute_policy(policy, prediction, read_signal):
    """Run the fixed decision table while observing only acquired inputs."""
    signals = [0, 0]
    if policy.first is None:
        return int(prediction["root"][0, 0])
    first = policy.first
    signals[first] = read_signal(first)
    if signals[first] in policy.continue_on:
        signals[1 - first] = read_signal(1 - first)
        return int(prediction["av"][tuple(signals)])
    return int(prediction[("a", "v")[first]][tuple(signals)])


def directed_priorities(contexts, certificates, margin):
    """One-pair lookahead of utility ambiguity among live decisions."""
    prior_upper = sum(cert.upper for cert in certificates.values())
    prior_robust = sum(cert.deployable for cert in certificates.values())
    baseline = min(max(0., prior_upper - margin), max(0., margin - prior_robust))
    priorities = {}
    for c, ctx in contexts.items():
        cert, limits = certificates[c], ctx.limits
        gains, low_price, high_price = cert.upper_profiles
        other_upper = prior_upper - cert.upper
        mixture_slopes = cert.policy_mix @ ctx.slopes - ctx.slopes[list(FIXED)]
        mix_base = cert.policy_mix @ ctx.intercept - ctx.intercept[list(FIXED)]
        ambiguous = np.abs(ctx.margins.law(cert.upper_witness) - ctx.margins.law(cert.lower_witness))
        for y, a in zip(*np.nonzero(ctx.a)):
            expected_slack = 0.
            for lo, hi, probability in ctx.possible_updates(y, a):
                hypothetical = limits.copy()
                hypothetical[y] = lo, hi
                gain_bound = gains - (
                    low_price[:, y] * (lo - limits[y, 0]) + high_price[:, y] * (hi - limits[y, 1])
                ) / ctx.size
                future_upper = other_upper + gain_bound.max()
                worst = np.minimum(
                    mixture_slopes * hypothetical[:, 0] / ctx.size,
                    mixture_slopes * hypothetical[:, 1] / ctx.size,
                ).sum(axis=1)
                future_robust = prior_robust - cert.deployable + (mix_base + worst).min()
                expected_slack += probability * min(max(0., future_upper - margin), max(0., margin - future_robust))
            shrinkage = max(0., baseline - expected_slack)
            score = frechet_width(ctx, y, a) * (1 + ctx.size * shrinkage)
            priorities[c, y, a] = (
                round(float(score), 12),
                round(float(ambiguous[y, a].sum() * ctx.size / (2 * ctx.a[y, a])), 12),
            )
    return priorities


def pairing_priority(strategy, contexts, certificates, margin):
    if strategy == "directed":
        return directed_priorities(contexts, certificates, margin)
    if strategy == "lookahead":
        return lookahead_priorities(contexts, certificates, margin)
    result = {}
    for c, ctx in contexts.items():
        cert = certificates[c]
        for y, a in zip(*np.nonzero(ctx.a)):
            if strategy == "uniform":
                score = 0.
            elif strategy == "witness":
                low = ctx.margins.law(cert.lower_witness)
                high = ctx.margins.law(cert.upper_witness)
                score = np.abs(high[y, a] - low[y, a]).sum() * ctx.size / (2 * ctx.a[y, a])
            else:
                score = frechet_width(ctx, y, a)
            result[c, y, a] = (round(float(score), 12), 0.)
    return result


def lookahead_priorities(contexts, certificates, margin):
    """Rank possible queries on exact thresholds after a virtual six-row batch."""
    directed = directed_priorities(contexts, certificates, margin)
    witness = pairing_priority("witness", contexts, certificates, margin)
    leading = sorted(directed, key=directed.get, reverse=True)[:5]
    contrasting = sorted(witness, key=witness.get, reverse=True)[:3]
    candidates = dict.fromkeys(leading + contrasting)
    upper = sum(cert.upper for cert in certificates.values())
    robust = sum(cert.deployable for cert in certificates.values())
    current_slack = min(max(0., upper - margin), max(0., margin - robust))
    result = {key: (-1., *rank) for key, rank in directed.items()}
    for c, y, a in candidates:
        ctx, current = contexts[c], certificates[c]
        cases = ctx.limits
        size = min(6, int(ctx.a[y, a]))
        stop_probability = expected_slack = 0.
        for lo, hi, probability in ctx.batch_updates(y, a, size):
            after = cases.copy()
            after[y] = lo, hi
            updated = ctx.certificate(after)
            possible_upper = upper - current.upper + updated.upper
            possible_robust = robust - current.deployable + updated.deployable
            slack = min(max(0., possible_upper - margin), max(0., margin - possible_robust))
            expected_slack += probability * slack
            if slack < 1e-10:
                stop_probability += probability
        rank = directed[c, y, a]
        progress = max(0., current_slack - expected_slack) / size
        result[c, y, a] = (round(stop_probability / size, 10),
                           round(rank[0] * (1 + ctx.size * progress), 10), *rank)
    return result


class Replay:
    def __init__(self, case, strategy, seed=42, budget=None, solver="legacy"):
        if strategy not in (*STRATEGIES, "minimax"):
            raise ValueError("Unsupported audit strategy")
        if solver not in ("fast", "legacy"):
            raise ValueError("Unsupported certificate solver")
        self.case = case
        self.strategy = strategy
        self.solver = solver
        self.planner = None
        if strategy == "minimax":
            from decision_minimax import MinimaxPlanner

            self.planner = MinimaxPlanner(case)
        self.budget = case.budget if budget is None else budget
        if not 0 <= self.budget <= len(case.y):
            raise ValueError("The row budget must fit the cohort")
        self.rows = {}
        self.rank = {}
        self.contexts = {}
        for rank, row in enumerate(np.random.default_rng(seed).permutation(len(case.y))):
            key = tuple(map(int, (case.t[row], case.y[row], case.a[row])))
            self.rows.setdefault(key, []).append(row)
            self.rank[row] = rank
        for c, utility in case.utilities.items():
            mask = case.t == c
            joint = counts(case.y[mask], case.a[mask], case.v[mask], utility.shape[1])
            self.contexts[c] = Context(joint, utility, len(case.y), solver)
        self.history = []
        self.last_pair = None
        self.request_rng = np.random.default_rng()
        self._record()

    def _record(self):
        self.certificates = {c: ctx.certificate() for c, ctx in self.contexts.items()}
        upper = sum(s.upper for s in self.certificates.values())
        robust = sum(s.deployable for s in self.certificates.values())
        lower = sum(s.lower for s in self.certificates.values())
        used = len(self.history)
        state = decision(upper, robust, self.case.margin, used, self.budget)
        self.history.append({
            "used": used, "upper": upper, "lower": lower, "robust": robust,
            "state": state, "pair": self.last_pair,
        })

    def advance(self):
        if self.history[-1]["state"] != "pair":
            return False
        started = perf_counter()
        if self.planner:
            _, key = self.planner.solve(self.contexts[self.planner.c].paired)
        else:
            priority = pairing_priority(self.strategy, self.contexts, self.certificates, self.case.margin)
            key = max(self.rows, key=lambda k: (*priority[k], -self.rank[self.rows[k][0]]))
        context, label, first = key
        row = self.rows[key][0]
        second = int(self.case.v[row])
        self.contexts[context].reveal(label, first, second)
        self.rows[key].pop(0)
        if not self.rows[key]:
            del self.rows[key]
        self.last_pair = {"context": context, "label": label, "first": first, "second": second}
        self._record()
        self.history[-1]["compute_ms"] = (perf_counter() - started) * 1_000
        return True

    def validate(self):
        """Verify decisions against the complete paired cohort after the run."""
        potential, mixture_gain = 0., 0.
        for c, context in self.contexts.items():
            mask = self.case.t == c
            full = counts(self.case.y[mask], self.case.a[mask], self.case.v[mask], context.utilities.shape[1])
            overlap = full[:, 1, 1] / len(self.case.y)
            value = context.intercept + context.slopes @ overlap
            best_fixed = value[list(FIXED)].max()
            potential += value.max() - best_fixed
            mixture_gain += self.certificates[c].policy_mix @ value - best_fixed
        last = self.history[-1]
        valid = (last["lower"] <= potential + EPS <= last["upper"] + 2 * EPS and
                 mixture_gain >= last["robust"] - EPS)
        if last["state"] == "retain":
            valid = valid and potential < self.case.margin
        if last["state"] == "switch":
            valid = valid and mixture_gain > self.case.margin
        return {"paired_optimal_gain": potential, "paired_mixture_gain": mixture_gain, "verified": bool(valid)}

    def snapshot(self):
        return {
            "scenario": self.case.name, "title": self.case.title, "source": self.case.source,
            "strategy": self.strategy, "solver": self.solver, "margin": self.case.margin, "budget": self.budget,
            "cohort_rows": len(self.case.y), **self.history[-1], "history": self.history,
        }

    def recommended_schedules(self):
        if self.history[-1]["state"] != "switch":
            return []
        return [
            {"context": c, "first": POLICIES[i].first,
             "continue_on": POLICIES[i].continue_on, "weight": float(weight)}
            for c, cert in self.certificates.items()
            for i, weight in enumerate(cert.policy_mix)
            if weight > EPS
        ]

    def predict(self, row):
        state = self.history[-1]["state"]
        if state not in ("retain", "switch") or not 0 <= row < len(self.case.y):
            raise ValueError("The request needs a certified schedule and a valid replay row")
        c = int(self.case.t[row])
        if state == "switch":
            weights = np.maximum(0., self.certificates[c].policy_mix)
            index = int(self.request_rng.choice(len(weights), p=weights / weights.sum()))
        else:
            index = self.case.incumbents[c]
        trace = []

        def read_signal(field):
            start = perf_counter()
            value = int((self.case.a, self.case.v)[field][row])
            trace.append({"signal": ("A", "V")[field], "value": value,
                          "read_ms": (perf_counter() - start) * 1_000})
            return value

        start = perf_counter()
        prediction = execute_policy(POLICIES[index], self.case.models[c], read_signal)
        return {
            "context": c, "row": row, "prediction": prediction,
            "trace": trace, "correct": prediction == int(self.case.y[row]),
            "cost": self.case.cost * len(trace), "processing_ms": (perf_counter() - start) * 1_000,
        }
