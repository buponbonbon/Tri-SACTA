"""Exact finite-panel bounds for two binary optional acquisitions."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class Policy:
    first: int | None
    continue_on: tuple[int, ...] = ()


def schedule_catalog(shape):
    policies = [Policy(None)]
    fixed = [0]
    for first, count in enumerate(shape):
        for size in range(count + 1):
            for continuation in combinations(range(count), size):
                if size in (0, count):
                    fixed.append(len(policies))
                policies.append(Policy(first, continuation))
    return tuple(policies), tuple(fixed)


POLICIES, FIXED = schedule_catalog((2, 2))


def policy_payoffs(predictions, label_count, cost, policies=POLICIES):
    """Each frozen prediction uses its named inputs only."""
    label = np.arange(label_count)[:, None, None]
    signals = np.indices(predictions["av"].shape)
    costs = np.broadcast_to(cost, (2,))
    utilities = []
    for policy in policies:
        if policy.first is None:
            utilities.append((predictions["root"] == label).astype(float))
            continue
        follow = np.isin(signals[policy.first], policy.continue_on)
        first_key = ("a", "v")[policy.first]
        prediction = np.where(follow, predictions["av"], predictions[first_key])
        utilities.append((prediction == label) - costs[policy.first] - costs[1 - policy.first] * follow)
    return np.asarray(utilities)


def _solve(objective, constraints, rhs, limits):
    result = linprog(objective, A_ub=constraints, b_ub=rhs, bounds=limits, method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    return result


@dataclass(frozen=True)
class Margins:
    """Conditional on one context, with one mass per label and signal cell."""

    total: np.ndarray
    a_one: np.ndarray
    v_one: np.ndarray

    def parameter_limits(self, audited=None):
        low = np.maximum(0.0, self.a_one + self.v_one - self.total)
        high = np.minimum(self.a_one, self.v_one)
        if audited is not None:
            known = np.isfinite(audited)
            if np.any((audited[known] < low[known] - 1e-10) |
                      (audited[known] > high[known] + 1e-10)):
                raise ValueError("Audited masses must agree with both panels")
            low = np.where(known, audited, low)
            high = np.where(known, audited, high)
        return np.stack((low, high), axis=1)

    def law(self, overlap):
        """Reconstruct (label, A, V) mass from the within-label (1, 1) mass."""
        return np.stack(
            (self.total - self.a_one - self.v_one + overlap,
             self.v_one - overlap, self.a_one - overlap, overlap),
            axis=1,
        ).reshape(-1, 2, 2)

    def affine_payoffs(self, utilities):
        intercept = np.einsum("pyav,yav->p", utilities, self.law(np.zeros_like(self.total)))
        slopes = utilities[:, :, 0, 0] + utilities[:, :, 1, 1]
        slopes -= utilities[:, :, 0, 1] + utilities[:, :, 1, 0]
        return intercept, slopes


@dataclass(frozen=True)
class Certificate:
    lower: float
    upper: float
    lower_witness: np.ndarray
    upper_witness: np.ndarray
    deployable: float
    policy_mix: np.ndarray
    upper_profiles: tuple | None = None


def _robust_mixture(intercept, slopes, limits, reference):
    """Maximize guaranteed gain with auxiliary variables for each interval minimum."""
    policy_count, label_count = slopes.shape
    grid_size = len(reference) * label_count
    value_idx = policy_count + grid_size
    constraints = []
    rhs = []
    for i, baseline in enumerate(reference):
        row = np.zeros(value_idx + 1)
        row[:policy_count] = -intercept
        row[policy_count + i * label_count: policy_count + (i + 1) * label_count] = -1
        row[value_idx] = 1
        constraints.append(row)
        rhs.append(-intercept[baseline])
        for y, ends in enumerate(limits):
            for endpoint in ends:
                row = np.zeros(value_idx + 1)
                row[:policy_count] = -slopes[:, y] * endpoint
                row[policy_count + i * label_count + y] = 1
                constraints.append(row)
                rhs.append(-slopes[baseline, y] * endpoint)
    objective = np.zeros(value_idx + 1)
    objective[value_idx] = -1
    simplex = np.zeros(value_idx + 1)
    simplex[:policy_count] = 1
    result = linprog(
        objective, A_ub=constraints, b_ub=rhs, A_eq=[simplex], b_eq=[1],
        bounds=[(0, 1)] * policy_count + [(None, None)] * (grid_size + 1),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[value_idx], result.x[:policy_count]


def certify(margins, utilities, reference=FIXED, audited=None, *, overlap_limits=None):
    """Return sharp gain bounds and a law-independent randomized schedule."""
    intercept, slopes = margins.affine_payoffs(utilities)
    limits = margins.parameter_limits(audited) if overlap_limits is None else np.asarray(overlap_limits)
    n = len(limits)
    objective = np.r_[np.zeros(n), 1]
    lp_limits = [tuple(pair) for pair in limits] + [(None, None)]
    lower = min(
        (_solve(objective, np.c_[slopes - slopes[b], -np.ones(len(slopes))],
                intercept[b] - intercept, lp_limits) for b in reference),
        key=lambda res: res.fun,
    )
    fixed_slopes = slopes[list(reference)]
    fixed_intercept = intercept[list(reference)]
    maxima = [
        _solve(-objective, np.c_[fixed_slopes - m, np.ones(len(reference))],
               c - fixed_intercept, lp_limits)
        for c, m in zip(intercept, slopes)
    ]
    upper = min(maxima, key=lambda res: res.fun)
    deployable, mixture = _robust_mixture(intercept, slopes, limits, reference)
    profiles = (
        -np.asarray([res.fun for res in maxima]),
        np.asarray([res.lower.marginals[:n] for res in maxima]),
        np.asarray([res.upper.marginals[:n] for res in maxima]),
    )
    return Certificate(lower.fun, -upper.fun, lower.x[:-1], upper.x[:-1], deployable, mixture, profiles)


def gains_at(margins, utilities, overlap, reference=FIXED):
    scores = np.einsum("pyav,yav->p", utilities, margins.law(overlap))
    fixed = scores[list(reference)].max()
    return scores, scores.max() - fixed
