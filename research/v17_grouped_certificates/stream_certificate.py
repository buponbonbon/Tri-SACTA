"""Simultaneous group-stream regions and decision certificates."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, linprog
from scipy.special import logsumexp

from transport import _certify_polytope


METHODS = ("group_hoeffding", "group_stitched", "group_bernstein", "betting_cells", "betting_directions", "iid_rows")
BETTING_GRID = .9 * np.exp2(-np.arange(13))


@dataclass(frozen=True)
class Region:
    matrix: np.ndarray
    limits: np.ndarray

    def constraints(self):
        return np.vstack((self.matrix, -self.matrix)), np.r_[self.limits[:, 1], -self.limits[:, 0]]

    def contains(self, joint, tolerance=1e-8):
        marginal = self.matrix @ joint.ravel()
        return bool(np.all(marginal >= self.limits[:, 0] - tolerance)
                    and np.all(marginal <= self.limits[:, 1] + tolerance))


def normalize_groups(counts):
    x = np.asarray(counts, dtype=float)
    if x.ndim < 2 or len(x) == 0 or np.any(~np.isfinite(x) | (x < 0) | (x % 1 != 0)):
        raise ValueError("Expected finite nonnegative integer group counts")
    x = x.reshape(len(x), -1)
    size = x.sum(axis=1)
    if np.any(size <= 0):
        raise ValueError("Every group needs at least one row")
    return x / size[:, None]


def _lower_betting(observed, alpha):
    values, counts = np.unique(observed, return_counts=True)
    threshold = np.log(2 / alpha)

    def centered_log_wealth(mean):
        log_wealth = counts @ np.log1p((values - mean)[:, None] * BETTING_GRID)
        return logsumexp(log_wealth) - np.log(len(BETTING_GRID)) - threshold

    if centered_log_wealth(0.) <= 0:
        return 0.
    return brentq(centered_log_wealth, 0., 1., xtol=1e-12)


def scalar_intervals(observed, method, alpha_per_direction):
    n = len(observed)
    if method in ("betting_cells", "betting_directions"):
        low = [_lower_betting(col, alpha_per_direction) for col in observed.T]
        high = [1 - _lower_betting(1 - col, alpha_per_direction) for col in observed.T]
        return np.column_stack((low, high))
    mean = observed.mean(axis=0)
    if method == "group_stitched":
        epoch = n.bit_length() - 1
        center = np.exp2(epoch + .5)
        x = np.log(2 * (epoch + 1) * (epoch + 2) / alpha_per_direction)
        tilt = np.sqrt(8 * x / center)
        radius = x / (n * tilt) + tilt / 8
    elif method == "group_bernstein":
        if n == 1:
            return np.tile((0., 1.), (len(mean), 1))
        x = np.log(4 * n * (n + 1) / alpha_per_direction)
        radius = np.sqrt(2 * observed.var(axis=0, ddof=1) * x / n) + 7 * x / (3 * (n - 1))
    elif method == "group_hoeffding":
        radius = np.sqrt(np.log(2 * n * (n + 1) / alpha_per_direction) / (2 * n))
    else:
        raise ValueError(f"Unknown group interval method {method}")
    return np.column_stack((np.maximum(0., mean - radius), np.minimum(1., mean + radius)))


def policy_directions(utilities, reference):
    """Fixed, bounded directions relevant to deployment utility gaps."""
    scores = utilities.reshape(len(utilities), -1)
    diff = (scores[:, None, :] - scores[np.asarray(reference)][None, :, :]).reshape(-1, scores.shape[1])
    shifted = diff - diff.min(axis=1, keepdims=True)
    nondeterministic = shifted.max(axis=1) > 1e-12
    filtered = shifted[nondeterministic]
    unique = np.unique(np.round(filtered / filtered.max(axis=1, keepdims=True), 12), axis=0)
    # Complementary directions produce the same two-sided band.
    canonical = np.where(unique[:, :1] > .5, 1 - unique, unique)
    unique = np.unique(np.round(canonical, 12), axis=0)
    return unique[np.minimum((unique > 1e-10).sum(axis=1), (unique < 1 - 1e-10).sum(axis=1)) > 1]


def panel_maps(shape):
    eye = np.eye(np.prod(shape, dtype=int)).reshape(*shape, -1)
    return eye.sum(axis=2).reshape(-1, eye.shape[-1]), eye.sum(axis=1).reshape(-1, eye.shape[-1])


def _iid_counts_band(counts, alpha_per_direction):
    total = counts.reshape(len(counts), -1).sum(axis=0)
    n = int(total.sum())
    mean = total / n
    radius = np.sqrt(np.log(2 * n * (n + 1) / alpha_per_direction) / (2 * n))
    return np.column_stack((np.maximum(0., mean - radius), np.minimum(1., mean + radius)))


def group_region(a_counts, v_counts, paired_counts, utilities, reference, method, alpha=.05):
    if not np.isfinite(alpha) or not 0. < alpha < 1. or method not in METHODS:
        raise ValueError("Invalid confidence budget or method")
    shape = utilities.shape[1:]
    if (a_counts.shape[1:], v_counts.shape[1:]) != (shape[:2], (shape[0], shape[2])):
        raise ValueError("Panel shapes must match the utility tensor")
    a_map, v_map = panel_maps(shape)
    streams = [(a_counts, a_map), (v_counts, v_map)]
    extra = np.empty((0, a_map.shape[1]))
    if paired_counts is not None:
        if paired_counts.shape[1:] != shape:
            raise ValueError("Paired counts need the joint state shape")
        if len(paired_counts):
            streams.append((paired_counts, np.eye(a_map.shape[1])))
        if method == "betting_directions":
            extra = policy_directions(utilities, reference)

    n_cells = a_map.shape[0] + v_map.shape[0] + int(paired_counts is not None) * a_map.shape[1]
    cell_budget = alpha * (.75 if len(extra) else 1.) / n_cells
    limits = []
    for raw, _ in streams:
        observations = normalize_groups(raw)
        interval = (_iid_counts_band(raw, cell_budget) if method == "iid_rows"
                    else scalar_intervals(observations, method, cell_budget))
        limits.append(interval)
    matrices = [part for _, part in streams]
    if len(extra) and len(streams) == 3:
        values = np.clip(observations @ extra.T, 0., 1.)
        limits.append(scalar_intervals(values, method, alpha * .25 / len(extra)))
        matrices.append(extra)
    return Region(np.vstack(matrices), np.vstack(limits))


def certify_region(region, utilities, reference):
    """Compute a certificate or report an empty simultaneous confidence region."""
    constraints, rhs = region.constraints()
    states = region.matrix.shape[1]
    eq, mass = np.ones((1, states)), np.ones(1)
    feasible = linprog(np.zeros(states), A_ub=constraints, b_ub=rhs, A_eq=eq, b_eq=mass,
                       bounds=(0., None), method="highs")
    if feasible.status == 2:
        return None
    if not feasible.success:
        raise RuntimeError(feasible.message)
    return _certify_polytope(utilities, reference, np.zeros(states), eq, mass, constraints, rhs)


def action(certificate, margin):
    if certificate is None:
        return "empty"
    if certificate.upper < margin - 1e-9:
        return "retain"
    if certificate.deployable > margin + 1e-9:
        return "switch"
    return "unresolved"
