"""Group-block utility scores and running confidence-region intersection."""

from dataclasses import dataclass

import numpy as np

from stream_certificate import (
    Region, group_region, normalize_groups, panel_maps, policy_directions, scalar_intervals,
)


BLOCK_SIZE = 4
CELL_FRACTION = .8
MAX_RANGE = 1.15


@dataclass(frozen=True)
class BlockScores:
    directions: np.ndarray
    a: np.ndarray
    v: np.ndarray
    residual: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def train_scores(pilot, utilities, reference):
    """Estimate frozen linear variance controls from independent paired groups."""
    directions = policy_directions(utilities, reference)
    a_map, v_map = panel_maps(utilities.shape[1:])
    paired = normalize_groups(pilot)
    a, v = paired @ a_map.T, paired @ v_map.T
    x = np.column_stack((a, v))
    centered = x - x.mean(axis=0)
    target = paired @ directions.T
    centered_target = target - target.mean(axis=0)
    cov = centered.T @ centered / len(x)
    n_a = a.shape[1]
    penalty = np.zeros_like(cov)
    penalty[:n_a, :n_a] = cov[:n_a, :n_a] / BLOCK_SIZE
    penalty[n_a:, n_a:] = cov[n_a:, n_a:] / BLOCK_SIZE
    coefficients = np.linalg.solve(cov + penalty + .001 * np.eye(len(cov)),
                                   centered.T @ centered_target / len(x)).T
    left, right = coefficients[:, :n_a], coefficients[:, n_a:]
    left_effect, right_effect = left @ a_map, right @ v_map

    def parts(scale):
        multiplier = scale[:, None]
        a_part, v_part = multiplier * left, multiplier * right
        residual = directions - multiplier * (left_effect + right_effect)
        lower = residual.min(axis=1) + a_part.min(axis=1) + v_part.min(axis=1)
        upper = residual.max(axis=1) + a_part.max(axis=1) + v_part.max(axis=1)
        return residual, lower, upper

    lo, hi = np.zeros(len(directions)), np.ones(len(directions))
    _, min_score, max_score = parts(hi)
    bound = MAX_RANGE * np.ptp(directions, axis=1)
    shrink = max_score - min_score > bound + 1e-12
    for _ in range(34):
        mid = (lo + hi) / 2
        _, min_score, max_score = parts(mid)
        inside = max_score - min_score <= bound
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)
    scale = np.where(shrink, lo, 1.)
    residual, min_score, max_score = parts(scale)
    return BlockScores(directions, left * scale[:, None], right * scale[:, None],
                       residual, min_score, max_score)


def observations(a, v, paired, model):
    """One observation per block, with equal weight per group within an arm."""
    n = len(paired)
    if not n or len(a) != BLOCK_SIZE * n or len(v) != BLOCK_SIZE * n:
        raise ValueError("Expected four A and four V groups per paired inference group")
    pa, pv = normalize_groups(a), normalize_groups(v)
    block_a = pa.reshape(n, BLOCK_SIZE, -1).mean(axis=1) @ model.a.T
    block_v = pv.reshape(n, BLOCK_SIZE, -1).mean(axis=1) @ model.v.T
    observed = normalize_groups(paired) @ model.residual.T + block_a + block_v
    if np.any((observed < model.lower - 1e-9) | (observed > model.upper + 1e-9)):
        raise ValueError("Observed an out-of-range utility score")
    return observed


def score_limits(score, lower, upper, alpha):
    scaled = np.clip((score - lower) / (upper - lower), 0., 1.)
    interval = scalar_intervals(scaled, "betting_cells", alpha / score.shape[1])
    return interval * (upper - lower)[:, None] + lower[:, None]


def apply_scores(a, v, all_paired, utility, reference, model, method, alpha=.05, pilot_count=32):
    if method not in ("paired_scores", "blocked_scores"):
        return group_region(a, v, all_paired, utility, reference, "betting_cells", alpha)
    cell = group_region(a, v, all_paired, utility, reference, "betting_cells", alpha * CELL_FRACTION)
    if len(model.directions) == 0:
        return cell
    if method == "paired_scores":
        directions = model.directions
        score = normalize_groups(all_paired) @ directions.T
        lower, upper = directions.min(axis=1), directions.max(axis=1)
    else:
        directions = model.directions
        score = observations(a, v, all_paired[pilot_count:], model)
        lower, upper = model.lower, model.upper
    limits = score_limits(score, lower, upper, alpha * (1 - CELL_FRACTION))
    return Region(np.vstack((cell.matrix, directions)), np.vstack((cell.limits, limits)))


def intersect(previous, current):
    """Retain every earlier band over the same predeclared directions."""
    if previous is None:
        return current
    if not np.array_equal(previous.matrix, current.matrix):
        raise ValueError("Running intersection requires fixed directions in fixed order")
    return Region(current.matrix, np.column_stack((
        np.maximum(previous.limits[:, 0], current.limits[:, 0]),
        np.minimum(previous.limits[:, 1], current.limits[:, 1]),
    )))
