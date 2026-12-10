"""Anytime marginal uncertainty for an independently sampled group stream."""

import numpy as np


def _bounded_panel(group_counts, cell_count, alpha):
    counts = np.asarray(group_counts, dtype=float)
    if counts.ndim != 3 or any(side == 0 for side in counts.shape):
        raise ValueError("Expected a nonempty (group, label, signal) count array")
    if np.any(~np.isfinite(counts) | (counts < 0) | (counts % 1 != 0)):
        raise ValueError("Group counts must be finite nonnegative integers")
    mass = counts.sum(axis=(1, 2))
    if np.any(mass == 0):
        raise ValueError("Each observed group needs at least one recorded unit")
    normalized = counts / mass[:, None, None]
    mean = normalized.mean(axis=0)
    n = len(normalized)
    # Per cell, spend alpha/(K*n*(n+1)) at prefix n. The series
    # telescopes, so adaptive stopping along the prefixes preserves coverage.
    radius = np.sqrt(np.log(2 * cell_count * n * (n + 1) / alpha) / (2 * n))
    return np.stack((np.maximum(0., mean - radius), np.minimum(1., mean + radius)), axis=-1)


def anytime_group_panels(a_counts, v_counts, alpha=.05):
    """Joint confidence bands for uniform-group rather than uniform-row sampling.

    Each channel panel is an ordered prefix of i.i.d. groups from its
    target population. Consecutive samples within a group may be dependent.
    The two prefixes may have different lengths and may share groups.
    """
    a, v = np.asarray(a_counts), np.asarray(v_counts)
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    if a.ndim != 3 or v.ndim != 3 or a.shape[1] != v.shape[1]:
        raise ValueError("Both panels must use one common label alphabet")
    cells = a.shape[1] * a.shape[2] + v.shape[1] * v.shape[2]
    return _bounded_panel(a, cells, alpha), _bounded_panel(v, cells, alpha)
