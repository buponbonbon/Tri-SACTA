"""Exact specialized certificates when the common comparator is known."""

import numpy as np

from bounds import Certificate, FIXED, _solve, certify


def certify_fast(margins, utilities, limits, reference=FIXED):
    """Return an exact certificate and the specialized path used, if any."""
    intercept, slopes = margins.affine_payoffs(utilities)
    lower, upper = np.asarray(limits).T
    fixed = np.asarray(reference)
    if np.array_equal(lower, upper):
        scores = intercept + slopes @ lower
        relative = scores - scores[fixed].max()
        winner = relative.argmax()
        mix = np.eye(len(relative))[winner]
        profiles = (relative, np.zeros_like(slopes), np.zeros_like(slopes))
        value = relative[winner]
        return Certificate(value, value, lower, lower, value, mix, profiles), "point"

    fixed_slopes = slopes[fixed]
    fixed_intercept = intercept[fixed]
    pairwise = fixed_slopes[:, None] - fixed_slopes[None, :]
    minimum = (fixed_intercept[:, None] - fixed_intercept +
               np.minimum(pairwise * lower, pairwise * upper).sum(axis=-1))
    dominant = fixed[np.all(minimum >= 0., axis=1)]
    if not len(dominant):
        return certify(margins, utilities, reference, overlap_limits=limits), "lp"
    comparator = dominant[0]
    offset = intercept - intercept[comparator]
    delta = slopes - slopes[comparator]
    supported = np.where(delta > 0, upper, lower)
    maxima = offset + (delta * supported).sum(axis=1)
    winner = maxima.argmax()
    # The dual of the one-comparator epigraph problem is the optimal
    # mixture over deterministic schedules, by finite minimax duality.
    n = len(lower)
    result = _solve(
        np.r_[np.zeros(n), 1], np.c_[delta, -np.ones(len(offset))],
        -offset, list(zip(lower, upper)) + [(None, None)],
    )
    profiles = (maxima, np.maximum(-delta, 0.), np.minimum(-delta, 0.))
    return Certificate(result.fun, maxima[winner], result.x[:-1], supported[winner],
                       result.fun, -result.ineqlin.marginals, profiles), "dominant"
