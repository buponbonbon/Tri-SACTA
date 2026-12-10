"""Transportation-polytope certificates for categorical acquisition panels."""

import numpy as np
from scipy.optimize import linprog

from bounds import Certificate


def panel_constraints(a_panel, v_panel, audited=None):
    """Return constraints M @ joint == mass for the two consistent panels."""
    labels, n_a = a_panel.shape
    v_labels, n_v = v_panel.shape
    if labels != v_labels or not np.allclose(a_panel.sum(axis=1), v_panel.sum(axis=1), atol=1e-10):
        raise ValueError("Panels must have the same mass for each label")
    if any(np.any(~np.isfinite(p) | (p < 0)) for p in (a_panel, v_panel)):
        raise ValueError("Panel mass must be finite and nonnegative")
    cells = np.arange(labels * n_a * n_v).reshape(labels, n_a, n_v)
    identity = np.eye(cells.size)
    rows = identity[cells].sum(axis=2).reshape(-1, cells.size)
    cols = identity[cells[:, :, :-1]].sum(axis=1).reshape(-1, cells.size)
    matrix = np.vstack([rows, cols])
    mass = np.r_[a_panel.ravel(), v_panel[:, :-1].ravel()]
    if audited is not None:
        cells = cells[np.isfinite(audited)]
        matrix = np.vstack([matrix, identity[cells]])
        mass = np.r_[mass, audited[np.isfinite(audited)]]
    return matrix, mass


def _checked(result):
    if not result.success:
        raise RuntimeError(result.message)
    return result


def _robust_mixture(u, matrix, mass, reference, offset, dual_bounds):
    n_policy, n_states = u.shape
    n_constraints = len(mass)
    n_vars = n_policy + len(reference) * n_constraints + 1
    constraints = np.zeros((len(reference) * (1 + n_states), n_vars))
    rhs = np.zeros(len(constraints))
    intercept = u @ offset
    for i, baseline in enumerate(reference):
        dual = slice(n_policy + i * n_constraints, n_policy + (i + 1) * n_constraints)
        row = i * (1 + n_states)
        constraints[row, :n_policy] = -intercept
        constraints[row, dual] = -mass
        constraints[row, -1] = 1
        rhs[row] = -intercept[baseline]
        row_slice = slice(row + 1, row + 1 + n_states)
        constraints[row_slice, :n_policy] = -u.T
        constraints[row_slice, dual] = matrix.T
        rhs[row_slice] = -u[baseline]
    simplex = np.r_[np.ones(n_policy), np.zeros(n_vars - n_policy)]
    objective = np.r_[np.zeros(n_vars - 1), -1]
    lp = _checked(linprog(
        objective, A_ub=constraints, b_ub=rhs, A_eq=[simplex], b_eq=[1.0],
        bounds=[(0, 1)] * n_policy + dual_bounds * len(reference) + [(None, None)],
        method="highs",
    ))
    return lp.x[-1], lp.x[:n_policy]


def certify_transport(a_panel, v_panel, utilities, reference, audited=None, paired_minimum=None):
    """Bounds, extremal joint laws, and a uniformly optimized mixture."""
    matrix, mass = panel_constraints(a_panel, v_panel, audited)
    n_states = matrix.shape[1]
    offset = np.zeros(n_states) if paired_minimum is None else np.asarray(paired_minimum).ravel()
    if offset.shape != (n_states,) or np.any(~np.isfinite(offset) | (offset < 0)):
        raise ValueError("Paired mass must be finite, nonnegative and match the state space")
    return _certify_polytope(utilities, reference, offset, matrix, mass - matrix @ offset)


def certify_panel_intervals(a_interval, v_interval, utilities, reference):
    """Certify the gain over joint laws fitting interval-valued panel cells."""
    state_shape = utilities.shape[1:]
    if (a_interval.shape, v_interval.shape) != (
        (*state_shape[:2], 2), (state_shape[0], state_shape[2], 2),
    ):
        raise ValueError("Panel interval shapes must match the label and signal alphabets")
    if any(np.any(~np.isfinite(panel)) or np.any(panel[..., 0] > panel[..., 1])
           for panel in (a_interval, v_interval)):
        raise ValueError("Each panel needs finite, ordered endpoints")
    cell_count = int(np.prod(state_shape))
    identity = np.eye(cell_count).reshape(*state_shape, cell_count)
    a_map = identity.sum(axis=2).reshape(-1, cell_count)
    v_map = identity.sum(axis=1).reshape(-1, cell_count)
    image = np.vstack([a_map, v_map])
    limits = np.vstack([a_interval.reshape(-1, 2), v_interval.reshape(-1, 2)])
    return _certify_polytope(
        utilities, reference, np.zeros(cell_count), np.ones((1, cell_count)), np.ones(1),
        np.vstack([image, -image]), np.r_[limits[:, 1], -limits[:, 0]],
    )


def _certify_polytope(utilities, reference, offset, matrix, mass, inequalities=None, cap=None):
    n_states = matrix.shape[1]
    u = utilities.reshape(-1, n_states)
    eq = np.c_[matrix, np.zeros(len(mass))]
    objective = np.r_[np.zeros(n_states), 1]
    bounds = [(0, None)] * n_states + [(None, None)]

    def solve(diff, sign):
        constraints = np.c_[diff, np.full(len(diff), -sign)]
        rhs = -(diff @ offset)
        if inequalities is not None:
            constraints = np.vstack((constraints, np.c_[inequalities, np.zeros(len(cap))]))
            rhs = np.r_[rhs, cap]
        return _checked(linprog(
            sign * objective, A_ub=constraints, b_ub=rhs,
            A_eq=eq, b_eq=mass, bounds=bounds, method="highs",
        ))

    lower = min((solve(u - u[b], 1) for b in reference), key=lambda lp: lp.fun)
    upper = min((solve(u[list(reference)] - policy, -1) for policy in u), key=lambda lp: lp.fun)
    dual_bounds = [(None, None)] * len(mass)
    if inequalities is not None:
        matrix = np.vstack((matrix, inequalities))
        mass = np.r_[mass, cap]
        dual_bounds += [(None, 0)] * len(cap)
    value, mixture = _robust_mixture(u, matrix, mass, reference, offset, dual_bounds)
    shape = utilities.shape[1:]
    return Certificate(
        lower.fun, -upper.fun, (lower.x[:-1] + offset).reshape(shape), (upper.x[:-1] + offset).reshape(shape),
        value, mixture,
    )
