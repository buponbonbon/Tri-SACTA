import itertools
import unittest

import numpy as np
from scipy.optimize import linprog

from bounds import FIXED, POLICIES, Margins, Policy, certify, gains_at, policy_payoffs
from pair_audit import whole_stratum_design
from panel_uncertainty import simultaneous_intervals
from transport import certify_panel_intervals, certify_transport, panel_constraints


def counterexample():
    margins = Margins(np.array([.5, .5]), np.array([.2, .2]), np.array([.4, .1]))
    predicted = {
        "root": np.array([[0, 0], [0, 0]]),
        "a": np.array([[1, 1], [1, 1]]),
        "v": np.array([[0, 1], [0, 1]]),
        "av": np.array([[1, 0], [0, 0]]),
    }
    return margins, policy_payoffs(predicted, 2, .12)


class PanelBoundsTests(unittest.TestCase):
    def test_legal_schedule_utility(self):
        margins, utility = counterexample()
        overlap = np.array([.1, .1])
        scores, gap = gains_at(margins, utility, overlap)
        continuation = POLICIES.index(Policy(0, (0,)))
        self.assertAlmostEqual(scores[continuation], .608)
        self.assertAlmostEqual(scores[list(FIXED)].max(), .56)
        self.assertAlmostEqual(gap, .048)

    def test_sharp_witnesses_and_uniform_policy(self):
        margins, utility = counterexample()
        answer = certify(margins, utility)
        self.assertAlmostEqual(answer.lower, 0)
        self.assertAlmostEqual(answer.upper, .048)
        self.assertAlmostEqual(answer.deployable, -.0276)
        np.testing.assert_allclose(answer.policy_mix[[0, 2]], [.7, .3], atol=1e-9)
        for overlap, bound in ((answer.lower_witness, answer.lower), (answer.upper_witness, answer.upper)):
            law = margins.law(overlap)
            np.testing.assert_array_less(-1e-10, law)
            np.testing.assert_allclose(law.sum(axis=(1, 2)), margins.total)
            np.testing.assert_allclose(law[:, 1, :].sum(axis=1), margins.a_one)
            np.testing.assert_allclose(law[:, :, 1].sum(axis=1), margins.v_one)
            self.assertAlmostEqual(gains_at(margins, utility, overlap)[1], bound)

    def test_uniform_lp_against_all_vertices(self):
        rng = np.random.default_rng(24)
        for _ in range(12):
            truth = rng.random((3, 2, 2))
            truth /= truth.sum()
            margins = Margins(truth.sum(axis=(1, 2)), truth[:, 1, :].sum(1), truth[:, :, 1].sum(1))
            utilities = rng.uniform(-.5, 1, (len(POLICIES), 3, 2, 2))
            computed = certify(margins, utilities)
            scores = [
                np.einsum("pyav,yav->p", utilities, margins.law(np.array(vertex)))
                for vertex in itertools.product(*margins.parameter_limits())
            ]
            rhs = [-s[list(FIXED)].max() for s in scores]
            expect = linprog(
                [0] * len(POLICIES) + [-1], A_ub=[np.r_[-s, 1] for s in scores], b_ub=rhs,
                A_eq=[[1] * len(POLICIES) + [0]], b_eq=[1],
                bounds=[(0, None)] * len(POLICIES) + [(None, None)], method="highs",
            )
            self.assertTrue(expect.success)
            self.assertAlmostEqual(computed.deployable, -expect.fun)
            self.assertAlmostEqual(sum(computed.policy_mix), 1)
            self.assertLessEqual(computed.deployable, computed.lower + 1e-8)
            self.assertLessEqual(computed.lower, computed.upper + 1e-8)
            self.assertAlmostEqual(gains_at(margins, utilities, computed.lower_witness)[1], computed.lower)
            self.assertAlmostEqual(gains_at(margins, utilities, computed.upper_witness)[1], computed.upper)

    def test_partial_audit_and_full_collapse(self):
        margins, utility = counterexample()
        full = np.array([.14, .02])
        expected = gains_at(margins, utility, full)[1]
        blank, partial, audited = (
            certify(margins, utility, audited=x) for x in (None, np.array([full[0], np.nan]), full)
        )
        self.assertLessEqual(blank.lower, partial.lower)
        self.assertLessEqual(partial.lower, expected + 1e-9)
        self.assertLessEqual(expected, partial.upper + 1e-9)
        self.assertLessEqual(partial.upper, blank.upper)
        self.assertAlmostEqual(audited.lower, expected)
        self.assertAlmostEqual(audited.upper, expected)
        self.assertAlmostEqual(audited.deployable, expected)

    def test_rejects_audit_incompatible_with_logs(self):
        margins, utility = counterexample()
        with self.assertRaises(ValueError):
            certify(margins, utility, audited=np.array([.02, .1]))

    def test_enumerates_small_integer_transport_polytopes(self):
        margins, utility = counterexample()
        low, high = margins.parameter_limits().T
        grid = [np.arange(round(l * 100), round(h * 100) + 1) / 100 for l, h in zip(low, high)]
        gaps = [gains_at(margins, utility, np.asarray(p))[1] for p in itertools.product(*grid)]
        result = certify(margins, utility)
        self.assertAlmostEqual(result.lower, min(gaps))
        self.assertAlmostEqual(result.upper, max(gaps))

    def test_transport_matches_binary_solver_with_exact_audit_cell(self):
        margins, utility = counterexample()
        a_panel = np.c_[margins.total - margins.a_one, margins.a_one]
        v_panel = np.c_[margins.total - margins.v_one, margins.v_one]
        exact_cells = np.full((2, 2, 2), np.nan)
        exact_cells[1, 1, 1] = .03
        binary = certify(margins, utility, audited=np.array([np.nan, .03]))
        general = certify_transport(a_panel, v_panel, utility, FIXED, audited=exact_cells)
        for field in ("lower", "upper", "deployable"):
            self.assertAlmostEqual(getattr(binary, field), getattr(general, field))

    def test_transport_partial_pairing_preserves_truth_and_tightens(self):
        margins, utility = counterexample()
        true_law = margins.law(np.array([.14, .02]))
        a_panel, v_panel = true_law.sum(axis=2), true_law.sum(axis=1)
        gain = gains_at(margins, utility, true_law[:, 1, 1])[1]
        previous = None
        for proportion in (0., .2, .5, 1.):
            minimum = true_law * proportion
            ans = certify_transport(a_panel, v_panel, utility, FIXED, paired_minimum=minimum)
            for witness in (ans.lower_witness, ans.upper_witness):
                np.testing.assert_array_less(minimum - 1e-10, witness)
                np.testing.assert_allclose(witness.sum(axis=2), a_panel)
                np.testing.assert_allclose(witness.sum(axis=1), v_panel)
            self.assertLessEqual(ans.lower, gain + 1e-8)
            self.assertLessEqual(gain, ans.upper + 1e-8)
            if previous:
                self.assertGreaterEqual(ans.lower, previous.lower - 1e-8)
                self.assertLessEqual(ans.upper, previous.upper + 1e-8)
                self.assertGreaterEqual(ans.deployable, previous.deployable - 1e-8)
            previous = ans
        self.assertAlmostEqual(previous.lower, gain)
        self.assertAlmostEqual(previous.upper, gain)
        self.assertAlmostEqual(previous.deployable, gain)

    def test_three_way_transport_matches_vertex_comparator(self):
        rng = np.random.default_rng(52)
        utility = rng.uniform(-1, 1, (5, 2, 3, 3))
        reference = (0, 1)
        uniform = np.full((2, 3), 1 / 6)
        permutations = [np.eye(3)[list(p)] / 6 for p in itertools.permutations(range(3))]
        scores = [np.einsum("pyav,yav->p", utility, np.stack(pair))
                  for pair in itertools.product(permutations, repeat=2)]
        expected = linprog(
            [0, 0, 0, 0, 0, -1], A_ub=[np.r_[-s, 1] for s in scores],
            b_ub=[-s[list(reference)].max() for s in scores], A_eq=[[1, 1, 1, 1, 1, 0]],
            b_eq=[1], bounds=[(0, 1)] * 5 + [(None, None)], method="highs",
        )
        self.assertTrue(expected.success)
        answer = certify_transport(uniform, uniform, utility, reference)
        self.assertAlmostEqual(answer.deployable, -expected.fun)
        for witness, bound in ((answer.lower_witness, answer.lower), (answer.upper_witness, answer.upper)):
            np.testing.assert_allclose(witness.sum(axis=1), uniform)
            np.testing.assert_allclose(witness.sum(axis=2), uniform)
            score = np.einsum("pyav,yav->p", utility, witness)
            self.assertAlmostEqual(bound, score.max() - score[list(reference)].max())

    def test_whole_stratum_design_is_minimal_against_cycle_checks(self):
        a = np.array([[.3, .1, .6]])
        v = np.array([[.4, .2, .4]])
        u = np.array([[[[0., 0., 0.], [0., 0., 0.], [0., 0., 0.]]],
                      [[[0., 1., 2.], [2., 3., 4.], [1., 2., 1.]]]])
        selected, full = whole_stratum_design(a, v, u)
        np.testing.assert_array_equal(selected, [[True, True, False]])
        self.assertAlmostEqual(full, .4)
        for mask in itertools.product((False, True), repeat=3):
            kept = np.flatnonzero(~np.array(mask))
            identifiable = all(
                np.isclose(u[1, 0, i, j] + u[1, 0, k, l], u[1, 0, k, j] + u[1, 0, i, l])
                for i, k in itertools.combinations(kept, 2)
                for j, l in itertools.combinations(range(3), 2)
            )
            if identifiable:
                self.assertGreaterEqual(a[0, list(mask)].sum() + 1e-10, a[selected].sum())
        a = np.array([[.3, .3, .4]])
        selected, full = whole_stratum_design(a, v, u)
        np.testing.assert_array_equal(selected, [[False, False, True]])
        self.assertAlmostEqual(a[selected].sum(), .4)
        self.assertAlmostEqual(full, .6)

    def test_panel_intervals_nest_exact_certificates(self):
        margins, utility = counterexample()
        a_panel = np.c_[margins.total - margins.a_one, margins.a_one]
        v_panel = np.c_[margins.total - margins.v_one, margins.v_one]
        exact = certify_transport(a_panel, v_panel, utility, FIXED)
        a_int, v_int = [np.stack((p, p), axis=-1) for p in (a_panel, v_panel)]
        restricted = certify_panel_intervals(a_int, v_int, utility, FIXED)
        for field in ("lower", "upper", "deployable"):
            self.assertAlmostEqual(getattr(exact, field), getattr(restricted, field))
        a_int, v_int = [np.stack((np.maximum(0, p - .05), np.minimum(1, p + .05)), axis=-1)
                        for p in (a_panel, v_panel)]
        wide = certify_panel_intervals(a_int, v_int, utility, FIXED)
        self.assertLessEqual(wide.lower, exact.lower + 1e-10)
        self.assertGreaterEqual(wide.upper + 1e-10, exact.upper)
        self.assertLessEqual(wide.deployable, exact.deployable + 1e-10)

    def test_binomial_panel_intervals_include_extreme_counts(self):
        a, v = simultaneous_intervals(np.array([[20, 0], [0, 0]]), np.array([[0, 20], [0, 0]]))
        self.assertEqual(a[0, 0, 1], 1)
        self.assertEqual(v[0, 0, 0], 0)
        self.assertTrue(np.all(np.isfinite(a)))
        self.assertTrue(np.all(np.isfinite(v)))

    def test_whole_stratum_design_identifies_even_unused_policy_margins(self):
        rng = np.random.default_rng(95)
        joint = rng.integers(1, 9, size=(2, 3, 3)).astype(float)
        joint /= joint.sum()
        utilities = rng.integers(-2, 3, size=(5, *joint.shape)).astype(float)
        utilities[:, 0, 1] = utilities[:, 0, 0] + 2
        a_panel, v_panel = joint.sum(axis=2), joint.sum(axis=1)
        mask, _ = whole_stratum_design(a_panel, v_panel, utilities)
        matrix, mass = panel_constraints(a_panel, v_panel)
        margins = (utilities - utilities[0]).reshape(len(utilities), -1)
        minimum = (joint * mask[:, :, None]).ravel()
        self.assertGreater(minimum.sum(), 0)
        self.assertLess(minimum.sum(), 1)
        for contrast in margins:
            low = linprog(contrast, A_eq=matrix, b_eq=mass, bounds=list(zip(minimum, [None] * len(minimum))))
            high = linprog(-contrast, A_eq=matrix, b_eq=mass, bounds=list(zip(minimum, [None] * len(minimum))))
            self.assertTrue(low.success and high.success)
            self.assertAlmostEqual(low.fun, contrast @ joint.ravel())
            self.assertAlmostEqual(-high.fun, low.fun)


if __name__ == "__main__":
    unittest.main()
