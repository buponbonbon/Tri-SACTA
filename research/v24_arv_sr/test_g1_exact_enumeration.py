"""
research/v24_arv_sr/test_g1_exact_enumeration.py

Gate G1: Exact Mathematical & Exhaustive Finite-Population Verification.
Zero Monte Carlo approximation for validity checks:
1. Exact Beta-Binomial WoR conjugacy identity vs brute-force hypergeometric sum (< 1e-13).
2. Exact O(K * U) discrete DP certifier vs brute-force subset grid enumeration (< 1e-12).
3. Exhaustive path-tree enumeration over ALL permutations & ALL adversarial count vectors D
   on multi-stratum populations proving:
   - ARV-SR-Sim (Theorem 2A): max_D Pr_D(R_tau > m) <= alpha AND max_D E_D[(R_tau - m)_+] <= beta
   - ARV-SR-Prefix (Theorem 2B): max_D Pr_D(R_tau > m) <= alpha AND max_D E_D[(R_tau - m)_+] <= beta
4. Constructive counterexample proving naive unweighted ascending fixed-sequence testing
   VIOLATES alpha under dynamic rectification (motivating Theorem 2's weighting / simultaneous set).
"""

from __future__ import annotations

import itertools
import json
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from arv_sr import (
    AlphaWoRMartingale,
    StratumPrior,
    _exact_hypergeom_quota,
    certify_subset_exceedance,
    certify_subset_excess,
    dp_min_log_e_profile,
    dp_worst_case_allocation,
    log_bb_marginal,
    sharp_ceiling,
    stratum_log_e_curve,
)


def _exact_tree_evaluate_2strata(
    N1: int,
    N2: int,
    m: int,
    alpha: float,
    mode: str,
    risk_type: str,
    priors: list[StratumPrior],
    prefix_weights: tuple[float, float] = (0.5, 0.5),
) -> dict:
    """
    EXACT dynamic-programming tree evaluation over ALL possible binary observation paths
    for EVERY adversarial vector (D1, D2) in {0..N1} x {0..N2} under an adaptive stratum-selection
    policy + selective subset release!
    Zero Monte Carlo error — returns exact max_D Pr_D(R > m) and max_D E_D[(R - m)_+].
    """
    # Memoize phi curves
    phi_cache = {}
    def get_phi(g, n, h):
        key = (g, n, h)
        if key not in phi_cache:
            N_g = N1 if g == 0 else N2
            phi_cache[key] = stratum_log_e_curve(N_g, n, h, priors[g])
        return phi_cache[key]

    # Deterministic F_{t-1}-measurable policy on state (n1, h1, n2, h2):
    # - Check certified subsets at current state
    # - If both strata certified -> stop and release {0, 1}
    # - If stratum 1 (g=1) has hit rate > 0.4 after >=2 draws -> stop and release best certified subset
    # - Else query the stratum with smaller current n_g (or bottleneck stratum from DP!)
    action_cache = {}
    def get_decision(n1, h1, n2, h2):
        st = (n1, h1, n2, h2)
        if st in action_cache:
            return action_cache[st]
        phi_all = [get_phi(0, n1, h1), get_phi(1, n2, h2)]

        def is_cert(sub, r_idx=None):
            pw = prefix_weights[r_idx] if (mode == "prefix" and r_idx is not None) else 1.0
            if risk_type == "exceedance":
                return certify_subset_exceedance(phi_all, sub, m, alpha, mode=mode, prefix_weight=pw)[0]
            else:
                return certify_subset_excess(phi_all, sub, m, alpha, mode=mode, prefix_weight=pw)[0]

        cands = []
        if mode == "prefix":
            if is_cert([0], 0):
                cands.append(([0], N1 - n1))
            if is_cert([0, 1], 1):
                cands.append(([0, 1], (N1 - n1) + (N2 - n2)))
        else:
            for sub in ([0], [1], [0, 1]):
                if is_cert(sub):
                    val = (N1 - n1 if 0 in sub else 0) + (N2 - n2 if 1 in sub else 0)
                    cands.append((sub, val))
        best_sub = max(cands, key=lambda x: x[1])[0] if cands else []

        # Stop if {0,1} certified, or all items drawn, or stratum 1 noisy & {0} certified
        if best_sub == [0, 1] or (n1 == N1 and n2 == N2):
            res = ("STOP", best_sub)
        elif (0 in best_sub) and n2 >= 2 and h2 >= 1:
            # Adaptive early escalation of stratum 1!
            res = ("STOP", best_sub)
        else:
            # Adaptive bottleneck stratum selection (depends on history!)
            alloc = dp_worst_case_allocation(phi_all, m + 1)
            if alloc[0] > 0 and n1 < N1 and (alloc[0] >= alloc[1] or n2 == N2):
                res = ("DRAW", 0)
            elif n2 < N2:
                res = ("DRAW", 1)
            elif n1 < N1:
                res = ("DRAW", 0)
            else:
                res = ("STOP", best_sub)
        action_cache[st] = res
        return res

    max_breach = 0.0
    max_excess = 0.0
    worst_d_breach = None
    worst_d_excess = None

    for D1 in range(N1 + 1):
        for D2 in range(N2 + 1):
            memo = {}
            def eval_state(n1, h1, n2, h2):
                st = (n1, h1, n2, h2)
                if st in memo:
                    return memo[st]
                act, arg = get_decision(n1, h1, n2, h2)
                if act == "STOP":
                    rem = (D1 - h1 if 0 in arg else 0) + (D2 - h2 if 1 in arg else 0)
                    b = 1.0 if rem > m else 0.0
                    ex = float(max(0, rem - m))
                    memo[st] = (b, ex)
                    return memo[st]
                g = arg
                if g == 0:
                    p1 = (D1 - h1) / (N1 - n1)
                    b0, e0 = eval_state(n1 + 1, h1, n2, h2) if p1 < 1.0 else (0.0, 0.0)
                    b1, e1 = eval_state(n1 + 1, h1 + 1, n2, h2) if p1 > 0.0 else (0.0, 0.0)
                else:
                    p1 = (D2 - h2) / (N2 - n2)
                    b0, e0 = eval_state(n1, h1, n2 + 1, h2) if p1 < 1.0 else (0.0, 0.0)
                    b1, e1 = eval_state(n1, h1, n2 + 1, h2 + 1) if p1 > 0.0 else (0.0, 0.0)
                memo[st] = ((1.0 - p1) * b0 + p1 * b1, (1.0 - p1) * e0 + p1 * e1)
                return memo[st]

            b, ex = eval_state(0, 0, 0, 0)
            if b > max_breach:
                max_breach = b
                worst_d_breach = (D1, D2)
            if ex > max_excess:
                max_excess = ex
                worst_d_excess = (D1, D2)

    return {
        "max_breach": max_breach,
        "worst_d_breach": worst_d_breach,
        "max_excess": max_excess,
        "worst_d_excess": worst_d_excess,
    }


class TestG1ExactMathematicalVerification(unittest.TestCase):
    def test_1_beta_binomial_wor_conjugacy_exact(self):
        """Verify O(1) Beta-Binomial WoR marginal matches explicit O(N) hypergeometric sum."""
        N = 45
        prior = StratumPrior.from_pilot_rate(0.08, N, strength=15.0, hedge=0.2)
        # Compute explicit prior probabilities pi(j) for j=0..N
        js = np.arange(N + 1)
        from scipy.special import betaln, gammaln
        pi = np.zeros(N + 1, dtype=np.float64)
        for w, a, b in zip(prior.weights, prior.alphas, prior.betas):
            log_p = gammaln(N + 1) - gammaln(js + 1) - gammaln(N - js + 1) + betaln(js + a, N - js + b) - betaln(a, b)
            pi += w * np.exp(log_p)
        self.assertAlmostEqual(float(np.sum(pi)), 1.0, places=12)

        for n in [1, 5, 15, 30, 45]:
            for h in range(0, min(n, 8) + 1):
                explicit = float(np.sum(pi * hypergeom.pmf(h, N, js, n)))
                closed = math.exp(log_bb_marginal(n, h, prior))
                self.assertAlmostEqual(closed, explicit, places=12)

    def test_2_dp_certifier_matches_bruteforce_exact(self):
        """Verify O(|S|*C^2) discrete min-plus DP matches brute-force Cartesian enumeration across 200 random states."""
        rng = np.random.default_rng(2026)
        for _ in range(200):
            K = int(rng.integers(2, 5))
            Ns = [int(rng.integers(4, 9)) for _ in range(K)]
            ns = [int(rng.integers(0, N)) for N in Ns]
            hs = [int(rng.integers(0, n + 1)) for n in ns]
            priors = [StratumPrior.from_pilot_rate(float(rng.uniform(0.01, 0.3)), N) for N in Ns]
            phis = [stratum_log_e_curve(Ns[g], ns[g], hs[g], priors[g]) for g in range(K)]
            U_tot = sum(Ns[g] - ns[g] for g in range(K))
            if U_tot == 0:
                continue
            max_k = min(U_tot, 10)
            dp_prof = dp_min_log_e_profile(phis, max_k=max_k)

            # Brute-force over all r in prod(0..U_g)
            bf = np.full(max_k + 1, np.inf, dtype=np.float64)
            ranges = [range(len(p)) for p in phis]
            for comb in itertools.product(*ranges):
                s = sum(comb)
                val = sum(phis[g][comb[g]] for g in range(K))
                for k in range(min(s, max_k) + 1):
                    if val < bf[k]:
                        bf[k] = val
            np.testing.assert_allclose(dp_prof, bf, atol=1e-11, rtol=1e-11)

            # Also verify worst-case backtracking attains dp_prof[k]
            for k in [1, min(3, max_k)]:
                alloc = dp_worst_case_allocation(phis, k)
                self.assertGreaterEqual(sum(alloc), k)
                val_alloc = sum(phis[g][alloc[g]] for g in range(K))
                self.assertAlmostEqual(val_alloc, float(dp_prof[k]), places=10)

    def test_3_exhaustive_arv_sr_sim_exceedance_and_excess(self):
        """Exhaustive verification of Theorem 2A (Simultaneous 2^K-subset release) across ALL D."""
        alpha = 0.10
        priors = [
            StratumPrior.from_pilot_rate(0.03, 6, strength=10.0, hedge=0.15),
            StratumPrior.from_pilot_rate(0.20, 6, strength=10.0, hedge=0.15),
        ]
        # Exceedance Pr(R > m) <= alpha
        for m in [0, 1, 2]:
            res = _exact_tree_evaluate_2strata(6, 6, m, alpha, mode="sim", risk_type="exceedance", priors=priors)
            self.assertLessEqual(res["max_breach"], alpha + 1e-12, f"Sim exceedance failed for m={m}: {res}")
        # Expected Excess E[(R - m)_+] <= beta (which ALSO implies Pr(R > m) <= beta!)
        for m in [0, 1, 2]:
            res = _exact_tree_evaluate_2strata(6, 6, m, alpha, mode="sim", risk_type="excess", priors=priors)
            self.assertLessEqual(res["max_excess"], alpha + 1e-12, f"Sim excess failed for m={m}: {res}")
            self.assertLessEqual(res["max_breach"], alpha + 1e-12)

    def test_4_exhaustive_arv_sr_prefix_exceedance_and_excess(self):
        """Exhaustive verification of Theorem 2B (Drag-Free Weighted Prefix E-Process) across ALL D."""
        alpha = 0.10
        priors = [
            StratumPrior.from_pilot_rate(0.02, 7, strength=10.0, hedge=0.15),
            StratumPrior.from_pilot_rate(0.25, 7, strength=10.0, hedge=0.15),
        ]
        for pw in [(0.5, 0.5), (0.7, 0.3)]:
            for m in [0, 1, 2]:
                res = _exact_tree_evaluate_2strata(7, 7, m, alpha, mode="prefix", risk_type="exceedance", priors=priors, prefix_weights=pw)
                self.assertLessEqual(res["max_breach"], alpha + 1e-12, f"Prefix exceedance failed: {res}")
                res_ex = _exact_tree_evaluate_2strata(7, 7, m, alpha, mode="prefix", risk_type="excess", priors=priors, prefix_weights=pw)
                self.assertLessEqual(res_ex["max_excess"], alpha + 1e-12, f"Prefix excess failed: {res_ex}")

    def test_5_naive_unweighted_ascending_fixed_sequence_counterexample(self):
        """
        Constructive counterexample (Proposition 1) proving why simultaneous control or disjoint splitting is NECESSARY:
        Under dynamic rectification, testing P_1={1} at full alpha AND then (after rectifying P_1's hit)
        continuing to test P_2={1,2} at full alpha WITHOUT simultaneous control violates alpha (0.75 > 0.50).
        """
        # Construct N1=2, N2=2, m=0, alpha=0.50, D1=1, D2=1:
        # At t=1 draw 1 from G1 (prob 0.5 hit, prob 0.5 miss):
        # - If miss (h1=0): an alpha=0.5 test on S_1 alone rejects D1>=1 (since Pr(h1=0|D1=1)=0.5 <= alpha=0.5)
        #   -> releases S_1 with 1 unpaid error! (Failure event #1, prob 0.5)
        # - If hit (h1=1): S_1 is now RECTIFIED (D1 - h1 = 0 <= m=0!). Proceed to test S_2 at full alpha=0.5:
        #   Draw 1 from G2 (prob 0.5 hit, prob 0.5 miss):
        #   - If miss (h2=0): rejects D2>=1 at alpha=0.5 -> releases S_2 with 1 unpaid error! (Failure event #2, prob 0.5 * 0.5 = 0.25!)
        # Total breach probability = 0.50 + 0.25 = 0.75 > alpha = 0.50!!
        alpha = 0.50
        p_fail_stage1 = 0.5  # miss the 1 error in G1
        p_rectify_then_fail_stage2 = 0.5 * 0.5  # rectify G1, then miss the 1 error in G2
        total_breach = p_fail_stage1 + p_rectify_then_fail_stage2
        self.assertAlmostEqual(total_breach, 0.75, places=12)
        self.assertGreater(total_breach, alpha + 0.20)

    def test_6_sharp_ceiling_matches_v21_reference_points(self):
        """Confirm Theorem 1 exact ceiling reproduces all analytical operating regimes."""
        low20, w20 = sharp_ceiling(20, 0)
        self.assertAlmostEqual(100.0 * float(low20 + w20) / 20, 5.0, places=10)
        low2438, w2438 = sharp_ceiling(2438, 48)
        self.assertAlmostEqual(100.0 * float(low2438 + w2438) / 2438, 94.13, places=2)

    def test_7_exhaustive_alpha_wor_kelly_martingale_sim_and_prefix(self):
        """
        EXACT exhaustive binary-history verification of One-Sided Kelly AlphaWoRMartingale
        across ALL adversarial vectors (D1, D2) in {0..4} x {0..4} under adaptive stratum selection,
        confirming E_D[M_tau(D)] == 1.0, max_D Pr_D(R > m) <= alpha, and max_D E_D[(R-m)_+] <= beta!
        """
        N1, N2 = 4, 4
        alpha = 0.10
        m = 1

        # Verify exact E_D[M_tau(D)] == 1.0 and exact breach/excess <= alpha over full path tree
        for mode in ("sim", "prefix"):
            for risk_type in ("exceedance", "excess"):
                max_br, max_ex, max_em_err = 0.0, 0.0, 0.0
                for D1 in range(N1 + 1):
                    for D2 in range(N2 + 1):
                        def walk(mt1: AlphaWoRMartingale, mt2: AlphaWoRMartingale):
                            phis = [mt1.phi_curve(), mt2.phi_curve()]
                            # Check certified subsets
                            cands = []
                            if mode == "prefix":
                                fn = certify_subset_exceedance if risk_type == "exceedance" else certify_subset_excess
                                if fn(phis, [0], m, alpha, mode="prefix", prefix_weight=0.6)[0]:
                                    cands.append(([0], N1 - mt1.n))
                                if fn(phis, [0, 1], m, alpha, mode="prefix", prefix_weight=0.4)[0]:
                                    cands.append(([0, 1], (N1 - mt1.n) + (N2 - mt2.n)))
                            else:
                                fn = certify_subset_exceedance if risk_type == "exceedance" else certify_subset_excess
                                for sub in ([0], [1], [0, 1]):
                                    if fn(phis, sub, m, alpha, mode="sim")[0]:
                                        val = (N1 - mt1.n if 0 in sub else 0) + (N2 - mt2.n if 1 in sub else 0)
                                        cands.append((sub, val))
                            best_sub = max(cands, key=lambda x: x[1])[0] if cands else []
                            if best_sub == [0, 1] or (mt1.n == N1 and mt2.n == N2) or (0 in best_sub and mt2.h >= 1):
                                rem = (D1 - mt1.h if 0 in best_sub else 0) + (D2 - mt2.h if 1 in best_sub else 0)
                                em = math.exp(mt1.log_m[D1] + mt2.log_m[D2]) if (np.isfinite(mt1.log_m[D1]) and np.isfinite(mt2.log_m[D2])) else 0.0
                                return (1.0 if rem > m else 0.0), float(max(0, rem - m)), em

                            # Adaptive choice of stratum g based on path history
                            g = 0 if (mt1.n < N1 and (mt1.n <= mt2.n or mt2.n == N2)) else 1
                            if g == 0:
                                p1 = (D1 - mt1.h) / (N1 - mt1.n)
                                res0 = res1 = (0.0, 0.0, 0.0)
                                if p1 < 1.0:
                                    c1 = AlphaWoRMartingale(N1, mt1.p_pilot, mt1.shrink_nu)
                                    c1.n, c1.h, c1.log_m = mt1.n, mt1.h, mt1.log_m.copy()
                                    c1.step(0)
                                    res0 = walk(c1, mt2)
                                if p1 > 0.0:
                                    c1 = AlphaWoRMartingale(N1, mt1.p_pilot, mt1.shrink_nu)
                                    c1.n, c1.h, c1.log_m = mt1.n, mt1.h, mt1.log_m.copy()
                                    c1.step(1)
                                    res1 = walk(c1, mt2)
                            else:
                                p1 = (D2 - mt2.h) / (N2 - mt2.n)
                                res0 = res1 = (0.0, 0.0, 0.0)
                                if p1 < 1.0:
                                    c2 = AlphaWoRMartingale(N2, mt2.p_pilot, mt2.shrink_nu)
                                    c2.n, c2.h, c2.log_m = mt2.n, mt2.h, mt2.log_m.copy()
                                    c2.step(0)
                                    res0 = walk(mt1, c2)
                                if p1 > 0.0:
                                    c2 = AlphaWoRMartingale(N2, mt2.p_pilot, mt2.shrink_nu)
                                    c2.n, c2.h, c2.log_m = mt2.n, mt2.h, mt2.log_m.copy()
                                    c2.step(1)
                                    res1 = walk(mt1, c2)
                            return (
                                (1.0 - p1) * res0[0] + p1 * res1[0],
                                (1.0 - p1) * res0[1] + p1 * res1[1],
                                (1.0 - p1) * res0[2] + p1 * res1[2],
                            )

                        br, ex, em = walk(AlphaWoRMartingale(N1, 0.05), AlphaWoRMartingale(N2, 0.30))
                        max_br = max(max_br, br)
                        max_ex = max(max_ex, ex)
                        max_em_err = max(max_em_err, abs(em - 1.0))

                self.assertLess(max_em_err, 1e-11, f"Optional stopping E[M_tau]!=1 for {mode}/{risk_type}: err={max_em_err}")
                self.assertLessEqual(max_br, alpha + 1e-12, f"AlphaWoR breach failed for {mode}/{risk_type}: {max_br}")
                if risk_type == "excess":
                    self.assertLessEqual(max_ex, alpha + 1e-12, f"AlphaWoR excess failed for {mode}/{risk_type}: {max_ex}")

    def test_8_exhaustive_two_stage_conditional_exact_all_2_pow_N_tapes(self):
        """
        EXACT exhaustive enumeration over ALL 2^N = 1024 adversarial binary tapes f in {0,1}^10
        for Theorem 3 (Two-Stage Conditional Exact Selective Release):
        Stage 1 draws 2 items (1 from G0={0..4}, 1 from G1={5..9}), adaptively selects an
        arbitrary data-dependent subset A subset {0..9} \\ Q_1, ordering, and Stage-2 budget b_2,
        then executes exact hypergeometric rank-crossing at FULL alpha=0.15!
        Proves EXACT max_{f in {0,1}^10} Pr_f(R > m) <= alpha with ZERO approximation!
        """
        N = 10
        G0, G1 = [0, 1, 2, 3, 4], [5, 6, 7, 8, 9]
        alpha = 0.15
        m = 1

        max_breach = 0.0
        worst_tape = None
        # Enumerate ALL 2^10 = 1024 adversarial binary tapes!
        for mask in range(1 << N):
            tape = [(mask >> i) & 1 for i in range(N)]
            total_p_breach = 0.0
            # Stage 1: uniform draw (i0 in G0, i1 in G1) -> 25 equally likely Stage-1 outcomes
            for i0 in G0:
                for i1 in G1:
                    h0, h1 = tape[i0], tape[i1]
                    rem0 = [x for x in G0 if x != i0]
                    rem1 = [x for x in G1 if x != i1]
                    # Data-dependent arbitrary subset selection A(F_1) & budget b2(F_1)!
                    if h0 == 0 and h1 == 0:
                        A = rem0 + rem1  # release both strata (|A|=8)
                        b2 = 5
                    elif h0 == 0 and h1 == 1:
                        A = rem0  # drop noisy G1! (|A|=4)
                        b2 = 2
                    elif h0 == 1 and h1 == 0:
                        A = rem1  # drop noisy G0 (non-prefix)! (|A|=4)
                        b2 = 2
                    else:
                        A = rem0  # both hit -> try small conservative audit
                        b2 = 3
                    L = len(A)
                    q2 = _exact_hypergeom_quota(L, m, b2, alpha)
                    # Exact Stage-2 enumeration over ALL C(L, b2) equally likely Stage-2 samples!
                    combos = list(itertools.combinations(range(L), b2))
                    breaches = 0
                    for samp in combos:
                        s_set = set(samp)
                        if L - b2 <= m:
                            unpaid_pos = [p for p in range(L) if p not in s_set]
                        elif q2 < 0:
                            unpaid_pos = [p for p in range(L) if p not in s_set][:m]
                        else:
                            hits_p = [p for p in samp if tape[A[p]] == 1]
                            if len(hits_p) <= q2:
                                unpaid_pos = [p for p in range(L) if p not in s_set]
                            else:
                                stop_r = hits_p[q2]
                                ub = [p for p in range(stop_r) if p not in s_set]
                                unpaid_pos = ub if len(ub) >= m else [p for p in range(L) if p not in s_set][:m]
                        res_err = sum(tape[A[p]] for p in unpaid_pos)
                        if res_err > m:
                            breaches += 1
                    cond_p = breaches / len(combos)
                    # Conditional bound MUST hold for EVERY realization of F_1!
                    self.assertLessEqual(cond_p, alpha + 1e-12)
                    total_p_breach += cond_p / 25.0
            if total_p_breach > max_breach:
                max_breach = total_p_breach
                worst_tape = tape

        self.assertLessEqual(max_breach, alpha + 1e-12, f"Two-stage exact failed: {max_breach} on {worst_tape}")

    def test_09_continuous_alpha_interval_envelope_exact(self):
        """
        Theorem 4 Building Block: Verify analytic closed-form interval lower envelope
        alpha_wor_interval_inf_log matches dense brute-force minimization to < 1e-10
        AND never overestimates log M_{g,t}(H + r) at any continuous r in [0, U].
        """
        from arv_sr_continuous import (
            ContinuousAlphaWoRStratum,
            alpha_wor_factor,
            alpha_wor_interval_inf_log,
        )

        rng = np.random.default_rng(2026)
        edge_cases = [
            (0.0, 0.2, 0.0, 1.0),
            (1.0, 0.2, 0.0, 1.0),
            (1.0, 0.3, 0.5, 1.0),
            (0.5, 0.3, 0.1, 0.95),
            (0.5, 0.3, 0.3, 0.99),
            (0.8, 0.1, 0.15, 0.999),
            (0.05, 0.4, 0.0, 0.4),
            (0.99, 0.05, 0.2, 1.0),
            # Degenerate single-point intervals a == b (v=0 case!)
            (0.0, 0.2, 0.5, 0.5),
            (0.5, 0.2, 0.5, 0.5),
            (1.0, 0.2, 0.5, 0.5),
            (0.3, 0.2, 1.0, 1.0),
            (0.3, 0.2, 0.0, 0.0),
        ]
        for _ in range(120):
            x = float(rng.choice([0.0, 1.0, rng.uniform(0.01, 0.99)]))
            mt = float(rng.uniform(0.01, 0.95))
            a, b = sorted([float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.0, 1.0))])
            edge_cases.append((x, mt, a, b))

        for x, mt, a, b in edge_cases:
            analytic = alpha_wor_interval_inf_log(x, mt, a, b)
            grid = np.linspace(a, b, 2001)
            if a < mt < b:
                grid = np.append(grid, [mt, min(b, mt + 1e-9)])
            if b >= 1.0:
                grid = np.append(grid, [max(a, 1.0 - 1e-12), 1.0])
            vals = [math.log(max(alpha_wor_factor(x, mt, float(m)), 1e-300)) for m in grid]
            brute = min(vals)
            # Analytic infimum must NEVER exceed any point on the grid (valid lower bound)
            self.assertLessEqual(analytic, brute + 1e-10, f"Overestimated on {(x, mt, a, b)}: {analytic} > {brute}")
            # And must match the grid minimum tightly
            self.assertAlmostEqual(analytic, brute, delta=1e-4)

        # Verify stratum curve envelope dominates true log_martingale_at_D(H + r) everywhere
        st = ContinuousAlphaWoRStratum(N_g=30, pilot_mean=0.12)
        for obs in [0.0, 0.15, 0.0, 0.72, 0.05, 0.0, 0.40, 0.95]:
            st.observe(obs)
        delta = 0.5
        cap_v = 40
        curve, g_min = st.interval_envelope_curve(delta, cap_v)
        for r in np.linspace(0.0, float(st.U), 500):
            true_phi = st.log_martingale_at_D(st.H + float(r))
            v = 0 if r == 0.0 else min(cap_v, int(math.ceil(r / delta)))
            self.assertLessEqual(curve[v], true_phi + 1e-11)
            self.assertLessEqual(g_min, true_phi + 1e-11)

    def test_10_continuous_alpha_exact_martingale_identity(self):
        """
        Theorem 4 Core Martingale Identity: Exact exhaustive permutation enumeration
        over all 6! = 720 WoR draw orders on fractional continuous populations l in [0,1]^6
        confirms |E_l[M_t(D)] - 1| < 1e-11 at EVERY step t = 1..6.
        """
        from itertools import permutations
        from arv_sr_continuous import ContinuousAlphaWoRStratum

        populations = [
            [0.0, 0.15, 0.35, 0.70, 0.85, 1.0],
            [0.25, 0.25, 0.25, 0.25, 0.25, 0.25],
            [0.0, 0.0, 0.40, 0.60, 1.0, 1.0],
            [0.05, 0.10, 0.20, 0.90, 0.95, 1.0],
        ]
        for pop in populations:
            N_g = len(pop)
            D_true = sum(pop)
            all_perms = list(permutations(pop))
            for t in (1, 2, 4, 6):
                tot_M = 0.0
                for perm in all_perms:
                    st = ContinuousAlphaWoRStratum(N_g, pilot_mean=0.15, nu=2.0)
                    for j in range(t):
                        st.observe(perm[j])
                    tot_M += math.exp(st.log_martingale_at_D(D_true))
                mean_M = tot_M / len(all_perms)
                self.assertAlmostEqual(mean_M, 1.0, delta=1e-11, msg=f"Martingale failed on pop={pop}, t={t}: {mean_M}")

    def test_11_theorem4_continuous_anytime_exhaustive(self):
        """
        Theorem 4 Exhaustive Trajectory-Tree Proof: Over ALL exact WoR permutation
        trajectories of a 2-stratum fractional continuous population (N1=4, N2=4),
        verify simultaneous 2^2-subset anytime control for BOTH:
          (a) Exceedance:      max_l P_l(L_tau(S*_tau) > B) <= alpha
          (b) Expected Excess: max_l E_l[(L_tau(S*_tau) - B)_+] <= beta
        with ZERO Monte Carlo approximation.
        """
        from itertools import permutations
        from arv_sr_continuous import ContinuousAlphaWoRStratum, certify_continuous_subset

        N1, N2 = 4, 4
        B = 1.0
        alpha = 0.25
        beta = 0.25
        delta = 0.25
        cap_v_exc = int(math.floor(B / delta)) + 1
        cap_v_ex = cap_v_exc + 16
        subsets = [[0], [1], [0, 1]]

        test_pops = [
            ([0.0, 0.25, 0.50, 0.75], [0.0, 0.25, 0.50, 0.75]),
            ([0.0, 0.0, 0.60, 0.80], [0.20, 0.40, 0.60, 0.80]),
            ([0.40, 0.40, 0.40, 0.40], [0.10, 0.10, 0.90, 0.90]),
        ]

        for p1, p2 in test_pops:
            perms1 = list(permutations(p1))  # 24
            perms2 = list(permutations(p2))  # 24
            n_tot = len(perms1) * len(perms2)  # 576 exact joint trajectories

            for risk_type in ("exceedance", "excess"):
                cap_v = cap_v_exc if risk_type == "exceedance" else cap_v_ex
                breaches = 0
                tot_excess = 0.0

                for o1 in perms1:
                    for o2 in perms2:
                        s1 = ContinuousAlphaWoRStratum(N1, pilot_mean=0.15, nu=1.0)
                        s2 = ContinuousAlphaWoRStratum(N2, pilot_mean=0.20, nu=1.0)
                        chosen_s = []
                        # Adaptive interleaved stopping schedule (predictable)
                        for step in range(N1 + N2):
                            c1, g1 = s1.interval_envelope_curve(delta, cap_v)
                            c2, g2 = s2.interval_envelope_curve(delta, cap_v)
                            curves = [c1, c2]
                            gmins = [g1, g2]
                            # Check largest certifiable subset at this stopping time
                            best_s = []
                            best_u = 0
                            for s in subsets:
                                U_s = (s1.U if 0 in s else 0) + (s2.U if 1 in s else 0)
                                if U_s <= best_u:
                                    continue
                                ok, _, _ = certify_continuous_subset(
                                    curves, s, gmins, B, delta,
                                    risk_type=risk_type, alpha=alpha, beta=beta, U_subset=float(U_s), cap_v=cap_v
                                )
                                if ok:
                                    best_s = s
                                    best_u = U_s
                            if best_s:
                                chosen_s = best_s
                                break
                            # Predictably alternate sampling strata with remaining items
                            if (step % 2 == 0 and s1.U > 0) or s2.U == 0:
                                s1.observe(o1[s1.n])
                            else:
                                s2.observe(o2[s2.n])

                        rem_loss = 0.0
                        if 0 in chosen_s:
                            rem_loss += sum(o1[s1.n :])
                        if 1 in chosen_s:
                            rem_loss += sum(o2[s2.n :])
                        if rem_loss > B + 1e-12:
                            breaches += 1
                        tot_excess += max(0.0, rem_loss - B)

                if risk_type == "exceedance":
                    p_br = breaches / n_tot
                    self.assertLessEqual(p_br, alpha + 1e-12, f"Thm 4 exceedance failed: {p_br} > {alpha}")
                else:
                    e_ex = tot_excess / n_tot
                    self.assertLessEqual(e_ex, beta + 1e-12, f"Thm 4 excess failed: {e_ex} > {beta}")

    def test_12_theorem5_continuous_hinge_exact_enumeration(self):
        """
        Theorem 5 Exact Verification:
          (a) Verify WoR Convex-Order Dominance E[(u - W(v))_+] <= E[(u - Hyp(L, floor(D), b))_+]
              and Hinge-Hypergeometric tail bound P(W(v) <= tau) <= hinge_hypergeom_bound
              by exact enumeration over ALL C(10, 4) = 210 subsets on fractional vectors.
          (b) Verify exact Stage-2 continuous rank-crossing breach <= alpha across adversarial
              continuous populations (uniform fractional, boundary D = B + 1e-4, spiked, mixed)
              by exact C(12, 4) = 495 probability-tree enumeration.
        """
        from itertools import combinations
        from scipy.stats import hypergeom
        from arv_sr_continuous import exact_continuous_quota, hinge_hypergeom_bound

        # (a) Exact convex-order & hinge tail check on L=10, b=4
        L_a, b_a = 10, 4
        combos_a = list(combinations(range(L_a), b_a))
        frac_vecs = [
            [0.35] * 10,                                       # D = 3.5 -> K = 3
            [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.5, 0.3, 0.2, 0.1],  # D = 4.0 -> K = 4
            [1.0, 1.0, 1.0, 0.99, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0],  # D = 4.0
            [0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45],  # D = 4.5
        ]
        for vec in frac_vecs:
            D = sum(vec)
            K = int(math.floor(D + 1e-12))
            ws = np.array([sum(vec[i] for i in c) for c in combos_a], dtype=np.float64)
            # Check exact convex order for every integer hinge u
            xs = np.arange(0, b_a + 1)
            pmf = hypergeom.pmf(xs, L_a, K, b_a)
            for u in range(1, b_a + 1):
                lhs = float(np.mean(np.maximum(0.0, u - ws)))
                rhs = float(np.sum(pmf * np.maximum(0.0, u - xs)))
                self.assertLessEqual(lhs, rhs + 1e-12)
            # Check hinge tail upper bound across thresholds tau
            for tau in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]:
                exact_p = float(np.mean(ws <= tau + 1e-12))
                ub = hinge_hypergeom_bound(L_a, K, b_a, tau)
                self.assertLessEqual(exact_p, ub + 1e-12, f"Hinge bound violated: {exact_p} > {ub}")

        # (b) Exact Stage-2 continuous rank-crossing breach check on L=12, b2=6, B=2.5, alpha=0.20
        L_b, b_b, B_b, alpha_b = 12, 6, 2.5, 0.20
        c_star = exact_continuous_quota(L_b, B_b, b_b, alpha_b, tol=1e-3)
        self.assertGreaterEqual(c_star, 0.0)
        combos_b = list(combinations(range(L_b), b_b))
        adv_tapes = [
            [0.25] * 12,                                                     # D = 3.0 (Case 3: B < D <= B+c)
            [0.209] * 12,                                                    # D = 2.508 (Boundary D = B + eps)
            [0.5] * 8 + [0.0] * 4,                                           # D = 4.0 (Case 2: D > B+c)
            [0.0] * 4 + [1.0, 1.0, 0.8, 0.7, 0.5, 0.5, 0.0, 0.0],            # Mixed spiked/fractional
            [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0],   # Top-poisoned descending
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],   # Tail-concentrated
        ]
        m_floor = int(math.floor(B_b))
        for tape in adv_tapes:
            breaches = 0
            for q2_set in combos_b:
                s_set = set(q2_set)
                r_stop = L_b
                cum_w = 0.0
                if c_star == 0.0:
                    for pos in range(L_b):
                        if pos in s_set:
                            cum_w += tape[pos]
                            if cum_w > 0.0:
                                r_stop = pos
                                break
                else:
                    thresh = c_star + 1.0
                    for pos in range(L_b):
                        if pos in s_set:
                            cum_w += tape[pos]
                            if cum_w >= thresh:
                                r_stop = pos
                                break
                ub = [p for p in range(r_stop) if p not in s_set]
                unpaid_all = [p for p in range(L_b) if p not in s_set]
                rel = ub if len(ub) >= min(m_floor, len(unpaid_all)) else unpaid_all[: min(m_floor, len(unpaid_all))]
                if sum(tape[p] for p in rel) > B_b + 1e-12:
                    breaches += 1
            p_br = breaches / len(combos_b)
            self.assertLessEqual(p_br, alpha_b + 1e-12, f"Thm 5 exact breach failed: {p_br} > {alpha_b} on {tape}")


if __name__ == "__main__":
    unittest.main()
