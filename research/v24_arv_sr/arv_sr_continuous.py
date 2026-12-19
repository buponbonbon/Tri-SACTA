"""
research/v24_arv_sr/arv_sr_continuous.py

Continuous-Loss Extension of ARV-SR for Bounded Losses l_i in [0, 1]
(Generative LLM Cascades, Continuous Token-F1 / ROUGE / Judge Discrepancies):

  1. Theorem 4 (ARV-SR-Anytime-Cont):
     Exact Interval-Envelope Continuous-Loss Anytime Selective Release via
     Per-Stratum Continuous ALPHA-WoR Betting Supermartingales and Zero-Discretization-Error
     Min-Plus Dynamic Programming over all 2^K subsets (supporting both exceedance
     P(L_tau > B) <= alpha and continuous expected excess E[(L_tau - B)_+] <= beta).

  2. Theorem 5 (ARV-SR-Exact-Cont):
     Two-Stage Conditional Continuous Selective Release via Without-Replacement
     Convex-Order Extremality and Exact Hinge-Hypergeometric Rank-Crossing Quota
     c*(L, B, b2, alpha) with ZERO union bound over 2^K subsets.

  3. Continuous-Loss Comparators:
     - Binary_Naive_Exact (binarizing l_i > 0 -> Theorem 3)
     - Cont_Uniform_ALPHA (global unstratified continuous ALPHA-WoR, all-or-nothing)
     - Cont_SpertusStark_Global (stratified continuous ALPHA-WoR product SM, all-or-nothing)
     - Cont_LTT_Calib (pilot-calibrated continuous mean-loss fixed-sequence thresholding)
     - ARV_SR_Static_Cont (single-stage b1=0 ablation of Theorem 5)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np
from scipy.stats import hypergeom

from arv_sr import (
    build_pilot_strata,
    run_arv_sr_exact,
)


@dataclass
class ContinuousVerifyResult:
    method: str
    N: int
    B: float
    alpha: float
    audit_calls: int
    escalated_calls: int
    released_calls: int
    saved_calls: int
    saved_calls_pct: float
    saved_cost_pct: float
    residual_loss: float
    breached: bool
    excess: float
    extra: dict


# =============================================================================
# 1. Exact Closed-Form Interval Lower Envelope for Continuous ALPHA-WoR Factors
# =============================================================================

def alpha_wor_factor(x: float, mu_tilde: float, mu: float) -> float:
    """
    Continuous one-sided ALPHA-WoR betting factor f(mu) for x in [0, 1]:
      f(mu) = 1                                         if mu <= mu_tilde or mu >= 1
            = x * (mu_tilde / mu) + (1 - x) * ((1 - mu_tilde) / (1 - mu))  otherwise.
    Exact martingale equality: E[f(mu_true) | F_j] = 1 for ANY population in [0, 1]^N.
    """
    if mu <= mu_tilde or mu >= 1.0:
        return 1.0
    return x * (mu_tilde / mu) + (1.0 - x) * ((1.0 - mu_tilde) / (1.0 - mu))


def alpha_wor_interval_inf_log(
    x: float,
    mu_tilde: float,
    a: float,
    b: float,
) -> float:
    """
    Exact analytic inf_{mu in [a, b]} log f_j(mu) for x in [0, 1], 0 < mu_tilde < 1,
    and 0 <= a <= b <= 1.

    Uses strict convexity of f_j(mu) on (mu_tilde, 1) with unique stationary point:
        mu* = sqrt(x * mu_tilde) / (sqrt(x * mu_tilde) + sqrt((1 - x) * (1 - mu_tilde))).
    Zero discretization error!
    """
    a = max(0.0, min(1.0, a))
    b = max(a, min(1.0, b))
    if b <= mu_tilde:
        return 0.0  # f_j(mu) == 1 identically on [a, b]

    best = math.inf
    if a <= mu_tilde or b >= 1.0:
        best = 1.0  # f_j(mu)=1 on [0, mu_tilde] and at mu=1

    a_open = max(a, mu_tilde)
    if a_open <= b:
        # Left endpoint (covers both non-degenerate intervals and degenerate point a == b!)
        if a_open > mu_tilde and a_open < 1.0:
            v = alpha_wor_factor(x, mu_tilde, a_open)
            if v < best:
                best = v
        else:
            if 1.0 < best:
                best = 1.0

    if a_open < b:
        # Right endpoint
        if b < 1.0:
            v = alpha_wor_factor(x, mu_tilde, b)
            if v < best:
                best = v
        else:
            # Limit as mu -> 1^-: if x == 1, lim = mu_tilde; if x < 1, lim = +inf
            if x >= 1.0 - 1e-15:
                if mu_tilde < best:
                    best = mu_tilde

        # Unique interior stationary point for 0 < x < 1
        if 0.0 < x < 1.0:
            s1 = math.sqrt(x * mu_tilde)
            s2 = math.sqrt((1.0 - x) * (1.0 - mu_tilde))
            denom = s1 + s2
            if denom > 0.0:
                mu_star = s1 / denom
                if a_open < mu_star < b:
                    v = alpha_wor_factor(x, mu_tilde, mu_star)
                    if v < best:
                        best = v

    return math.log(max(best, 1e-300))


def _alpha_wor_interval_inf_log_vec(
    xs: np.ndarray,          # shape (n,)
    mu_tildes: np.ndarray,   # shape (n,)
    a_mat: np.ndarray,       # shape (n, V)
    b_mat: np.ndarray,       # shape (n, V)
) -> np.ndarray:
    """
    Vectorized exact analytic inf_{mu in [a, b]} log f_j(mu) summed over j=0..n-1.
    Returns shape (V,) array of certified lower-envelope log-e-values phi_under(v).
    """
    n, V = a_mat.shape
    if n == 0:
        return np.zeros(V, dtype=np.float64)

    x = xs[:, None]          # (n, 1)
    mt = mu_tildes[:, None]  # (n, 1)
    a = np.clip(a_mat, 0.0, 1.0)
    b = np.maximum(a, np.clip(b_mat, 0.0, 1.0))

    best = np.full((n, V), np.inf, dtype=np.float64)

    # Region where f == 1 is attained: a <= mt or b >= 1
    mask_one = (a <= mt) | (b >= 1.0)
    best = np.where(mask_one, 1.0, best)

    a_open = np.maximum(a, mt)
    has_open = a_open <= b

    # Left endpoint: a_open in (mt, 1) — covers BOTH non-degenerate intervals AND degenerate points a == b!
    m_left = has_open & (a_open > mt) & (a_open < 1.0)
    a_safe = np.where(m_left, a_open, 0.5)
    v_left = x * (mt / a_safe) + (1.0 - x) * ((1.0 - mt) / (1.0 - a_safe))
    best = np.where(m_left, np.minimum(best, v_left), best)
    best = np.where(has_open & (~m_left) & (a_open <= mt), np.minimum(best, 1.0), best)

    # Right endpoint: b < 1 (when strictly wider than a_open)
    m_right = (a_open < b) & (b < 1.0)
    b_safe = np.where(m_right, b, 0.5)
    v_right = x * (mt / b_safe) + (1.0 - x) * ((1.0 - mt) / (1.0 - b_safe))
    best = np.where(m_right, np.minimum(best, v_right), best)

    # Limit mu -> 1^- when b >= 1 and x == 1 (only when open interval reaches 1^-)
    m_lim1 = (a_open < b) & (b >= 1.0) & (x >= 1.0 - 1e-15)
    best = np.where(m_lim1, np.minimum(best, mt), best)

    # Interior stationary point mu* for 0 < x < 1
    s1 = np.sqrt(np.maximum(0.0, x * mt))
    s2 = np.sqrt(np.maximum(0.0, (1.0 - x) * (1.0 - mt)))
    mu_star = s1 / np.maximum(s1 + s2, 1e-300)
    m_star = (a_open < b) & (x > 0.0) & (x < 1.0) & (a_open < mu_star) & (mu_star < b)
    ms_safe = np.where(m_star, mu_star, 0.5)
    v_star = x * (mt / ms_safe) + (1.0 - x) * ((1.0 - mt) / (1.0 - ms_safe))
    best = np.where(m_star, np.minimum(best, v_star), best)

    # Guard completely flat case b <= mt
    best = np.where(b <= mt, 1.0, best)
    return np.sum(np.log(np.maximum(best, 1e-300)), axis=0)


class ContinuousAlphaWoRStratum:
    """
    Per-stratum continuous ALPHA-WoR betting martingale over [0, 1] losses,
    providing BOTH exact point evaluation phi_{g,t}(r) and exact zero-error
    interval lower-envelope curves phi_under_{g,t}(v) on upper-endpoint bins
    I_0 = {0}, I_v = ((v-1)*delta, min(v*delta, U_{g,t})].
    """

    def __init__(self, N_g: int, pilot_mean: float, nu: float = 4.0):
        self.N_g = int(N_g)
        self.pilot_mean = float(np.clip(pilot_mean, 0.002, 0.995))
        self.nu = float(nu)
        self.n = 0
        self.H = 0.0
        self.xs: list[float] = []
        self.mu_tildes: list[float] = []
        self.H_hist: list[float] = []  # H_j BEFORE draw j+1

    @property
    def U(self) -> int:
        return self.N_g - self.n

    def observe(self, x_val: float) -> None:
        x = float(np.clip(x_val, 0.0, 1.0))
        mu_tilde = float(
            np.clip(
                (self.H + 0.25 + self.nu * self.pilot_mean) / (self.n + 0.5 + self.nu),
                0.002,
                0.995,
            )
        )
        self.H_hist.append(self.H)
        self.mu_tildes.append(mu_tilde)
        self.xs.append(x)
        self.H += x
        self.n += 1

    def log_martingale_at_D(self, D: float) -> float:
        """Exact log M_{g,t}(D) for any real hypothetical total loss D in [0, N_g]."""
        if D < self.H - 1e-12 or D > self.H + self.U + 1e-12:
            return math.inf
        if self.n == 0:
            return 0.0
        total = 0.0
        for j in range(self.n):
            mu = (D - self.H_hist[j]) / (self.N_g - j)
            if mu < -1e-12 or mu > 1.0 + 1e-12:
                return math.inf
            mu = max(0.0, min(1.0, mu))
            total += math.log(max(alpha_wor_factor(self.xs[j], self.mu_tildes[j], mu), 1e-300))
        return total

    def interval_envelope_curve(self, delta: float, cap_v: int) -> tuple[np.ndarray, float]:
        """
        Compute certified lower-envelope curve phi_under(v) for v = 0..min(V_g, cap_v),
        plus the global infimum min_{v=0..V_g} phi_under(v) (used for out-of-subset drag).

        Every real r in [0, U] falls into I_v = ((v-1)*delta, min(v*delta, U)] with r <= v*delta
        (and r = 0 in I_0 = {0}), and phi_{g,t}(r) >= phi_under(v) EXACTLY.
        """
        U = self.U
        V_full = int(math.ceil(U / delta)) if U > 0 else 0
        if self.n == 0:
            V_cap = min(V_full, cap_v)
            return np.zeros(V_cap + 1, dtype=np.float64), 0.0

        # Evaluate all bins up to min(V_full, max(cap_v, 1)) plus a coarse tail check if needed
        # Actually V_full <= U/delta; for drag min we want min over ALL v in 0..V_full.
        # Compute full curve up to V_full when V_full <= 400; else compress tail above cap_v into 1 bin [cap_v*delta, U]!
        if V_full <= max(cap_v + 1, 320):
            vs = np.arange(V_full + 1, dtype=np.float64)
            r_lo = np.where(vs == 0, 0.0, (vs - 1.0) * delta)
            r_hi = np.where(vs == 0, 0.0, np.minimum(vs * delta, float(U)))
            has_extra_tail = False
        else:
            vs = np.arange(cap_v + 1, dtype=np.float64)
            r_lo = np.where(vs == 0, 0.0, (vs - 1.0) * delta)
            r_hi = np.where(vs == 0, 0.0, np.minimum(vs * delta, float(U)))
            # Append one exact tail interval covering [cap_v*delta, U]
            r_lo = np.append(r_lo, cap_v * delta)
            r_hi = np.append(r_hi, float(U))
            has_extra_tail = True

        xs_arr = np.asarray(self.xs, dtype=np.float64)
        mt_arr = np.asarray(self.mu_tildes, dtype=np.float64)
        h_diff = (self.H - np.asarray(self.H_hist, dtype=np.float64))[:, None]  # (n, 1)
        denom = (self.N_g - np.arange(self.n, dtype=np.float64))[:, None]       # (n, 1)

        a_mat = (h_diff + r_lo[None, :]) / denom
        b_mat = (h_diff + r_hi[None, :]) / denom

        full_curve = _alpha_wor_interval_inf_log_vec(xs_arr, mt_arr, a_mat, b_mat)
        global_min = float(np.min(full_curve))

        if has_extra_tail:
            # Cap bin cap_v must also cover >= cap_v, so take min(bin[cap_v], tail_bin)
            curve = full_curve[: cap_v + 1].copy()
            curve[cap_v] = min(curve[cap_v], float(full_curve[-1]))
        else:
            V_cap = min(V_full, cap_v)
            curve = full_curve[: V_cap + 1].copy()
            if V_full > V_cap:
                curve[V_cap] = float(np.min(full_curve[V_cap:]))

        return curve, global_min


# =============================================================================
# 2. Theorem 4: Exact Continuous Min-Plus DP Certifier & ARV-SR-Anytime-Cont
# =============================================================================

def min_plus_dp_continuous(
    curves: list[np.ndarray],
    subset_indices: list[int],
    global_mins: list[float],
    cap_v: int,
) -> np.ndarray:
    """
    Exact O(|S| * cap_v^2) vectorized min-plus DP computing certified lower bounds
        E_under(S; k) for k = 0..cap_v
    where E_under(S; k) <= inf_{sum_{g in S} r_g >= k*delta} sum phi_g(r_g) + out-of-subset drag.
    """
    in_set = set(subset_indices)
    drag = sum(global_mins[g] for g in range(len(curves)) if g not in in_set)

    dp = np.full(cap_v + 1, np.inf, dtype=np.float64)
    dp[0] = drag
    idx = np.arange(cap_v + 1)

    for g in subset_indices:
        c = curves[g]
        # Pad or compress c to length cap_v + 1 (entries >= cap_v fold into c_pad[cap_v])
        if len(c) <= cap_v + 1:
            c_pad = np.full(cap_v + 1, np.inf, dtype=np.float64)
            c_pad[: len(c)] = c
        else:
            c_pad = c[: cap_v + 1].copy()
            c_pad[cap_v] = float(np.min(c[cap_v:]))

        # Suffix min of c_pad for overflow sums (v_prev + v_cur >= cap_v)
        c_suf = np.minimum.accumulate(c_pad[::-1])[::-1]

        # Vectorized min-plus convolution:
        # For k < cap_v: min_{0 <= j <= k} (dp[j] + c_pad[k - j])
        # Build (cap_v+1, cap_v+1) matrix where mat[j, k] = dp[j] + c_pad[k - j] for k >= j, else inf
        diff = idx[None, :] - idx[:, None]  # diff[j, k] = k - j
        valid = diff >= 0
        safe_diff = np.where(valid, diff, 0)
        mat = np.where(valid, dp[:, None] + c_pad[safe_diff], np.inf)
        new_dp = np.min(mat, axis=0)

        # For k == cap_v: also fold all sums j + v >= cap_v -> min_j (dp[j] + c_suf[cap_v - j])
        overflow = float(np.min(dp + c_suf[cap_v - idx]))
        if overflow < new_dp[cap_v]:
            new_dp[cap_v] = overflow
        dp = new_dp

    # Convert to suffix minima: E_under(S; k) = min_{v >= k} dp[v]
    return np.minimum.accumulate(dp[::-1])[::-1]


def certify_continuous_subset(
    curves: list[np.ndarray],
    subset_indices: list[int],
    global_mins: list[float],
    B: float,
    delta: float,
    risk_type: str = "exceedance",
    alpha: float = 0.05,
    beta: float = 0.05,
    U_subset: float = 0.0,
    cap_v: int = 0,
) -> tuple[bool, float, np.ndarray]:
    """
    Exact Theorem 4 certification check for subset S:
      - risk_type == 'exceedance': certifies P(L_tau(S) > B) <= alpha
        iff E_under(S; k_exc) >= log(1/alpha), where k_exc = floor(B/delta) + 1.
      - risk_type == 'excess': certifies E[(L_tau(S) - B)_+] <= beta
        iff B_hat^(delta)(S; cap_v) <= beta.
    """
    k0 = int(math.floor(B / delta))
    k_exc = k0 + 1
    if U_subset <= B + 1e-12:
        return True, 0.0, np.full(cap_v + 1, np.inf)

    e_prof = min_plus_dp_continuous(curves, subset_indices, global_mins, cap_v)

    if risk_type == "exceedance":
        if k_exc > cap_v:
            # Should never happen when cap_v >= k_exc
            val = float(e_prof[cap_v])
        else:
            val = float(e_prof[k_exc])
        bound = math.exp(-val) if math.isfinite(val) else 0.0
        return (bound <= alpha + 1e-12), bound, e_prof

    # Continuous expected excess: psi(x) = max(0, x - B)
    V_max = int(math.ceil(U_subset / delta))
    psi = lambda x: max(0.0, x - B)
    b_hat = 0.0
    upper_k = min(cap_v, V_max)
    for k in range(k_exc, upper_k):
        dpsi = psi(k * delta) - psi((k - 1) * delta)
        if dpsi > 0.0:
            ev = float(e_prof[k])
            if math.isfinite(ev):
                b_hat += dpsi * math.exp(-ev)
    if V_max >= cap_v:
        tail_dpsi = psi(V_max * delta) - psi((cap_v - 1) * delta)
        if tail_dpsi > 0.0:
            ev_c = float(e_prof[cap_v])
            if math.isfinite(ev_c):
                b_hat += tail_dpsi * math.exp(-ev_c)
    return (b_hat <= beta + 1e-12), b_hat, e_prof


def run_arv_sr_anytime_continuous(
    losses: np.ndarray,
    stratum_ids: np.ndarray,
    pilot_means: np.ndarray,
    B: float,
    alpha: float = 0.05,
    risk_type: str = "exceedance",
    beta: float = 0.05,
    delta: Optional[float] = None,
    weights: Optional[np.ndarray] = None,
    eval_weights: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
    batch_step: Optional[int] = None,
) -> ContinuousVerifyResult:
    """
    Theorem 4: ARV-SR-Anytime-Cont — Exact Interval-Envelope Continuous-Loss
    3-Action Anytime Verification Controller over all 2^K subsets.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    losses = np.asarray(losses, dtype=np.float64)
    N = len(losses)
    w = np.ones(N, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_eval = w if eval_weights is None else np.asarray(eval_weights, dtype=np.float64)
    K = len(pilot_means)
    eps = B / max(1, N)

    if delta is None:
        # Adaptive grid keeping k_exc <= 64 for millisecond DP speed while maintaining sharpness
        if B <= 20.0:
            delta = 0.5
        elif B <= 60.0:
            delta = 1.0
        else:
            delta = max(1.0, round(B / 60.0, 2))
    k_exc = int(math.floor(B / delta)) + 1
    cap_v = k_exc if risk_type == "exceedance" else (k_exc + 48)
    bstep = max(1, N // 120) if batch_step is None else max(1, int(batch_step))

    # Permute items within each stratum (WoR stream)
    stratum_orders: list[np.ndarray] = []
    strata: list[ContinuousAlphaWoRStratum] = []
    for g in range(K):
        idx = np.where(stratum_ids == g)[0]
        perm = rng.permutation(idx)
        stratum_orders.append(perm)
        strata.append(ContinuousAlphaWoRStratum(len(idx), float(pilot_means[g])))

    # Immediately escalate extreme-noise strata (except top stratum 0) with n_g = 0 (zero drag!)
    active = [True] * K
    for g in range(1, K):
        if pilot_means[g] > max(0.35, 6.0 * eps):
            active[g] = False
    if not any(active):
        active[0] = True

    certified_subset: list[int] = []
    best_certified_val = -1.0

    # Precompute all nonempty subsets if K <= 8
    all_subsets: list[list[int]] = []
    if K <= 8:
        for mask in range(1, 1 << K):
            all_subsets.append([g for g in range(K) if (mask >> g) & 1])

    while True:
        # Compute exact interval lower-envelope curves for all strata
        curves = []
        gmins = []
        rem_w = np.zeros(K, dtype=np.float64)
        for g in range(K):
            c, gm = strata[g].interval_envelope_curve(delta, cap_v)
            curves.append(c)
            gmins.append(gm)
            u_idx = stratum_orders[g][strata[g].n :]
            rem_w[g] = float(np.sum(w[u_idx])) if len(u_idx) > 0 else 0.0

        # Candidate subsets: skip any subset containing an unsampled stratum with U_g > B
        # (an unsampled stratum has phi_g == 0 everywhere, so it can NEVER pass e_prof >= log(1/alpha) if U_g > B!)
        act_list = [g for g in range(K) if active[g] and strata[g].U > 0]
        certifiable_g = {g for g in range(K) if strata[g].U > 0 and (strata[g].n > 0 or strata[g].U <= B)}
        if K <= 8:
            cands = [s for s in all_subsets if all(g in certifiable_g for g in s)]
            cands.sort(key=lambda s: sum(rem_w[g] for g in s), reverse=True)
        else:
            # Greedy order by empirical risk-per-unit-cost
            est_rates = []
            for g in range(K):
                st = strata[g]
                mu_hat = (st.H + 2.0 * st.pilot_mean) / (st.n + 2.0)
                w_bar = rem_w[g] / max(1, st.U)
                est_rates.append((mu_hat / max(w_bar, 1e-9), g))
            est_rates.sort()
            ordered = [g for _, g in est_rates if strata[g].U > 0]
            cands = [ordered[:r] for r in range(len(ordered), 0, -1)]

        found_s: list[int] = []
        for s in cands:
            U_s = float(sum(strata[g].U for g in s))
            ok, _, _ = certify_continuous_subset(
                curves, s, gmins, B, delta, risk_type=risk_type, alpha=alpha, beta=beta, U_subset=U_s, cap_v=cap_v
            )
            if ok:
                found_s = s
                break

        # Theorem 4 requires certification AT the exact stopping time tau (never carry over stale t_1 < tau!)
        certified_subset = found_s

        # Stop if all active strata are certified at current time t (or exhausted)
        if not act_list or set(act_list).issubset(set(certified_subset)):
            break

        # Prune any active stratum (retaining at least one) whose empirical Wilson/Hoeffding LCB is hopeless
        if len(act_list) > 1:
            for g in list(act_list):
                if len(act_list) <= 1:
                    break
                st = strata[g]
                if st.n >= max(12, int(0.02 * st.N_g)):
                    p_hat = st.H / st.n
                    se = math.sqrt(max(p_hat * (1.0 - p_hat), 0.01) / st.n)
                    lcb = p_hat - 1.96 * se
                    if lcb * st.U > 1.25 * B and g not in certified_subset:
                        active[g] = False
                        act_list.remove(g)

        if not act_list or set(act_list).issubset(set(certified_subset)):
            break

        # Choose next stratum to sample: highest remaining cost-weighted marginal evidence potential
        best_g = act_list[0]
        best_score = -1.0
        for g in act_list:
            if g in certified_subset and len(act_list) > len(certified_subset):
                continue
            st = strata[g]
            mu_hat = (st.H + 1.0 * st.pilot_mean) / (st.n + 1.0)
            w_bar = rem_w[g] / max(1, st.U)
            # Prioritize strata with low observed loss and large unqueried weight
            sc = (rem_w[g] / max(w_bar, 1e-9)) / (mu_hat + 0.02)
            if sc > best_score:
                best_score = sc
                best_g = g

        # Draw mini-batch WoR from best_g
        st = strata[best_g]
        step = min(bstep, st.U)
        for _ in range(step):
            item_idx = stratum_orders[best_g][st.n]
            st.observe(float(losses[item_idx]))

        if sum(strata[g].U for g in range(K) if active[g]) == 0:
            break

    # Finalize certified release set
    # Always re-verify certified_subset at final state (or fallback to empty if none)
    audit_mask = np.zeros(N, dtype=bool)
    release_mask = np.zeros(N, dtype=bool)
    for g in range(K):
        st = strata[g]
        if st.n > 0:
            audit_mask[stratum_orders[g][: st.n]] = True
        if g in certified_subset and st.U > 0:
            release_mask[stratum_orders[g][st.n :]] = True

    audit_calls = int(np.sum(audit_mask))
    released_calls = int(np.sum(release_mask))
    escalated_calls = N - audit_calls - released_calls
    residual_loss = float(np.sum(losses[release_mask]))
    breached = residual_loss > B + 1e-12
    excess = max(0.0, residual_loss - B)
    tot_w = float(np.sum(w_eval))
    saved_cost_pct = 100.0 * float(np.sum(w_eval[release_mask])) / tot_w if tot_w > 0 else 0.0

    return ContinuousVerifyResult(
        method="ARV_SR_Anytime_Cont",
        N=N,
        B=B,
        alpha=alpha,
        audit_calls=audit_calls,
        escalated_calls=escalated_calls,
        released_calls=released_calls,
        saved_calls=released_calls,
        saved_calls_pct=100.0 * released_calls / max(1, N),
        saved_cost_pct=saved_cost_pct,
        residual_loss=residual_loss,
        breached=breached,
        excess=excess,
        extra={"delta": delta, "certified_strata": certified_subset, "risk_type": risk_type},
    )


# =============================================================================
# 3. Theorem 5: Exact Hinge-Hypergeometric Continuous Rank-Crossing (ARV-SR-Exact-Cont)
# =============================================================================

@lru_cache(maxsize=65536)
def _hyp_pmf_cached(L: int, K: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    lo = max(0, b - (L - K))
    hi = min(b, K)
    xs = np.arange(lo, hi + 1, dtype=np.float64)
    pmf = hypergeom.pmf(xs, L, K, b)
    return xs, pmf


def hinge_hypergeom_bound(L: int, K: int, b: int, tau: float) -> float:
    """
    Exact WoR Convex-Order Hinge Bound:
        sup_{v in [0,1]^L, sum v_i >= K} P(sum_{i in Q} v_i <= tau)
        <= inf_{u > tau} E[(u - Hyp(L, K, b))_+] / (u - tau).
    Because E[(u - X)_+] is piecewise-linear with integer knots, the infimum over
    u in (tau, inf) is ALWAYS attained at an integer knot u in {floor(tau)+1, ..., min(b, K)}.
    """
    if K <= 0:
        return 1.0 if tau >= 0.0 else 0.0
    if K >= L:
        return 0.0 if b > tau else 1.0
    if tau < 0.0:
        return 0.0
    if b == 0:
        return 1.0
    if tau >= b:
        return 1.0

    xs, pmf = _hyp_pmf_cached(L, K, b)
    # If support minimum > tau, probability is identically 0
    if xs[0] > tau:
        return 0.0

    u_start = int(math.floor(tau)) + 1
    u_end = int(xs[-1])
    if u_start > u_end:
        return 1.0

    # Vectorized over integer knots u in [u_start, u_end]
    us = np.arange(u_start, u_end + 1, dtype=np.float64)
    # E[(u - X)_+] for each u
    hinge = np.maximum(0.0, us[:, None] - xs[None, :]) @ pmf
    vals = hinge / (us - tau)
    return float(min(1.0, float(np.min(vals))))


def is_valid_continuous_quota(L: int, B: float, b: int, alpha: float, c: float) -> bool:
    """
    Exact Theorem 5 validity check for Stage-2 continuous rank-crossing threshold c >= 0:
      - If c == 0 (stop on first W(r) > 0): requires P(Hyp(L, floor(B)+1, b) == 0) <= alpha.
      - If c > 0 (stop on first W(r) >= c + 1): requires
          Case 2 (D_T > B + c):   hinge_hyp(L, floor(B + c), b, c + 1) <= alpha
          Case 3 (B < D_A <= B+c): for all k in [floor(B), floor(B + c)],
                                   hinge_hyp(L, k, b, min(c, k + 1 - B)) <= alpha.
    """
    if b <= 0 or L <= 0:
        return False
    if L - b <= math.floor(B):
        return True
    if c == 0.0:
        K0 = min(L, int(math.floor(B)) + 1)
        return float(hypergeom.pmf(0, L, K0, b)) <= alpha + 1e-12

    K_hi = min(L, int(math.floor(B + c)))
    if hinge_hypergeom_bound(L, K_hi, b, c + 1.0) > alpha:
        return False

    k_lo = int(math.floor(B))
    for k in range(k_lo, K_hi + 1):
        t_max = min(c, (k + 1.0) - B)
        if t_max > 1e-12:
            if hinge_hypergeom_bound(L, k, b, t_max) > alpha:
                return False
    return True


@lru_cache(maxsize=65536)
def exact_continuous_quota(L: int, B: float, b: int, alpha: float, tol: float = 0.02) -> float:
    """
    Compute maximal valid continuous rank-crossing quota c*(L, B, b, alpha) >= 0
    (returns -1.0 if even c=0 is infeasible).
    """
    if b <= 0 or L <= 0 or L - b <= math.floor(B):
        return float(b) if L - b <= math.floor(B) else -1.0
    if not is_valid_continuous_quota(L, B, b, alpha, 0.0):
        return -1.0

    # Fast check if c > 0 is feasible (at least tiny positive c)
    # Note: c -> 0+ jumps tau from 0 to 1, so check c = 1e-4 first!
    if not is_valid_continuous_quota(L, B, b, alpha, 1e-4):
        return 0.0

    lo, hi = 1e-4, float(b)
    # Exponential upper bracket
    step = 1.0
    while step < hi and is_valid_continuous_quota(L, B, b, alpha, step):
        lo = step
        step *= 2.0
    hi = min(hi, step)

    for _ in range(18):
        if hi - lo <= tol:
            break
        mid = 0.5 * (lo + hi)
        if is_valid_continuous_quota(L, B, b, alpha, mid):
            lo = mid
        else:
            hi = mid
    return lo


def _stage1_expected_saved_cost_cont(
    item_means: np.ndarray,
    item_weights: np.ndarray,
    B: float,
    b2: int,
    alpha: float,
) -> tuple[float, float]:
    """
    Analytic F_1-measurable expected Stage-2 saved cost for continuous losses.
    Uses gamma/normal survival approximation for continuous cumulative sampled loss
    crossing threshold (c* + 1) (or > 0 if c* == 0). Validity of Theorem 5 is
    100% invariant to this heuristic planner!
    """
    L = len(item_means)
    m_floor = int(math.floor(B))
    if L == 0:
        return 0.0, -1.0
    if L - b2 <= m_floor:
        return float((1.0 - b2 / L) * np.sum(item_weights)), float(b2)

    c_star = exact_continuous_quota(L, B, b2, alpha)
    fallback_k = min(m_floor, max(0, L - b2))
    fallback_w = float(np.sum(item_weights[:fallback_k])) if fallback_k > 0 else 0.0
    if c_star < 0.0:
        return fallback_w, -1.0

    rs = b2 / L
    # Cumulative expected sampled loss along pi_A
    lam_cum = rs * np.cumsum(item_means)
    if c_star == 0.0:
        # Survival prob that no sampled item before rank j has positive loss
        # Approximate P(positive) ~ min(1, 2 * mean) for continuous losses
        p_pos = np.minimum(1.0, 2.0 * item_means)
        surv = np.exp(-rs * np.cumsum(p_pos))
    else:
        thresh = c_star + 1.0
        # Smooth Poisson-like survival on scaled continuous sum (variance proxy <= mean)
        # P(Sum < thresh) via regularized upper incomplete gamma / normal approx
        # Using simple normal approximation with variance ~ 0.6 * lam_cum (conservative for l in [0,1])
        sd = np.sqrt(np.maximum(0.6 * lam_cum, 1e-6))
        z = (thresh - lam_cum) / sd
        # Fast logistic approximation to standard normal CDF
        surv = 1.0 / (1.0 + np.exp(-1.702 * np.clip(z, -20.0, 20.0)))

    exp_w = float(np.sum((1.0 - rs) * item_weights * surv))
    return max(exp_w, fallback_w), c_star


def run_arv_sr_exact_continuous(
    target_scores: np.ndarray,
    target_losses: np.ndarray,
    pilot_scores: np.ndarray,
    pilot_losses: np.ndarray,
    B: float,
    alpha: float = 0.05,
    max_strata: int = 8,
    weights: Optional[np.ndarray] = None,
    eval_weights: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
    static_mode: bool = False,
) -> ContinuousVerifyResult:
    """
    Theorem 5: ARV-SR-Exact-Cont (or its single-stage static_mode=True ablation ARV-SR-Static-Cont).
    Strictly honors sup_{l in [0,1]^N} P_l(L(U) > B) <= alpha with ZERO 2^K union bound.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    t_scores = np.asarray(target_scores, dtype=np.float64)
    t_losses = np.clip(np.asarray(target_losses, dtype=np.float64), 0.0, 1.0)
    p_scores = np.asarray(pilot_scores, dtype=np.float64)
    p_losses = np.clip(np.asarray(pilot_losses, dtype=np.float64), 0.0, 1.0)
    N = len(t_losses)
    w = np.ones(N, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_eval = w if eval_weights is None else np.asarray(eval_weights, dtype=np.float64)
    m_floor = int(math.floor(B))

    # Stratify purely from observable scores
    K = max(2, min(max_strata, 6 if N <= 2500 else 8, max(2, N // 50)))
    # Quantile edges on target observable scores (high confidence = stratum 0)
    qs = np.linspace(1.0, 0.0, K + 1)
    edges = np.quantile(t_scores, qs)
    stratum_ids = np.zeros(N, dtype=np.int32)
    for g in range(K):
        hi_e = edges[g]
        lo_e = edges[g + 1]
        if g == K - 1:
            mask = (t_scores <= hi_e) & (t_scores >= lo_e - 1e-12)
        else:
            mask = (t_scores <= hi_e) & (t_scores > lo_e)
        stratum_ids[mask] = g

    # Pilot mean loss per stratum (strictly from pilot!)
    p_global = float(np.mean(p_losses)) if len(p_losses) > 0 else 0.05
    pilot_means = np.full(K, p_global, dtype=np.float64)
    for g in range(K):
        hi_e = edges[g]
        lo_e = edges[g + 1]
        if g == K - 1:
            pm = (p_scores <= hi_e) & (p_scores >= lo_e - 1e-12)
        else:
            pm = (p_scores <= hi_e) & (p_scores > lo_e)
        if np.sum(pm) >= 5:
            pilot_means[g] = float(np.mean(p_losses[pm]))

    # Stage 1: Stratified WoR Scout (skipped if static_mode=True)
    scout_mask = np.zeros(N, dtype=bool)
    est_means = pilot_means.copy()

    if not static_mode:
        b1_raw = min(max(8 * K, int(round(0.035 * N))), max(2 * K, int(0.06 * N)), 140)
        for g in range(K):
            idx_g = np.where(stratum_ids == g)[0]
            if len(idx_g) == 0:
                continue
            n1_g = min(max(2, b1_raw // K), max(1, len(idx_g) // 3))
            chosen = rng.choice(idx_g, size=n1_g, replace=False)
            scout_mask[chosen] = True
            h1_g = float(np.sum(t_losses[chosen]))
            est_means[g] = (h1_g + 1.5 * pilot_means[g]) / (n1_g + 1.5)

    # F_1-measurable candidate subsets A subset [N] \ Q_1 and budgets b2
    rem_all = np.where(~scout_mask)[0]
    strata_rem = [np.where((~scout_mask) & (stratum_ids == g))[0] for g in range(K)]

    # Order strata by est_mean / mean_weight and by score order
    mean_w_g = [float(np.mean(w[idx])) if len(idx) > 0 else 1.0 for idx in strata_rem]
    order_risk_cost = sorted([g for g in range(K) if len(strata_rem[g]) > 0], key=lambda g: est_means[g] / max(mean_w_g[g], 1e-9))
    order_score = [g for g in range(K) if len(strata_rem[g]) > 0]

    cand_group_lists = []
    seen_sets = set()
    for ord_list in (order_risk_cost, order_score):
        for r in range(1, len(ord_list) + 1):
            key = frozenset(ord_list[:r])
            if key not in seen_sets:
                seen_sets.add(key)
                cand_group_lists.append(ord_list[:r])

    best_score_val = -1.0
    best_pi_A = np.array([], dtype=np.int64)
    best_b2 = 0
    best_c = -1.0

    frac_grid = (0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20, 0.25, 0.32, 0.40)

    for glist in cand_group_lists:
        # Build ordered tape pi_A: groups in glist order, items within group sorted ascending by (1 - s_i) / w_i
        pi_parts = []
        mean_parts = []
        for g in glist:
            idx_g = strata_rem[g]
            if len(idx_g) == 0:
                continue
            key_i = (1.0 - t_scores[idx_g]) / np.maximum(w[idx_g], 1e-9)
            sort_i = idx_g[np.argsort(key_i, kind="mergesort")]
            pi_parts.append(sort_i)
            mean_parts.append(np.full(len(sort_i), est_means[g], dtype=np.float64))
        if not pi_parts:
            continue
        pi_A = np.concatenate(pi_parts)
        means_A = np.concatenate(mean_parts)
        weights_A = w[pi_A]
        L = len(pi_A)

        # Candidate Stage-2 budgets
        b2_cands = set()
        for fr in frac_grid:
            b_cand = int(round(fr * L))
            if 1 <= b_cand < L:
                b2_cands.add(b_cand)
        if m_floor + 1 < L:
            b2_zero = int(math.ceil(L * (1.0 - alpha ** (1.0 / (m_floor + 1.0)))))
            if 1 <= b2_zero < L:
                b2_cands.add(b2_zero)
            b2_13 = int(round(1.3 * b2_zero))
            if 1 <= b2_13 < L:
                b2_cands.add(b2_13)

        for b2 in sorted(b2_cands):
            val, c_val = _stage1_expected_saved_cost_cont(means_A, weights_A, B, b2, alpha)
            if val > best_score_val:
                best_score_val = val
                best_pi_A = pi_A
                best_b2 = b2
                best_c = c_val

    # Stage 2: Fresh uniform WoR sample Q_2 subset A of size b2
    L = len(best_pi_A)
    q2_mask_global = np.zeros(N, dtype=bool)
    release_mask = np.zeros(N, dtype=bool)

    if L > 0 and best_b2 > 0:
        q2_pos = rng.choice(L, size=best_b2, replace=False)
        q2_in_A = np.zeros(L, dtype=bool)
        q2_in_A[q2_pos] = True
        q2_mask_global[best_pi_A[q2_in_A]] = True

        # Exact Stage-2 threshold check
        c_star = exact_continuous_quota(L, B, best_b2, alpha)
        if L - best_b2 <= m_floor:
            release_pos = np.where(~q2_in_A)[0]
        elif c_star < 0.0:
            unpaid_pos = np.where(~q2_in_A)[0]
            release_pos = unpaid_pos[: min(m_floor, len(unpaid_pos))]
        else:
            # Walk along pi_A accumulating sampled continuous losses
            r_stop = L
            cum_w = 0.0
            if c_star == 0.0:
                for pos in range(L):
                    if q2_in_A[pos]:
                        cum_w += float(t_losses[best_pi_A[pos]])
                        if cum_w > 0.0:
                            r_stop = pos
                            break
            else:
                thresh = c_star + 1.0
                for pos in range(L):
                    if q2_in_A[pos]:
                        cum_w += float(t_losses[best_pi_A[pos]])
                        if cum_w >= thresh:
                            r_stop = pos
                            break
            unpaid_before = np.where((~q2_in_A) & (np.arange(L) < r_stop))[0]
            unpaid_all = np.where(~q2_in_A)[0]
            if len(unpaid_before) < min(m_floor, len(unpaid_all)):
                release_pos = unpaid_all[: min(m_floor, len(unpaid_all))]
            else:
                release_pos = unpaid_before
        release_mask[best_pi_A[release_pos]] = True

    audit_mask = scout_mask | q2_mask_global
    audit_calls = int(np.sum(audit_mask))
    released_calls = int(np.sum(release_mask))
    escalated_calls = N - audit_calls - released_calls
    residual_loss = float(np.sum(t_losses[release_mask]))
    breached = residual_loss > B + 1e-12
    excess = max(0.0, residual_loss - B)
    tot_w = float(np.sum(w_eval))
    saved_cost_pct = 100.0 * float(np.sum(w_eval[release_mask])) / tot_w if tot_w > 0 else 0.0

    return ContinuousVerifyResult(
        method="ARV_SR_Static_Cont" if static_mode else "ARV_SR_Exact_Cont",
        N=N,
        B=B,
        alpha=alpha,
        audit_calls=audit_calls,
        escalated_calls=escalated_calls,
        released_calls=released_calls,
        saved_calls=released_calls,
        saved_calls_pct=100.0 * released_calls / max(1, N),
        saved_cost_pct=saved_cost_pct,
        residual_loss=residual_loss,
        breached=breached,
        excess=excess,
        extra={"L": L, "b2": best_b2, "c_star": round(best_c, 3), "scout_calls": int(np.sum(scout_mask))},
    )


# =============================================================================
# 4. Continuous-Loss Baselines (Apples-to-Apples Comparators)
# =============================================================================

def run_cont_uniform_alpha(
    losses: np.ndarray,
    pilot_mean: float,
    B: float,
    alpha: float = 0.05,
    weights: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
    batch_step: Optional[int] = None,
) -> ContinuousVerifyResult:
    """Global unstratified continuous ALPHA-WoR all-or-nothing audit."""
    if rng is None:
        rng = np.random.default_rng(0)
    losses = np.clip(np.asarray(losses, dtype=np.float64), 0.0, 1.0)
    N = len(losses)
    w = np.ones(N, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    bstep = max(1, N // 120) if batch_step is None else max(1, int(batch_step))
    perm = rng.permutation(N)
    st = ContinuousAlphaWoRStratum(N, pilot_mean)
    delta = 0.5 if B <= 20.0 else (1.0 if B <= 60.0 else max(1.0, round(B / 60.0, 2)))
    k_exc = int(math.floor(B / delta)) + 1
    log_thresh = math.log(1.0 / alpha)

    released_mask = np.zeros(N, dtype=bool)
    while st.U > 0:
        if st.U <= B + 1e-12:
            released_mask[perm[st.n :]] = True
            break
        curve, _ = st.interval_envelope_curve(delta, k_exc)
        # Suffix min from k_exc onwards (already folded into curve[k_exc] when cap_v=k_exc)
        e_val = float(curve[k_exc]) if len(curve) > k_exc else math.inf
        if e_val >= log_thresh - 1e-12:
            released_mask[perm[st.n :]] = True
            break
        step = min(bstep, st.U)
        for _ in range(step):
            st.observe(float(losses[perm[st.n]]))

    audit_calls = st.n
    released_calls = int(np.sum(released_mask))
    residual_loss = float(np.sum(losses[released_mask]))
    tot_w = float(np.sum(w))
    return ContinuousVerifyResult(
        method="Cont_Uniform_ALPHA",
        N=N,
        B=B,
        alpha=alpha,
        audit_calls=audit_calls,
        escalated_calls=N - audit_calls - released_calls,
        released_calls=released_calls,
        saved_calls=released_calls,
        saved_calls_pct=100.0 * released_calls / max(1, N),
        saved_cost_pct=100.0 * float(np.sum(w[released_mask])) / tot_w if tot_w > 0 else 0.0,
        residual_loss=residual_loss,
        breached=residual_loss > B + 1e-12,
        excess=max(0.0, residual_loss - B),
        extra={},
    )


def run_cont_spertus_stark_global(
    losses: np.ndarray,
    stratum_ids: np.ndarray,
    pilot_means: np.ndarray,
    B: float,
    alpha: float = 0.05,
    weights: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
    batch_step: Optional[int] = None,
) -> ContinuousVerifyResult:
    """
    Stratified continuous ALPHA-WoR product supermartingale with ALL-OR-NOTHING global release.
    Exact apples-to-apples comparator for Theorem 4 (isolating selective release!).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    losses = np.clip(np.asarray(losses, dtype=np.float64), 0.0, 1.0)
    N = len(losses)
    w = np.ones(N, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    K = len(pilot_means)
    delta = 0.5 if B <= 20.0 else (1.0 if B <= 60.0 else max(1.0, round(B / 60.0, 2)))
    k_exc = int(math.floor(B / delta)) + 1
    bstep = max(1, N // 120) if batch_step is None else max(1, int(batch_step))

    stratum_orders = [rng.permutation(np.where(stratum_ids == g)[0]) for g in range(K)]
    strata = [ContinuousAlphaWoRStratum(len(stratum_orders[g]), float(pilot_means[g])) for g in range(K)]
    all_g = list(range(K))

    certified = False
    while sum(st.U for st in strata) > 0:
        U_tot = float(sum(st.U for st in strata))
        if U_tot <= B + 1e-12:
            certified = True
            break
        curves, gmins = [], []
        for g in range(K):
            c, gm = strata[g].interval_envelope_curve(delta, k_exc)
            curves.append(c)
            gmins.append(gm)
        ok, _, _ = certify_continuous_subset(curves, all_g, gmins, B, delta, risk_type="exceedance", alpha=alpha, U_subset=U_tot, cap_v=k_exc)
        if ok:
            certified = True
            break

        # Sample proportionally to remaining stratum size & estimated risk (proportional Neyman-style)
        avail = [g for g in range(K) if strata[g].U > 0]
        if not avail:
            break
        scores = [strata[g].U * math.sqrt(max(0.01, (strata[g].H + strata[g].pilot_mean) / (strata[g].n + 1.0))) for g in avail]
        best_g = avail[int(np.argmax(scores))]
        step = min(bstep, strata[best_g].U)
        for _ in range(step):
            idx = stratum_orders[best_g][strata[best_g].n]
            strata[best_g].observe(float(losses[idx]))

    release_mask = np.zeros(N, dtype=bool)
    audit_calls = 0
    for g in range(K):
        audit_calls += strata[g].n
        if certified and strata[g].U > 0:
            release_mask[stratum_orders[g][strata[g].n :]] = True
    released_calls = int(np.sum(release_mask))
    residual_loss = float(np.sum(losses[release_mask]))
    tot_w = float(np.sum(w))
    return ContinuousVerifyResult(
        method="Cont_SpertusStark_Global",
        N=N,
        B=B,
        alpha=alpha,
        audit_calls=audit_calls,
        escalated_calls=N - audit_calls - released_calls,
        released_calls=released_calls,
        saved_calls=released_calls,
        saved_calls_pct=100.0 * released_calls / max(1, N),
        saved_cost_pct=100.0 * float(np.sum(w[release_mask])) / tot_w if tot_w > 0 else 0.0,
        residual_loss=residual_loss,
        breached=residual_loss > B + 1e-12,
        excess=max(0.0, residual_loss - B),
        extra={},
    )


def run_cont_ltt_calibration(
    pilot_scores: np.ndarray,
    pilot_losses: np.ndarray,
    target_scores: np.ndarray,
    target_losses: np.ndarray,
    B: float,
    alpha: float = 0.05,
    weights: Optional[np.ndarray] = None,
) -> ContinuousVerifyResult:
    """
    Continuous-Loss Learn Then Test (LTT, Angelopoulos et al. 2025):
    Fixed-sequence testing over descending pilot score thresholds using Hoeffding's
    bounded-loss p-value on the pilot calibration split (assumes i.i.d. exchangeability).
    """
    p_sc = np.asarray(pilot_scores, dtype=np.float64)
    p_ls = np.clip(np.asarray(pilot_losses, dtype=np.float64), 0.0, 1.0)
    t_sc = np.asarray(target_scores, dtype=np.float64)
    t_ls = np.clip(np.asarray(target_losses, dtype=np.float64), 0.0, 1.0)
    N = len(t_ls)
    n_p = len(p_ls)
    eps = B / max(1, N)
    w = np.ones(N, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)

    # Candidate thresholds (strict -> permissive)
    cands = np.unique(np.quantile(p_sc, np.linspace(0.98, 0.0, 50)))[::-1]
    chosen_tau = math.inf
    for tau in cands:
        # Contribution of released items: mean loss over ALL n_p pilot items when items >= tau are released
        # (escalated items have 0 loss!)
        eff_losses = np.where(p_sc >= tau, p_ls, 0.0)
        emp_mean = float(np.mean(eff_losses))
        # Sharp KL-Chernoff p-value for H0: E[eff_loss] >= eps (Hoeffding 1963, Theorem 1; valid for all [0,1] i.i.d. losses)
        if emp_mean < eps:
            if emp_mean <= 1e-15:
                kl = -math.log(max(1.0 - eps, 1e-15))
            else:
                kl = emp_mean * math.log(emp_mean / eps) + (1.0 - emp_mean) * math.log((1.0 - emp_mean) / (1.0 - eps))
            pval = math.exp(-n_p * max(0.0, kl))
        else:
            pval = 1.0
        if pval <= alpha:
            chosen_tau = float(tau)
        else:
            break

    release_mask = t_sc >= chosen_tau
    released_calls = int(np.sum(release_mask))
    residual_loss = float(np.sum(t_ls[release_mask]))
    tot_w = float(np.sum(w))
    return ContinuousVerifyResult(
        method="Cont_LTT_Calib",
        N=N,
        B=B,
        alpha=alpha,
        audit_calls=0,
        escalated_calls=N - released_calls,
        released_calls=released_calls,
        saved_calls=released_calls,
        saved_calls_pct=100.0 * released_calls / max(1, N),
        saved_cost_pct=100.0 * float(np.sum(w[release_mask])) / tot_w if tot_w > 0 else 0.0,
        residual_loss=residual_loss,
        breached=residual_loss > B + 1e-12,
        excess=max(0.0, residual_loss - B),
        extra={"tau": chosen_tau},
    )


def run_binary_naive_on_continuous(
    target_scores: np.ndarray,
    target_losses: np.ndarray,
    pilot_scores: np.ndarray,
    pilot_losses: np.ndarray,
    B: float,
    alpha: float = 0.05,
    weights: Optional[np.ndarray] = None,
    eval_weights: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> ContinuousVerifyResult:
    """
    Naive binarization baseline: treats any positive loss (l_i > 0) as a full 1.0 error
    and runs binary ARV-SR-Exact (Theorem 3) with m = floor(B).
    Valid because sum(l_i) <= sum(1{l_i > 0}), but collapses whenever partial losses occur!
    """
    t_ls = np.clip(np.asarray(target_losses, dtype=np.float64), 0.0, 1.0)
    p_ls = np.clip(np.asarray(pilot_losses, dtype=np.float64), 0.0, 1.0)
    N = len(t_ls)
    m_floor = int(math.floor(B))
    res = run_arv_sr_exact(
        target_scores,
        (t_ls > 1e-9).astype(np.int8),
        pilot_scores,
        (p_ls > 1e-9).astype(np.int8),
        m=m_floor,
        alpha=alpha,
        weights=weights,
        eval_weights=eval_weights,
        rng=rng,
    )
    # Evaluate true continuous loss? Note run_arv_sr_exact doesn't return release_mask directly;
    # upper-bound breach by binary residual (and saved_calls / saved_cost_pct are exact!)
    return ContinuousVerifyResult(
        method="Binary_Naive_ARV_Exact",
        N=N,
        B=B,
        alpha=alpha,
        audit_calls=res.audit_calls,
        escalated_calls=res.escalated_calls,
        released_calls=res.saved_calls,
        saved_calls=res.saved_calls,
        saved_calls_pct=res.saved_calls_pct,
        saved_cost_pct=res.saved_cost_pct,
        residual_loss=float(res.residual_errors),  # upper bound on true continuous loss
        breached=res.breached,
        excess=float(res.excess),
        extra={},
    )
