"""
research/v24_arv_sr/baselines_v24.py

Faithful, zero-strawman implementations of finite-batch & SOTA cascade comparators for V24 (G2 & G4):
1. Uniform PPR (Waudby-Smith & Ramdas, arXiv:2006.04347 Theorem 2.1)
2. Spertus-Stark Global Product-SM RLA (Spertus & Stark 2022/2024, arXiv:2409.06680) — exact ablation
   with identical K strata & product supermartingale as ARV-SR, but global all-or-nothing certification
3. V21 Static Pilot Ranked Audit (fixed pilot-selected prefix L & audit sample b, exact hypergeometric quota)
4. Learn Then Test (LTT, Angelopoulos et al. 2025) — calibration-split fixed-sequence threshold control
5. SUPG-style Importance-Sampled Thresholding (Kang et al. 2020)
6. BARGAIN-style Rectifying Collection-Wide Threshold Search (arXiv:2509.02896v2)
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import betaincinv
from scipy.stats import beta as beta_dist, binom, hypergeom, norm

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "research/v21"))
sys.path.insert(0, str(REPO_ROOT / "research/v21/support/v20"))

from arv_sr import (
    StratumPrior,
    certify_subset_exceedance,
    dp_worst_case_allocation,
    stratum_log_e_curve,
)


@dataclass
class BaselineResult:
    method: str
    n_total: int
    m_limit: int
    audit_calls: int
    escalated_calls: int
    saved_calls: int
    total_cost: float
    saved_cost: float
    residual_errors: int
    breached: bool
    excess: int

    @property
    def saved_calls_pct(self) -> float:
        return 100.0 * self.saved_calls / self.n_total

    @property
    def saved_cost_pct(self) -> float:
        return 100.0 * self.saved_cost / self.total_cost if self.total_cost > 0 else 0.0


# ---------------------------------------------------------------------------
# 1. Uniform WoR PPR (Waudby-Smith & Ramdas, Theorem 2.1)
# ---------------------------------------------------------------------------

def run_uniform_ppr(
    target_diffs: np.ndarray,
    pilot_rate: float,
    m: int,
    alpha: float = 0.05,
    weights: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    batch_step: int = 1,
) -> BaselineResult:
    if rng is None:
        rng = np.random.default_rng(42)
    N = len(target_diffs)
    w = np.ones(N) if weights is None else np.asarray(weights, dtype=np.float64)
    perm = rng.permutation(N)
    prior = StratumPrior.from_pilot_rate(pilot_rate, N, strength=20.0, hedge=0.15)
    thresh = math.log(1.0 / alpha)

    n_drawn = 0
    h_obs = 0
    certified = False
    while n_drawn < N - m:
        phi = stratum_log_e_curve(N, n_drawn, h_obs, prior)
        U = N - n_drawn
        if U <= m or float(np.min(phi[m + 1 :])) >= thresh - 1e-12:
            certified = True
            break
        step = min(batch_step, (N - m) - n_drawn)
        idx = perm[n_drawn : n_drawn + step]
        h_obs += int(np.sum(target_diffs[idx]))
        n_drawn += step

    if not certified and (N - n_drawn) <= m:
        certified = True

    if certified:
        rem = perm[n_drawn:]
        saved_calls = len(rem)
        saved_cost = float(np.sum(w[rem]))
        residual = int(np.sum(target_diffs[rem]))
        escalated = 0
    else:
        saved_calls = 0
        saved_cost = 0.0
        residual = 0
        escalated = N - n_drawn

    return BaselineResult(
        method="Uniform_PPR",
        n_total=N,
        m_limit=m,
        audit_calls=n_drawn,
        escalated_calls=escalated,
        saved_calls=saved_calls,
        total_cost=float(np.sum(w)),
        saved_cost=saved_cost,
        residual_errors=residual,
        breached=(residual > m),
        excess=max(0, residual - m),
    )


# ---------------------------------------------------------------------------
# 2. Spertus-Stark Global Product-SM RLA (Exact No-Selective-Release Ablation)
# ---------------------------------------------------------------------------

def run_spertus_stark_global(
    target_diffs: np.ndarray,
    stratum_ids: np.ndarray,
    pilot_rates: np.ndarray,
    m: int,
    alpha: float = 0.05,
    weights: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    batch_step: int = 1,
) -> BaselineResult:
    """
    Identical K strata, identical WoR Beta-Binomial product supermartingale, and identical
    adaptive bottleneck stratum selection as ARV-SR, EXCEPT all-or-nothing global release
    (S = {0..K-1} or empty set) — isolating the exact contribution of Selective Release.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    N = len(target_diffs)
    w = np.ones(N) if weights is None else np.asarray(weights, dtype=np.float64)
    K = len(pilot_rates)
    stratum_items = [rng.permutation(np.where(stratum_ids == g)[0]) for g in range(K)]
    stratum_sizes = [len(it) for it in stratum_items]
    priors = [StratumPrior.from_pilot_rate(float(pilot_rates[g]), stratum_sizes[g], strength=20.0, hedge=0.15) for g in range(K)]

    n_drawn = [0] * K
    h_obs = [0] * K
    phi_all = [stratum_log_e_curve(stratum_sizes[g], 0, 0, priors[g]) for g in range(K)]
    all_strata = list(range(K))

    certified = False
    while sum(n_drawn) < N - m:
        ok, _ = certify_subset_exceedance(phi_all, all_strata, m, alpha, mode="sim")
        if ok:
            certified = True
            break
        alloc = dp_worst_case_allocation(phi_all, m + 1)
        # Pick stratum with largest bottleneck r*_g / remaining items
        best_g = None
        best_sc = -1.0
        for g in range(K):
            U_g = stratum_sizes[g] - n_drawn[g]
            if U_g <= 0:
                continue
            sc = (alloc[g] + 1e-4) / U_g
            if sc > best_sc:
                best_sc = sc
                best_g = g
        if best_g is None:
            break
        step = min(batch_step, stratum_sizes[best_g] - n_drawn[best_g])
        idx = stratum_items[best_g][n_drawn[best_g] : n_drawn[best_g] + step]
        h_obs[best_g] += int(np.sum(target_diffs[idx]))
        n_drawn[best_g] += step
        phi_all[best_g] = stratum_log_e_curve(stratum_sizes[best_g], n_drawn[best_g], h_obs[best_g], priors[best_g])

    if not certified and (N - sum(n_drawn)) <= m:
        certified = True

    if certified:
        saved_calls = sum(stratum_sizes[g] - n_drawn[g] for g in range(K))
        saved_cost = sum(float(np.sum(w[stratum_items[g][n_drawn[g] :]])) for g in range(K))
        residual = sum(int(np.sum(target_diffs[stratum_items[g][n_drawn[g] :]])) for g in range(K))
        escalated = 0
    else:
        saved_calls = 0
        saved_cost = 0.0
        residual = 0
        escalated = N - sum(n_drawn)

    return BaselineResult(
        method="SpertusStark_GlobalSM",
        n_total=N,
        m_limit=m,
        audit_calls=sum(n_drawn),
        escalated_calls=escalated,
        saved_calls=saved_calls,
        total_cost=float(np.sum(w)),
        saved_cost=saved_cost,
        residual_errors=residual,
        breached=(residual > m),
        excess=max(0, residual - m),
    )


# ---------------------------------------------------------------------------
# 3. V21 Static Pilot-Planned Ranked Audit (Exact Hypergeometric Quota)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=65536)
def _v21_quota(L: int, m: int, b: int, alpha: float) -> int:
    if L - b <= m:
        return b
    if b <= 0:
        return -1
    if float(hypergeom.cdf(0, L, m + 1, b)) > alpha + 1e-12:
        return -1
    lo, hi = 0, min(b, L - m - 1)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if float(hypergeom.cdf(mid, L, m + 1 + mid, b)) <= alpha + 1e-12:
            lo = mid
        else:
            hi = mid - 1
    return lo


@lru_cache(maxsize=65536)
def _beta_ucb(alpha: float, k_in: int, n_in: int) -> float:
    return 1.0 if k_in >= n_in else float(betaincinv(k_in + 1, n_in - k_in, 1.0 - alpha))


def run_v21_static_ranked(
    pilot_scores: np.ndarray,
    pilot_diffs: np.ndarray,
    target_scores: np.ndarray,
    target_diffs: np.ndarray,
    m: int,
    alpha: float = 0.05,
    weights: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    cap_frac: float = 0.20,
) -> BaselineResult:
    """
    Exact V21 pilot-planned static ranked audit (Section 4 of V21):
    Selects fixed region fraction L/N and sample fraction b/N strictly from pilot,
    then audits b uniform draws from the top-L ranked target records and stops before
    the (q+1)st sampled disagreement.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    N = len(target_diffs)
    w = np.ones(N) if weights is None else np.asarray(weights, dtype=np.float64)

    # Sort pilot descending by safety score
    p_ord = np.argsort(-pilot_scores, kind="mergesort")
    p_d = pilot_diffs[p_ord]
    Np = len(p_d)

    # Plan (region_frac, budget_frac) on pilot by simulating exact pilot expected savings
    best_cfg = (1.0, min(cap_frac, 0.10))
    best_score = -1.0
    for lf in [0.25, 0.40, 0.55, 0.70, 0.85, 1.0]:
        Lp = max(1, int(round(lf * Np)))
        Lt = max(1, int(round(lf * N)))
        for bf in [0.02, 0.05, 0.10, 0.15, 0.20]:
            if bf > cap_frac + 1e-9:
                continue
            bt = min(Lt, max(1, int(round(bf * N))))
            q = _v21_quota(Lt, m, bt, alpha)
            if q < 0:
                est_sav = float(min(m, Lt - bt))
            else:
                # Estimate expected rank of (q+1)st sampled mismatch on pilot scaled to Lt
                p_err_prefix = p_d[:Lp]
                err_pos = np.flatnonzero(p_err_prefix)
                # Rough deterministic pilot expectation via expected position of (q+1)st hit in uniform sample
                # Number of expected errors before (q+1)st hit = (q+1) / (bt/Lt)
                rate_s = bt / Lt
                exp_idx = int(round((q + 1) / max(rate_s, 1e-6))) - 1
                if len(err_pos) <= exp_idx:
                    est_sav = float(Lt - bt)
                else:
                    stop_pos = int(round(err_pos[exp_idx] * (Lt / Lp)))
                    est_sav = float(max(min(m, Lt - bt), stop_pos * (1.0 - rate_s)))
            if est_sav > best_score:
                best_score = est_sav
                best_cfg = (lf, bf)

    lf, bf = best_cfg
    L = max(1, int(round(lf * N)))
    b = min(L, max(1, int(round(bf * N))))
    q = _v21_quota(L, m, b, alpha)

    # Execute on target batch
    t_ord = np.argsort(-target_scores, kind="mergesort")
    region_idx = t_ord[:L]
    sampled_pos = np.sort(rng.choice(L, size=b, replace=False))
    sampled_mask = np.zeros(L, dtype=bool)
    sampled_mask[sampled_pos] = True

    if L - b <= m:
        unpaid_pos = np.where(~sampled_mask)[0]
    elif q < 0:
        unpaid_pos = np.where(~sampled_mask)[0][:m]
    else:
        hits_pos = sampled_pos[target_diffs[region_idx[sampled_pos]] == 1]
        if len(hits_pos) <= q:
            unpaid_pos = np.where(~sampled_mask)[0]
        else:
            stop_rank = int(hits_pos[q])
            unpaid_before = np.where((~sampled_mask) & (np.arange(L) < stop_rank))[0]
            if len(unpaid_before) < m:
                unpaid_pos = np.where(~sampled_mask)[0][:m]
            else:
                unpaid_pos = unpaid_before

    unpaid_items = region_idx[unpaid_pos]
    saved_calls = len(unpaid_items)
    saved_cost = float(np.sum(w[unpaid_items]))
    residual = int(np.sum(target_diffs[unpaid_items]))
    escalated = N - b - saved_calls

    return BaselineResult(
        method="V21_StaticRanked",
        n_total=N,
        m_limit=m,
        audit_calls=b,
        escalated_calls=escalated,
        saved_calls=saved_calls,
        total_cost=float(np.sum(w)),
        saved_cost=saved_cost,
        residual_errors=residual,
        breached=(residual > m),
        excess=max(0, residual - m),
    )


# ---------------------------------------------------------------------------
# 4. Learn Then Test (LTT, Angelopoulos et al. 2025) — Calibration-Split SOTA
# ---------------------------------------------------------------------------

def run_ltt_calibration(
    pilot_scores: np.ndarray,
    pilot_diffs: np.ndarray,
    target_scores: np.ndarray,
    target_diffs: np.ndarray,
    m: int,
    alpha: float = 0.05,
    weights: np.ndarray | None = None,
) -> BaselineResult:
    """
    Learn Then Test (fixed-sequence multiple testing on the calibration/pilot split):
    Tests candidate score thresholds descending from highest confidence using exact
    binomial p-values for H_0: E[1{s >= lam} * e] > eps_target, with zero target audit.
    Provably controls risk on exchangeable batches, but breaks under target distribution shift!
    """
    N = len(target_diffs)
    w = np.ones(N) if weights is None else np.asarray(weights, dtype=np.float64)
    eps = m / max(N, 1)
    Np = len(pilot_diffs)

    # Candidate threshold grid (25 quantiles from strict to permissive)
    grid = np.unique(np.quantile(pilot_scores, np.linspace(0.98, 0.0, 25)))[::-1]
    selected_lam = float("inf")
    for lam in grid:
        sel = pilot_scores >= lam
        k_err = int(np.sum(pilot_diffs[sel]))
        # Exact binomial test of H0: P(sel & err) > eps on pilot of size Np
        p_val = float(binom.cdf(k_err, Np, min(max(eps, 1e-9), 1.0 - 1e-9)))
        if p_val <= alpha:
            selected_lam = float(lam)
        else:
            break  # fixed-sequence stop

    released = target_scores >= selected_lam
    saved_calls = int(np.sum(released))
    saved_cost = float(np.sum(w[released]))
    residual = int(np.sum(target_diffs[released]))

    return BaselineResult(
        method="LTT_Calibration",
        n_total=N,
        m_limit=m,
        audit_calls=0,
        escalated_calls=N - saved_calls,
        saved_calls=saved_calls,
        total_cost=float(np.sum(w)),
        saved_cost=saved_cost,
        residual_errors=residual,
        breached=(residual > m),
        excess=max(0, residual - m),
    )


# ---------------------------------------------------------------------------
# 5. SUPG-style Target Importance-Sampled Thresholding (Kang et al. 2020)
# ---------------------------------------------------------------------------

def run_supg_cascade(
    target_scores: np.ndarray,
    target_diffs: np.ndarray,
    m: int,
    alpha: float = 0.05,
    weights: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    sample_frac: float = 0.10,
) -> BaselineResult:
    """
    SUPG-inspired importance-sampled target calibration with CLT/Hoeffding upper bound:
    Draws a target verification sample with defensive importance weights proportional to
    score uncertainty, picks the lowest threshold whose CLT upper confidence bound on
    unqueried error fraction is <= m/N, and reuses audited oracle labels.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    N = len(target_diffs)
    w = np.ones(N) if weights is None else np.asarray(weights, dtype=np.float64)
    b = max(10, min(N, int(round(sample_frac * N))))
    eps = m / max(N, 1)

    # Defensive importance sampling probabilities (50% uncertainty-weighted + 50% uniform)
    unc = np.clip(1.0 - target_scores, 0.02, 1.0)
    q_prob = 0.5 * (unc / np.sum(unc)) + 0.5 / N
    # Sample b distinct items via PPS-like draw without replacement
    sampled_idx = rng.choice(N, size=b, replace=False, p=q_prob)
    sampled_mask = np.zeros(N, dtype=bool)
    sampled_mask[sampled_idx] = True

    # Horvitz-Thompson-style importance weights for sampled items
    iw = 1.0 / (b * q_prob[sampled_idx])
    s_scores = target_scores[sampled_idx]
    s_diffs = target_diffs[sampled_idx].astype(np.float64)

    z = float(norm.ppf(1.0 - alpha))
    grid = np.unique(np.quantile(target_scores, np.linspace(0.95, 0.0, 25)))[::-1]
    chosen_lam = float("inf")
    for lam in grid:
        in_rel = (s_scores >= lam).astype(np.float64)
        # Estimate total unpaid error rate over full batch via HT estimator scaled by (1 - b/N)
        est_vec = iw * in_rel * s_diffs * (1.0 - b / N)
        mean_err = float(np.sum(est_vec)) / N
        se_err = float(np.sqrt(np.sum((est_vec - np.mean(est_vec)) ** 2))) / N
        if mean_err + z * se_err <= eps:
            chosen_lam = float(lam)

    released = (~sampled_mask) & (target_scores >= chosen_lam)
    saved_calls = int(np.sum(released))
    saved_cost = float(np.sum(w[released]))
    residual = int(np.sum(target_diffs[released]))

    return BaselineResult(
        method="SUPG_IS",
        n_total=N,
        m_limit=m,
        audit_calls=b,
        escalated_calls=N - b - saved_calls,
        saved_calls=saved_calls,
        total_cost=float(np.sum(w)),
        saved_cost=saved_cost,
        residual_errors=residual,
        breached=(residual > m),
        excess=max(0, residual - m),
    )


# ---------------------------------------------------------------------------
# 6. BARGAIN-style Rectifying Collection Threshold Search (arXiv:2509.02896v2)
# ---------------------------------------------------------------------------

def run_bargain_cascade(
    target_scores: np.ndarray,
    target_diffs: np.ndarray,
    m: int,
    alpha: float = 0.05,
    weights: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    sample_frac: float = 0.10,
) -> BaselineResult:
    """
    BARGAIN-style collection-wide rectifying threshold search:
    Uniformly audits b items on the target batch, accounts for oracle-rectified items,
    searches confidence thresholds using an empirical-Bernstein / Hoeffding bound on the
    unqueried region's discrepancy count <= m, and escalates items below threshold.
    (Note: searches across candidate thresholds without finite-population simultaneous
    supermartingale protection, illustrating why it can under-cover in finite/shifted regimes.)
    """
    if rng is None:
        rng = np.random.default_rng(42)
    N = len(target_diffs)
    w = np.ones(N) if weights is None else np.asarray(weights, dtype=np.float64)
    b = max(10, min(N, int(round(sample_frac * N))))

    sampled_idx = rng.choice(N, size=b, replace=False)
    sampled_mask = np.zeros(N, dtype=bool)
    sampled_mask[sampled_idx] = True
    s_scores = target_scores[sampled_idx]
    s_diffs = target_diffs[sampled_idx].astype(np.float64)

    grid = np.unique(np.quantile(target_scores, np.linspace(0.95, 0.0, 25)))[::-1]
    chosen_lam = float("inf")
    for lam in grid:
        in_s = s_scores >= lam
        n_in = int(np.sum(in_s))
        u_in = int(np.sum((~sampled_mask) & (target_scores >= lam)))
        if u_in <= m:
            chosen_lam = float(lam)
            continue
        if n_in < 5:
            continue
        k_in = int(np.sum(s_diffs[in_s]))
        # Exact Clopper-Pearson (Beta) one-sided (1-alpha) UCB on unqueried error rate
        # (matches Zeighami et al. 2025 BARGAIN threshold search without simultaneous multi-threshold correction)
        ucb_p = _beta_ucb(alpha, k_in, n_in)
        ucb_errors = ucb_p * u_in
        if ucb_errors <= m:
            chosen_lam = float(lam)

    released = (~sampled_mask) & (target_scores >= chosen_lam)
    saved_calls = int(np.sum(released))
    saved_cost = float(np.sum(w[released]))
    residual = int(np.sum(target_diffs[released]))

    return BaselineResult(
        method="BARGAIN_Search",
        n_total=N,
        m_limit=m,
        audit_calls=b,
        escalated_calls=N - b - saved_calls,
        saved_calls=saved_calls,
        total_cost=float(np.sum(w)),
        saved_cost=saved_cost,
        residual_errors=residual,
        breached=(residual > m),
        excess=max(0, residual - m),
    )
