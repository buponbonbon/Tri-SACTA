"""
research/v24_arv_sr/make_figures_v24.py

Generates all 5 publication-grade vector PDF (+ 300 dpi PNG preview) figures for the
V24 TMLR manuscript strictly from verified JSON outputs (results_g2/g3/g4*.json).

Outputs are written ONLY to the external manuscript scratch directory (NEVER inside git!).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arv_sr import sharp_ceiling_pct

OUT_DIR = Path(r"C:\Users\ASUS\.gemini\antigravity\brain\4ab14ebf-5f3d-4351-8940-1fe736ce0927\scratch\v24_tmlr_manuscript\figures")

# Clean publication styling (TMLR typography + Okabe-Ito colorblind-safe palette)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

PAL = {
    "ARV_SR_Exact": "#0072B2",          # Deep Blue
    "ARV_SR_Anytime": "#009E73",        # Teal Green
    "V21_StaticRanked": "#E69F00",      # Amber/Orange
    "SpertusStark_GlobalSM": "#CC79A7", # Muted Purple
    "Uniform_PPR": "#666666",           # Dark Grey
    "LTT_Calibration": "#D55E00",       # Vermilion Red
    "SUPG_IS": "#B2182B",               # Crimson
    "BARGAIN_Search": "#8C510A",        # Brown
    "Ceiling": "#111111",
}

LABELS = {
    "ARV_SR_Exact": "ARV-SR-Exact (Thm 3, Ours)",
    "ARV_SR_Anytime": "ARV-SR-Anytime (Thm 2, Ours)",
    "V21_StaticRanked": "Static Ranked Pilot (V21)",
    "SpertusStark_GlobalSM": "Spertus-Stark Global SM",
    "Uniform_PPR": "Uniform WoR PPR",
    "LTT_Calibration": "LTT (Calibration Split)",
    "SUPG_IS": "SUPG (IS Threshold)",
    "BARGAIN_Search": "BARGAIN (Rectifying Search)",
}


def _save(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf & .png", flush=True)


def make_fig1_architecture() -> None:
    """Fig 1: Conceptual contrast of 3-Action ARV-SR vs Global RLA & Static Thresholding."""
    fig, ax = plt.subplots(figsize=(11.4, 4.3))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 4.65)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#111111"):
        p = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h - 0.50, body, ha="center", va="top", fontsize=7.6, color="#222222", linespacing=1.32)

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.3", lw=1.35, color="#333333"),
        )

    # Left: Input batch
    box(
        0.15, 1.25, 2.35, 1.95,
        "Incoming Batch ($N$ items)",
        "Cheap proxy $\\hat{f}(x_i)$\nConfidence score $s_i$\nObservable cost $w_i$\n(No i.i.d. assumption!)",
        "#F5F7FA", "#4A5568",
    )

    # Center-top: ARV-SR-Exact (Theorem 3)
    box(
        3.05, 2.30, 4.10, 1.75,
        "ARV-SR-Exact (Theorem 3: Two-Stage Exact)",
        "Stage 1: Stratified scout $Q_1$ (~3–4%, rectified)\n  learns target stratum risk & skips poisoned bands\nStage 2: Selects optimal $A \\subseteq [N]\\setminus Q_1$ & runs\n  exact hypergeometric audit at FULL risk $\\alpha$",
        "#EBF5FB", "#0072B2", "#005587",
    )

    # Center-bottom: ARV-SR-Anytime (Theorem 2)
    box(
        3.05, 0.25, 4.10, 1.75,
        "ARV-SR-Anytime (Theorem 2: Anytime Penalty)",
        "Per-stratum Kelly ALPHA-WoR martingales\n$O(K \\cdot m)$ exact DP certifier over $2^K$ subsets\nControls BOTH $\\Pr(R_\\tau > m) \\leq \\alpha$ AND\nexpected excess $\\mathbb{E}[(R_\\tau - m)_+] \\leq \\beta$",
        "#E8F8F5", "#009E73", "#006B4F",
    )

    # Right: Three Output Actions
    box(
        7.80, 2.98, 3.42, 1.07,
        "Action 1: Audit & Rectify ($Q$)",
        "Query Oracle $\\rightarrow$ replace proxy with\nexact Oracle label (zero residual error)",
        "#FEF9E7", "#B7950B", "#7D6608",
    )
    box(
        7.80, 1.62, 3.42, 1.07,
        "Action 2: Selective Release ($S^*$)",
        "Release proxy labels UNQUERIED\nCertified residual count $R(S^*) \\leq m$",
        "#EAFAF1", "#1E8449", "#145A32",
    )
    box(
        7.80, 0.25, 3.42, 1.07,
        "Action 3: Selective Escalate ($S^c$)",
        "Route poisoned / noisy strata straight to\nOracle $\\rightarrow$ zero drag on clean release $S^*$",
        "#FDEDEC", "#C0392B", "#78281F",
    )

    arrow(2.58, 2.55, 2.97, 3.15)
    arrow(2.58, 1.90, 2.97, 1.15)
    arrow(7.23, 3.42, 7.72, 3.52)
    arrow(7.23, 2.95, 7.72, 2.30)
    arrow(7.23, 1.35, 7.72, 2.02)
    arrow(7.23, 0.80, 7.72, 0.78)
    arrow(7.23, 2.55, 7.72, 1.02)

    ax.text(
        5.70, 4.44,
        "Adaptive Rectifying Verification with Selective Release (ARV-SR): 3-Action Finite-Batch Architecture",
        ha="center", va="center", fontsize=10.6, fontweight="bold", color="#111111",
    )
    _save(fig, "fig1_architecture_overview")


def make_fig2_phase_transition_gpu(g3: dict) -> None:
    """Fig 2: Real RTX 2050 GPU Transformer Phase Transition & Cross-Domain Scenarios."""
    phase = g3["phase_transition"]
    scens = g3["scenarios"]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.7), gridspec_kw={"width_ratios": [1.08, 1.08, 1.30]})

    for idx, (ax, ds) in enumerate(zip(axes[:2], ["IMDB", "Yelp"])):
        rows = sorted([r for r in phase if r["dataset"] == ds], key=lambda r: r["N"])
        Ns = np.array([r["N"] for r in rows])
        ax.plot(Ns, [r["ceiling_pct"] for r in rows], "--", color=PAL["Ceiling"], lw=1.6, marker="s", ms=3.5, label="Thm 1 Sharp Ceiling")
        ax.plot(Ns, [r["ARV_SR_Exact_calls"] for r in rows], "-", color=PAL["ARV_SR_Exact"], lw=2.0, marker="o", ms=4.5, label="ARV-SR-Exact (Oracle Calls)")
        ax.plot(Ns, [r["ARV_SR_Exact_wall"] for r in rows], "-", color=PAL["ARV_SR_Anytime"], lw=1.8, marker="^", ms=4.5, label="ARV-SR-Exact (Real GPU Wall-Time)")
        ax.plot(Ns, [r["V21_Static_calls"] for r in rows], ":", color=PAL["V21_StaticRanked"], lw=1.6, marker="d", ms=3.5, label="Static Ranked (V21)")
        ax.plot(Ns, [r["Uniform_PPR_calls"] for r in rows], "-.", color=PAL["Uniform_PPR"], lw=1.4, marker="v", ms=3.5, label="Uniform PPR")
        ax.axvspan(15, 38, color="#FADBD8", alpha=0.40)
        ax.text(24.5, 43 if idx == 0 else 76, "$m = 0$\nCollapse", fontsize=7.4, ha="center", color="#922B21", fontweight="bold")
        ax.set_xscale("log")
        ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_ylim(-10, 96)
        ax.set_xlabel("Batch Size $N$ (log scale)")
        ax.set_title(f"{ds}: DistilBERT $\\rightarrow$ RoBERTa-Large")
    axes[0].set_ylabel("Verified Savings (%)")
    axes[0].legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.9)

    # Panel 3: Cross-domain & In-domain Real GPU End-to-End Wall-Time & Breach Annotation
    ax3 = axes[2]
    scen_map = {s["scenario"]: s for s in scens}
    order = ["IMDB_InDomain", "Yelp_InDomain", "SST2_InDomain", "CrossDomain_SST2_to_IMDB", "CrossDomain_SST2_to_Yelp"]
    short = ["IMDB", "Yelp", "SST-2", "SST2$\\to$IMDB\n(Shift)", "SST2$\\to$Yelp\n(Shift)"]
    x = np.arange(len(order))
    w = 0.25

    arv_wall = [scen_map[k]["methods"]["ARV_SR_Exact"]["end2end_wall_sav_pct"] for k in order]
    v21_wall = [scen_map[k]["methods"]["V21_StaticRanked"]["end2end_wall_sav_pct"] for k in order]
    ltt_wall = [scen_map[k]["methods"]["LTT_Calibration"]["end2end_wall_sav_pct"] for k in order]
    ltt_br = [scen_map[k]["methods"]["LTT_Calibration"]["breach_rate"] for k in order]

    ax3.bar(x - w, arv_wall, w, color=PAL["ARV_SR_Exact"], label="ARV-SR-Exact (Valid)")
    ax3.bar(x, v21_wall, w, color=PAL["V21_StaticRanked"], label="Static Ranked (Valid)")
    ax3.bar(x + w, ltt_wall, w, color=PAL["LTT_Calibration"], alpha=0.88, label="LTT (100% Breach on SST-2)")

    for i, br in enumerate(ltt_br):
        if br > 0.05:
            ax3.text(x[i] + w, max(ltt_wall[i], 0) + 2.0, f"BR={br:.0%}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#A93226")
    ax3.axhline(0, color="#333333", lw=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(short, fontsize=7.3)
    ax3.set_ylim(-5, 96)
    ax3.set_ylabel("Real End-to-End GPU Wall-Time Savings (%)")
    ax3.set_title("RTX 2050 NLP & Cross-Domain Shift")
    ax3.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.9)

    fig.tight_layout()
    _save(fig, "fig2_phase_transition_gpu")


def make_fig3_pareto_shift(g4: dict) -> None:
    """Fig 3: Two-Axis Pareto Frontier (Empirical Breach vs Verified Savings) under Clean & Shift."""
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))

    markers = {
        "ARV_SR_Exact": ("*", 190),
        "ARV_SR_Anytime": ("D", 75),
        "V21_StaticRanked": ("s", 65),
        "SpertusStark_GlobalSM": ("^", 75),
        "Uniform_PPR": ("v", 70),
        "LTT_Calibration": ("X", 95),
        "SUPG_IS": ("P", 95),
        "BARGAIN_Search": ("o", 70),
    }

    short_lbl = {
        "ARV_SR_Exact": "ARV-SR-Exact",
        "ARV_SR_Anytime": "ARV-SR-Anytime",
        "V21_StaticRanked": "V21 Static",
        "SpertusStark_GlobalSM": "Spertus-Stark",
        "Uniform_PPR": "PPR",
        "LTT_Calibration": "LTT",
        "SUPG_IS": "SUPG",
        "BARGAIN_Search": "BARGAIN",
    }

    # Explicit non-overlapping label positions in data coordinates (x_txt, y_txt)
    pos_clean = {
        "LTT_Calibration": (0.125, 51.5),
        "V21_StaticRanked": (0.125, 46.5),
        "ARV_SR_Exact": (0.125, 41.5),
        "SUPG_IS": (0.125, 36.5),
        "BARGAIN_Search": (0.125, 31.5),
        "ARV_SR_Anytime": (0.125, 26.5),
        "SpertusStark_GlobalSM": (0.125, 21.5),
        "Uniform_PPR": (0.125, 16.5),
    }
    pos_shift = {
        "LTT_Calibration": (0.60, 52.5),
        "ARV_SR_Exact": (0.20, 29.0),
        "V21_StaticRanked": (0.20, 23.0),
        "SpertusStark_GlobalSM": (0.20, 18.0),
        "ARV_SR_Anytime": (0.20, 13.0),
        "Uniform_PPR": (0.20, 8.2),
        "SUPG_IS": (0.50, 9.5),
        "BARGAIN_Search": (0.20, 3.2),
    }

    configs = [
        (axes[0], g4["clean_macro"], "Clean Regime (16 Real Corpora, 800 Trials/Method)", 0.30, pos_clean, (0.056, 6.0)),
        (axes[1], g4["shift_macro"], "Distribution-Shift Regime (10 Shifted Batches, 500 Trials/Method)", 0.90, pos_shift, (0.068, 43.0)),
    ]

    for ax, macro, title, xmax, pos_map, wall_xy in configs:
        ax.axvspan(0.0, 0.05, color="#D4EFDF", alpha=0.52, zorder=0, label="Valid Risk Zone (Breach $\\leq 0.05$)")
        ax.axvline(0.05, color="#C0392B", linestyle="--", lw=1.6, zorder=1)
        ax.text(wall_xy[0], wall_xy[1], "$\\alpha = 0.05$\nSafety Wall", color="#A93226", fontsize=7.8, fontweight="bold", va="bottom")

        for mname, (mk, sz) in markers.items():
            row = macro[mname]
            bx, sy = row["mean_breach"], row["mean_saved_pct"]
            ax.scatter([bx], [sy], s=sz, marker=mk, color=PAL[mname], edgecolor="#111111", linewidth=0.7, zorder=4, label=LABELS[mname])
            tx, ty = pos_map[mname]
            ha = "center" if (mname == "LTT_Calibration" and xmax > 0.5) else "left"
            ax.annotate(
                f"{short_lbl[mname]} ({sy:.1f}%)",
                xy=(bx, sy),
                xytext=(tx, ty),
                fontsize=7.6,
                fontweight="bold" if "ARV_SR" in mname else "normal",
                color=PAL[mname],
                ha=ha,
                va="center",
                arrowprops=dict(arrowstyle="-", lw=0.75, color=PAL[mname], alpha=0.65) if ha == "left" else None,
            )

        ax.set_xlim(-0.015 * xmax, xmax)
        ax.set_ylim(0, 58)
        ax.set_xlabel("Mean Empirical Breach Rate  $\\widehat{\\Pr}(R > m)$")
        ax.set_ylabel("Mean Verified Oracle Call Savings (%)")
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[1:], labels[1:], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.10), frameon=True, fontsize=7.6)
    fig.tight_layout()
    _save(fig, "fig3_pareto_shift_frontier")


def make_fig4_operating_regime_heatmap(g4: dict, g3: dict) -> None:
    """Fig 4: Theorem 1 Sharp Operating-Regime Phase Diagram over (N, eps)."""
    Ns = np.geomspace(15, 5000, 120)
    epss = np.geomspace(0.002, 0.10, 90)
    Z = np.zeros((len(epss), len(Ns)), dtype=np.float64)
    for i, ep in enumerate(epss):
        for j, n_val in enumerate(Ns):
            ni = int(round(n_val))
            mi = int(math.floor(ep * ni))
            Z[i, j] = sharp_ceiling_pct(ni, mi, alpha=0.05)

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    cf = ax.contourf(Ns, epss * 100.0, Z, levels=np.linspace(0, 100, 21), cmap="viridis")
    cs = ax.contour(Ns, epss * 100.0, Z, levels=[15, 25, 50, 75, 90], colors="white", linewidths=1.1, linestyles="--")
    ax.clabel(cs, fmt="%d%%", fontsize=8.0, inline=True)
    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label("Theorem 1 Sharp Savings Ceiling (%)", fontsize=9.0)

    # Overlay N_min(eps) = ceil(1/eps) boundary (m=0 vs m>=1 regime!)
    n_m1 = np.clip(1.0 / epss, 15, 5000)
    ax.plot(n_m1, epss * 100.0, color="#FF4136", lw=2.0, label="$m = 1$ Phase Boundary ($N = 1/\\varepsilon$)")
    ax.text(44, 0.92, "$m = 0$ Collapse Regime\n(Sharp Ceiling $= 5.0\\%$)", color="white", fontsize=8.2, fontweight="bold", ha="center", va="center")

    # Overlay actual benchmark operating points at eps = 2%
    tab_Ns = [r["N"] for r in g4["clean"]]
    ax.scatter(tab_Ns, [2.0] * len(tab_Ns), color="#FFFFFF", edgecolor="#111111", s=32, zorder=5, label="16 Real Corpora ($\\varepsilon=2\\%$)")
    gpu_Ns = [20, 50, 100, 200, 500, 1000, 2000]
    ax.scatter(gpu_Ns, [2.0] * len(gpu_Ns), marker="^", color="#FFDC00", edgecolor="#111111", s=42, zorder=6, label="GPU Phase Sweep ($N=20..2000$)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(15, 5000)
    ax.set_ylim(0.2, 10.0)
    ax.set_xticks([20, 50, 100, 250, 500, 1000, 2500, 5000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_yticks([0.2, 0.5, 1.0, 2.0, 5.0, 10.0])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Batch Size $N$ (log scale)")
    ax.set_ylabel("Error Tolerance $\\varepsilon$ (% of batch, log scale)")
    ax.set_title("Theorem 1 Distribution-Free Operating Regimes ($\\alpha = 0.05$)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.tight_layout()
    _save(fig, "fig4_operating_regime_heatmap")


def make_fig5_ablations(abl: dict) -> None:
    """Fig 5: Theorem 2 Expected Excess Scaling, Heterogeneous Cost Ablation, & Sensitivity Sweep."""
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5))

    # Panel A: Expected Excess Scaling (Exp 4A)
    ax = axes[0]
    rows_a = abl["exp4a_expected_excess"]
    for ds, col, mk in [("DryBean", "#0072B2", "o"), ("Occupancy_1", "#009E73", "s"), ("Covertype", "#CC79A7", "^")]:
        sub = sorted([r for r in rows_a if r["dataset"] == ds], key=lambda r: r["N"])
        ax.plot([r["N"] for r in sub], [r["saved_pct"] for r in sub], "-", color=col, marker=mk, lw=1.8, ms=4.5, label=f"{ds} (max exc={max(r['mean_excess'] for r in sub):.3f})")
    ax.set_xscale("log")
    ax.set_xticks([50, 200, 500, 1000, 2000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Batch Size $N$ (log scale)")
    ax.set_ylabel("Verified Savings (%) under $\\mathbb{E}[(R-m)_+] \\leq 0.05$")
    ax.set_title("(a) Thm 2 Expected-Excess Scaling")
    ax.legend(loc="upper left", frameon=True, fontsize=7.0)

    # Panel B: Heterogeneous Cost-Aware Ablation (Exp 4B)
    ax = axes[1]
    rows_b = abl["exp4b_heterogeneous_cost"]
    x = np.arange(len(rows_b))
    w = 0.28
    ax.bar(x - w, [r["ARV_CostAware_cost_pct"] for r in rows_b], w, color=PAL["ARV_SR_Exact"], label="ARV-SR Cost-Aware")
    ax.bar(x, [r["ARV_CostBlind_cost_pct"] for r in rows_b], w, color=PAL["ARV_SR_Anytime"], alpha=0.85, label="ARV-SR Cost-Blind")
    ax.bar(x + w, [r["V21_cost_pct"] for r in rows_b], w, color=PAL["V21_StaticRanked"], label="V21 Static")
    ax.set_xticks(x)
    ax.set_xticklabels([r["dataset"].replace("_1", "") for r in rows_b], rotation=22, ha="right", fontsize=7.6)
    ax.set_ylabel("Verified Oracle Cost Savings (%)")
    ax.set_title("(b) Heterogeneous Cost-Aware Gain")
    ax.legend(loc="upper right", frameon=True, fontsize=7.0)

    # Panel C: Sensitivity Sweep (Exp 4C)
    ax = axes[2]
    rows_c = abl["exp4c_sensitivity"]
    cfgs = [(0.01, 0.05), (0.02, 0.01), (0.02, 0.05), (0.02, 0.10), (0.05, 0.05)]
    lbls = ["$\\varepsilon=1\\%$\n$\\alpha=5\\%$", "$\\varepsilon=2\\%$\n$\\alpha=1\\%$", "$\\varepsilon=2\\%$\n$\\alpha=5\\%$", "$\\varepsilon=2\\%$\n$\\alpha=10\\%$", "$\\varepsilon=5\\%$\n$\\alpha=5\\%$"]
    xc = np.arange(len(cfgs))
    wc = 0.25
    s_ex = [float(np.mean([r["methods"]["ARV_SR_Exact"]["saved_pct"] for r in rows_c if (r["eps"], r["alpha"]) == c])) for c in cfgs]
    s_an = [float(np.mean([r["methods"]["ARV_SR_Anytime"]["saved_pct"] for r in rows_c if (r["eps"], r["alpha"]) == c])) for c in cfgs]
    s_ppr = [float(np.mean([r["methods"]["Uniform_PPR"]["saved_pct"] for r in rows_c if (r["eps"], r["alpha"]) == c])) for c in cfgs]
    ax.bar(xc - wc, s_ex, wc, color=PAL["ARV_SR_Exact"], label="ARV-SR-Exact")
    ax.bar(xc, s_an, wc, color=PAL["ARV_SR_Anytime"], label="ARV-SR-Anytime")
    ax.bar(xc + wc, s_ppr, wc, color=PAL["Uniform_PPR"], label="Uniform PPR")
    ax.set_xticks(xc)
    ax.set_xticklabels(lbls, fontsize=7.4)
    ax.set_ylabel("Macro Verified Savings (%)")
    ax.set_title("(c) Sensitivity Across $(\\varepsilon, \\alpha)$")
    ax.legend(loc="upper left", frameon=True, fontsize=7.0)

    fig.tight_layout()
    _save(fig, "fig5_ablation_excess_and_costs")


def make_fig6_vlm_multimodal(g3b: dict) -> None:
    """Fig 6: Real Multimodal Vision-Language GPU Cascade (SigLIP-Base-224 -> SigLIP-Large-384)."""
    scens = g3b["scenarios"]
    scen_map = {s["scenario"]: s for s in scens}
    order = [
        "OxfordPets_37cls_InDomain",
        "PACS_Photo_InDomain",
        "PACS_Photo_to_Art",
        "PACS_Photo_to_Cartoon",
        "PACS_Photo_to_Sketch",
    ]
    short = [
        "OxfordPets\n(37-cls)",
        "PACS Photo\n(In-Domain)",
        "Photo$\\to$Art\n(36$\\times$ Shift)",
        "Photo$\\to$Cartoon\n(Shift)",
        "Photo$\\to$Sketch\n(21$\\times$ Shift)",
    ]
    x = np.arange(len(order))
    w = 0.16

    fig, ax = plt.subplots(figsize=(10.2, 3.75))
    bars_spec = [
        ("ARV_SR_Exact", -2 * w, "ARV-SR-Exact (Thm 3, Valid)"),
        ("ARV_SR_Anytime", -1 * w, "ARV-SR-Anytime (Thm 2, 0% Br.)"),
        ("V21_StaticRanked", 0.0, "Static Ranked (V21)"),
        ("SpertusStark_GlobalSM", 1 * w, "Spertus-Stark Global SM"),
        ("Uniform_PPR", 2 * w, "Uniform WoR PPR"),
        ("LTT_Calibration", 3 * w, "LTT (100% Breach on Art & Sketch)"),
    ]

    for mkey, dx, lbl in bars_spec:
        vals = [scen_map[k]["methods"][mkey]["end2end_wall_sav_pct"] for k in order]
        alpha_v = 0.90 if mkey == "LTT_Calibration" else 1.0
        hatch_v = "///" if mkey == "LTT_Calibration" else None
        ax.bar(x + dx, vals, w, color=PAL[mkey], alpha=alpha_v, hatch=hatch_v, edgecolor="#222222" if mkey == "LTT_Calibration" else "none", linewidth=0.5, label=lbl)
        if mkey == "LTT_Calibration":
            for i, k in enumerate(order):
                br = scen_map[k]["methods"][mkey]["breach_rate"]
                if br > 0.05:
                    ax.text(x[i] + dx, vals[i] + 2.0, f"BR={br:.0%}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#A93226")

    ax.set_xticks(x + 0.5 * w)
    ax.set_xticklabels(short, fontsize=8.4)
    ax.set_ylim(0, 106)
    ax.set_ylabel("Real End-to-End GPU Wall-Time Savings (%)")
    ax.set_title("Real Multimodal Vision-Language Cascade on RTX 2050 (SigLIP-Base-224 $\\rightarrow$ SigLIP-Large-384, 9.5$\\times$ Latency Ratio)")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.17), frameon=True, fontsize=7.8)
    fig.tight_layout()
    _save(fig, "fig6_vlm_multimodal_gpu")


def main():
    g3 = json.loads((HERE / "results_g3_gpu_transformer.json").read_text(encoding="utf-8"))
    g3b = json.loads((HERE / "results_g3b_vlm_multimodal.json").read_text(encoding="utf-8"))
    g4 = json.loads((HERE / "results_g4_sota_showdown.json").read_text(encoding="utf-8"))
    abl = json.loads((HERE / "results_g4_excess_and_ablation.json").read_text(encoding="utf-8"))

    make_fig1_architecture()
    make_fig2_phase_transition_gpu(g3)
    make_fig3_pareto_shift(g4)
    make_fig4_operating_regime_heatmap(g4, g3)
    make_fig5_ablations(abl)
    make_fig6_vlm_multimodal(g3b)
    print(f"All 6 figures generated successfully in {OUT_DIR}")


if __name__ == "__main__":
    main()
