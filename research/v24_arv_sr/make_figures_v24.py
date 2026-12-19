"""
research/v24_arv_sr/make_figures_v24.py

Generates publication-grade vector PDF (+ 300 dpi PNG previews) figures for the TMLR manuscript:
  MAIN BODY (4 crisp figures):
    1. figure1.pdf — Multi-modal top-to-bottom ARV-SR statistical verification architecture
    2. figure2.pdf — Two-panel technical zoom-in (Two-Stage Exact & Anytime Min-Plus DP)
    3. figure3.pdf — Clean vs. Distribution-Shift 8-method Pareto frontier
    4. figure4.pdf — Compact 2-panel real RTX 2050 GPU NLP + Multimodal VLM results
  SUPPLEMENTARY / APPENDIX (3 detailed figures):
    5. figureS1.pdf — Theorem 1 sharp operating-regime phase diagram
    6. figureS2.pdf — Full 3-panel GPU NLP phase sweep (IMDB, Yelp, SST-2)
    7. figureS3.pdf — Expected-excess scaling, cost-aware gain & sensitivity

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
from matplotlib.patches import Circle, FancyArrow, FancyBboxPatch, Polygon, Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arv_sr import sharp_ceiling_pct

OUT_DIR = Path(r"C:\Users\ASUS\.gemini\antigravity\brain\4ab14ebf-5f3d-4351-8940-1fe736ce0927\scratch\v24_apin_manuscript")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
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
    "ARV_SR_Exact": "#0072B2",
    "ARV_SR_Anytime": "#009E73",
    "V21_StaticRanked": "#E69F00",
    "SpertusStark_GlobalSM": "#CC79A7",
    "Uniform_PPR": "#666666",
    "LTT_Calibration": "#D55E00",
    "SUPG_IS": "#B2182B",
    "BARGAIN_Search": "#8C510A",
    "Ceiling": "#111111",
}

LABELS = {
    "ARV_SR_Exact": "ARV-SR-Exact (Thm 3, Ours)",
    "ARV_SR_Anytime": "ARV-SR-Anytime (Thm 2, Ours)",
    "V21_StaticRanked": "ARV-SR-Static (Single-Stage)",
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


# ---------------------------------------------------------------------------
# Minimalist crisp vector icons (inspired by clean journal schematic design)
# ---------------------------------------------------------------------------

def _draw_doc_icon(ax, cx, cy, s=0.22):
    """Minimalist document icon."""
    ax.add_patch(Rectangle((cx - s * 0.72, cy - s), s * 1.44, s * 2.0, fc="white", ec="#1A1A1A", lw=1.1, zorder=5))
    for k, y_off in enumerate([0.45, 0.1, -0.25, -0.60]):
        w = s * (0.9 if k < 3 else 0.55)
        ax.plot([cx - s * 0.45, cx - s * 0.45 + w], [cy + y_off * s, cy + y_off * s], color="#333333", lw=0.95, zorder=6)


def _draw_img_icon(ax, cx, cy, s=0.22):
    """Minimalist framed mountain/sun image icon."""
    ax.add_patch(Rectangle((cx - s * 0.95, cy - s * 0.8), s * 1.9, s * 1.6, fc="white", ec="#1A1A1A", lw=1.15, zorder=5))
    pts = [(cx - s * 0.85, cy - s * 0.72), (cx - s * 0.25, cy + s * 0.20), (cx + s * 0.15, cy - s * 0.30),
           (cx + s * 0.45, cy + s * 0.05), (cx + s * 0.85, cy - s * 0.72)]
    ax.add_patch(Polygon(pts, closed=True, fc="#1F5B78", ec="#1A1A1A", lw=0.7, zorder=6))
    ax.add_patch(Circle((cx + s * 0.48, cy + s * 0.42), s * 0.18, fc="#1A1A1A", zorder=6))


def _draw_sensor_icon(ax, cx, cy, s=0.22):
    """Minimalist waveform / tabular-sensor bars icon."""
    xs = np.linspace(cx - s * 0.9, cx + s * 0.9, 7)
    hs = [0.35, 0.75, 0.50, 1.0, 0.65, 0.85, 0.30]
    for xv, hv in zip(xs, hs):
        ax.plot([xv, xv], [cy - hv * s * 0.85, cy + hv * s * 0.85], color="#1A1A1A", lw=1.7, solid_capstyle="round", zorder=6)


def _draw_meta_icon(ax, cx, cy, s=0.22):
    """Minimalist flow/node icon."""
    ax.add_patch(Rectangle((cx - s * 0.32, cy + s * 0.40), s * 0.64, s * 0.42, fc="#1A1A1A", ec="#1A1A1A", lw=0.8, zorder=6))
    ax.add_patch(Rectangle((cx - s * 0.92, cy - s * 0.75), s * 0.64, s * 0.42, fc="#1A1A1A", ec="#1A1A1A", lw=0.8, zorder=6))
    ax.add_patch(Rectangle((cx + s * 0.28, cy - s * 0.75), s * 0.64, s * 0.42, fc="#1A1A1A", ec="#1A1A1A", lw=0.8, zorder=6))
    ax.plot([cx, cx], [cy + s * 0.40, cy - s * 0.05], color="#1A1A1A", lw=1.1, zorder=5)
    ax.plot([cx - s * 0.60, cx + s * 0.60], [cy - s * 0.05, cy - s * 0.05], color="#1A1A1A", lw=1.1, zorder=5)
    ax.plot([cx - s * 0.60, cx - s * 0.60], [cy - s * 0.05, cy - s * 0.33], color="#1A1A1A", lw=1.1, zorder=5)
    ax.plot([cx + s * 0.60, cx + s * 0.60], [cy - s * 0.05, cy - s * 0.33], color="#1A1A1A", lw=1.1, zorder=5)


def _draw_block_arrow(ax, x, y_top, y_bot, w_shaft=0.28, w_head=0.68, h_head=0.28, color="#D4D6D9"):
    """Thick clean light-grey vertical block arrow (matching Reference Image 1)."""
    y_mid = y_bot + h_head
    pts = [
        (x - w_shaft / 2, y_top),
        (x + w_shaft / 2, y_top),
        (x + w_shaft / 2, y_mid),
        (x + w_head / 2, y_mid),
        (x, y_bot),
        (x - w_head / 2, y_mid),
        (x - w_shaft / 2, y_mid),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec="none", zorder=2))


def _draw_check_icon(ax, cx, cy, s=0.22, col="#2E7D32"):
    ax.add_patch(Circle((cx, cy), s * 0.92, fc="white", ec=col, lw=1.4, zorder=5))
    ax.plot([cx - s * 0.42, cx - s * 0.10, cx + s * 0.48], [cy - s * 0.02, cy - s * 0.35, cy + s * 0.38], color=col, lw=2.0, solid_capstyle="round", zorder=6)


def _draw_mag_icon(ax, cx, cy, s=0.22, col="#1F5B78"):
    ax.add_patch(Circle((cx - s * 0.15, cy + s * 0.15), s * 0.62, fc="white", ec=col, lw=1.5, zorder=5))
    ax.plot([cx + s * 0.28, cx + s * 0.80], [cy - s * 0.28, cy - s * 0.80], color=col, lw=2.3, solid_capstyle="round", zorder=6)


def _draw_escalate_icon(ax, cx, cy, s=0.22, col="#B22222"):
    pts = [(cx, cy + s * 0.88), (cx - s * 0.85, cy - s * 0.68), (cx + s * 0.85, cy - s * 0.68)]
    ax.add_patch(Polygon(pts, closed=True, fc="white", ec=col, lw=1.4, zorder=5))
    ax.plot([cx, cx], [cy + s * 0.28, cy - s * 0.18], color=col, lw=1.8, solid_capstyle="round", zorder=6)
    ax.add_patch(Circle((cx, cy - s * 0.42), s * 0.10, fc=col, zorder=6))


# ---------------------------------------------------------------------------
# FIGURE 1: Clean Top-to-Bottom Executive Pipeline (Reference Image 1 Style!)
# ---------------------------------------------------------------------------

def make_fig1_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(10.6, 7.0))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 7.0)
    ax.axis("off")

    # 1. Top dark-grey banner ("Incoming Batch...")
    ax.add_patch(Rectangle((0.35, 6.28), 9.90, 0.52, fc="#A6A8AB", ec="none", zorder=2))
    ax.text(5.30, 6.54, "Incoming Finite Batch  ($N$ Items,  Arbitrary Shift,  Binary $\\{0,1\\}$ or Continuous $[0,1]$ Loss)", ha="center", va="center", fontsize=10.4, fontweight="bold", color="white", zorder=3)

    # 2. Four crisp top modality/input cards with minimalist vector icons
    top_cards = [
        (0.35, 2.28, "Text & NLP\nDistilBERT $\\to$ RoBERTa", _draw_doc_icon),
        (2.87, 2.34, "Vision-Language\nSigLIP-B $\\to$ SigLIP-L", _draw_img_icon),
        (5.45, 2.30, "Generative LLM\nFlan-T5-S $\\to$ L ($1\\!-\\!\\mathrm{F1}$)", _draw_meta_icon),
        (7.99, 2.26, "Tabular & Sensor\n16 Real UCI Corpora", _draw_sensor_icon),
    ]
    for x0, bw, txt, icon_fn in top_cards:
        ax.add_patch(Rectangle((x0, 5.42), bw, 0.68, fc="white", ec="#333333", lw=0.95, zorder=3))
        ax.text(x0 + 0.10, 5.76, txt, ha="left", va="center", fontsize=7.5, color="#1A1A1A", linespacing=1.28, zorder=4)
        icon_fn(ax, x0 + bw - 0.34, 5.76, s=0.19)

    # 3. Thick grey block arrow + pill badge ("Proxy Scoring & Score Stratification")
    _draw_block_arrow(ax, 5.30, 5.30, 4.42, w_shaft=0.34, w_head=0.78, h_head=0.28)
    ax.add_patch(FancyBboxPatch((3.35, 4.78), 1.65, 0.38, boxstyle="round,pad=0.04,rounding_size=0.08", fc="white", ec="#222222", lw=1.1, zorder=4))
    ax.text(4.175, 4.97, "Score Stratification", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1A1A1A", zorder=5)

    # 4. Centerpiece ARV-SR Statistical Verification Engine (Clean Block Architecture — ZERO MLP!)
    ax.add_patch(FancyBboxPatch((1.35, 2.16), 7.90, 2.20, boxstyle="round,pad=0.04,rounding_size=0.14", fc="white", ec="#1A1A1A", lw=1.6, zorder=3))
    # Top title tab inside center box
    ax.add_patch(Rectangle((1.65, 3.96), 7.30, 0.32, fc="#F4F6F7", ec="#222222", lw=0.95, zorder=4))
    ax.text(5.30, 4.12, "ARV-SR Statistical Verification Engine (Distribution-Free Finite-Batch)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#111111", zorder=5)

    # Left column: Pilot-defined Score Strata G_1 .. G_K
    ax.add_patch(FancyBboxPatch((1.55, 2.34), 1.38, 1.48, boxstyle="round,pad=0.02,rounding_size=0.07", fc="#ECEDEE", ec="#222222", lw=1.05, zorder=4))
    ax.text(2.24, 3.68, "Score Strata", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1A1A1A", zorder=5)
    strata_specs = [
        (3.32, "$G_1$ (high conf.)", "#FFFFFF", "#1E8449", "#145A32"),
        (2.94, "$G_2$ (mid conf.)", "#FFFFFF", "#1F5B78", "#1F3A52"),
        (2.56, "$G_K$ (shifted)", "#FDEDEC", "#A93226", "#78281F"),
    ]
    for sy, slbl, sfc, sec, stc in strata_specs:
        ax.add_patch(Rectangle((1.66, sy - 0.13), 1.16, 0.26, fc=sfc, ec=sec, lw=0.9, zorder=5))
        ax.text(2.24, sy, slbl, ha="center", va="center", fontsize=6.8, fontweight="bold", color=stc, zorder=6)

    # Center-Top Track: ARV-SR-Exact (Theorems 3 & 5 — Conditional Two-Stage Exact Audit)
    ax.add_patch(FancyBboxPatch((3.22, 3.16), 4.18, 0.66, boxstyle="round,pad=0.02,rounding_size=0.07", fc="#EBF5FB", ec="#0072B2", lw=1.1, zorder=4))
    ax.text(5.31, 3.70, "Track A: ARV-SR-Exact (Thms 3 & 5 — Fixed-Batch Exact)", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#005587", zorder=5)
    ex_boxes = [
        (3.32, 1.16, "Stage 1 Scout\n$Q_1$ ($\\mathcal{F}_1$)"),
        (4.70, 1.16, "Subset Select\n$A \\mid \\mathcal{F}_1$"),
        (6.08, 1.22, "Stage 2 WoR\nHyp./Hinge $Q_2$"),
    ]
    for bx, bw, btxt in ex_boxes:
        ax.add_patch(Rectangle((bx, 3.22), bw, 0.38, fc="white", ec="#0072B2", lw=0.85, zorder=5))
        ax.text(bx + bw / 2, 3.41, btxt, ha="center", va="center", fontsize=6.4, color="#111111", linespacing=1.15, zorder=6)
    ax.annotate("", xy=(4.70, 3.41), xytext=(4.48, 3.41), arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16", lw=0.95, color="#0072B2"), zorder=6)
    ax.annotate("", xy=(6.08, 3.41), xytext=(5.86, 3.41), arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16", lw=0.95, color="#0072B2"), zorder=6)

    # Center-Bottom Track: ARV-SR-Anytime (Theorems 2 & 4 — Anytime WoR Supermartingale + Min-Plus DP)
    ax.add_patch(FancyBboxPatch((3.22, 2.34), 4.18, 0.66, boxstyle="round,pad=0.02,rounding_size=0.07", fc="#EAFAF1", ec="#009E73", lw=1.1, zorder=4))
    ax.text(5.31, 2.88, "Track B: ARV-SR-Anytime (Thms 2 & 4 — Anytime Tail DP)", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#006B4F", zorder=5)
    an_boxes = [
        (3.32, 1.80, "Per-Stratum WoR\nMartingales $\\phi_{g,t}$ ($[0,1]$)"),
        (5.40, 1.90, "Interval-Env. Min-Plus DP\n$\\mathbb{E}[\\psi(L_\\tau)] \\leq \\beta$"),
    ]
    for bx, bw, btxt in an_boxes:
        ax.add_patch(Rectangle((bx, 2.40), bw, 0.38, fc="white", ec="#009E73", lw=0.85, zorder=5))
        ax.text(bx + bw / 2, 2.59, btxt, ha="center", va="center", fontsize=6.4, color="#111111", linespacing=1.15, zorder=6)
    ax.annotate("", xy=(5.40, 2.59), xytext=(5.12, 2.59), arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16", lw=0.95, color="#009E73"), zorder=6)

    # Right column: Certified Partition Output Bar
    ax.add_patch(FancyBboxPatch((7.68, 2.34), 1.38, 1.48, boxstyle="round,pad=0.02,rounding_size=0.07", fc="#1F5B78", ec="#1A1A1A", lw=1.1, zorder=4))
    ax.text(8.37, 3.63, "Certified\nPartition", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white", linespacing=1.15, zorder=5)
    out_pills = [
        (3.22, "$Q$ (Audited)", "#EBF5FB", "#005587"),
        (2.86, "$S^*$ (Released)", "#EAFAF1", "#145A32"),
        (2.50, "$S^c$ (Escalated)", "#FDEDEC", "#78281F"),
    ]
    for oy, olbl, ofc, otc in out_pills:
        ax.add_patch(Rectangle((7.78, oy - 0.12), 1.18, 0.24, fc=ofc, ec="#1A1A1A", lw=0.75, zorder=5))
        ax.text(8.37, oy, olbl, ha="center", va="center", fontsize=6.6, fontweight="bold", color=otc, zorder=6)

    # Clean connectors between Strata -> Tracks -> Certified Partition
    for ty, col in [(3.48, "#0072B2"), (2.66, "#009E73")]:
        ax.annotate("", xy=(3.22, ty), xytext=(2.94, ty), arrowprops=dict(arrowstyle="-|>,head_length=0.36,head_width=0.18", lw=1.2, color=col), zorder=6)
        ax.annotate("", xy=(7.68, ty), xytext=(7.41, ty), arrowprops=dict(arrowstyle="-|>,head_length=0.36,head_width=0.18", lw=1.2, color=col), zorder=6)

    # 5. Three thick grey block arrows down + central pill ("3-Action Selective Output")
    action_xs = [1.85, 5.30, 8.75]
    for ax_x in action_xs:
        _draw_block_arrow(ax, ax_x, 2.04, 1.18, w_shaft=0.30, w_head=0.68, h_head=0.25)

    ax.add_patch(FancyBboxPatch((3.95, 1.56), 2.70, 0.36, boxstyle="round,pad=0.04,rounding_size=0.08", fc="white", ec="#222222", lw=1.05, zorder=5))
    ax.text(5.30, 1.74, "3-Action Selective Decision", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1A1A1A", zorder=6)

    # 6. Three crisp bottom action cards (generous icon breathing room!)
    bottom_cards = [
        (0.35, 3.00, "#1F5B78", "Action 1: Audit & Rectify ($Q$)", "Query Oracle on sample $Q$\nRectify $\\Rightarrow$ 0 residual error", _draw_mag_icon),
        (3.80, 3.00, "#2E7D32", "Action 2: Selective Release ($S^*$)", "Release proxy UNQUERIED\nCertified $R(S^*) \\leq m$ (at $\\alpha$)", _draw_check_icon),
        (7.25, 3.00, "#B22222", "Action 3: Selective Escalate ($S^c$)", "Route poisoned strata to Oracle\nZero drag on clean subset $S^*$", _draw_escalate_icon),
    ]
    for x0, bw, ec, title, body, icon_fn in bottom_cards:
        ax.add_patch(Rectangle((x0, 0.16), bw, 0.94, fc="white", ec=ec, lw=1.25, zorder=3))
        ax.text(x0 + 0.12, 0.96, title, ha="left", va="top", fontsize=7.9, fontweight="bold", color=ec, zorder=4)
        ax.text(x0 + 0.12, 0.64, body, ha="left", va="top", fontsize=7.3, color="#222222", linespacing=1.30, zorder=4)
        icon_fn(ax, x0 + bw - 0.34, 0.48, s=0.20, col=ec)

    _save(fig, "figure1")


# ---------------------------------------------------------------------------
# FIGURE 2: Two-Panel Mechanism Zoom-In (Reference Image 2 Style!)
# ---------------------------------------------------------------------------

def make_fig2_mechanism_zoom() -> None:
    fig, ax = plt.subplots(figsize=(11.4, 4.35))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    # === LEFT PANEL FRAME (Macro Two-Stage Exact Controller) ===
    ax.add_patch(Rectangle((0.12, 3.85), 5.38, 0.38, fc="#C6C8CA", ec="#1A1A1A", lw=1.0, zorder=2))
    ax.text(2.81, 4.04, "Two-Stage Conditional Exact Controller (ARV-SR-Exact)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#111111", zorder=3)
    ax.add_patch(Rectangle((0.12, 0.12), 5.38, 3.73, fc="white", ec="#1F3A52", lw=1.1, ls="--", zorder=1))

    # Column stage headers inside Left Panel (matching Reference Image 2's Input | Hidden Layers | Output)
    hdrs = [
        (0.28, 0.95, "Batch $[N]$"),
        (1.42, 1.15, "Stage 1 Scout"),
        (2.76, 1.25, "Subset $A \\mid \\mathcal{F}_1$"),
        (4.20, 1.14, "Stage 2 Audit"),
    ]
    for hx, hw, htxt in hdrs:
        ax.add_patch(Rectangle((hx, 3.32), hw, 0.34, fc="#D0D2D4", ec="#222222", lw=0.85, zorder=2))
        ax.text(hx + hw / 2, 3.49, htxt, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#111111", zorder=3)

    # Batch input box
    ax.add_patch(Rectangle((0.28, 1.55), 0.95, 0.85, fc="white", ec="#1A1A1A", lw=1.1, zorder=3))
    ax.text(0.755, 1.98, "Proxy\nScores $s_i$\nCosts $w_i$", ha="center", va="center", fontsize=7.8, color="#111111", zorder=4)

    # Hexagon helper (matching Reference Image 2's hexagonal neurons!)
    def draw_hex(cx, cy, w, h, label, fc="white", ec="#1A1A1A", text_col="#111111", fs=7.2):
        dx = w * 0.18
        pts = [(cx - w/2, cy), (cx - w/2 + dx, cy + h/2), (cx + w/2 - dx, cy + h/2),
               (cx + w/2, cy), (cx + w/2 - dx, cy - h/2), (cx - w/2 + dx, cy - h/2)]
        ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=1.05, zorder=3))
        ax.text(cx, cy, label, ha="center", va="center", fontsize=fs, color=text_col, fontweight="bold" if ec != "#1A1A1A" else "normal", zorder=4)

    # Stage 1 hexagons (Strata G_1, G_2, G_K)
    s1_ys = [2.75, 1.98, 1.05]
    s1_lbls = ["$G_1$: clean\n$h_1 / n_1 \\approx 0$", "$G_2$: clean\n$h_2 / n_2$ low", "$G_K$: shifted\n$h_K / n_K$ high"]
    s1_cols = [("#FFFFFF", "#1A1A1A"), ("#FFFFFF", "#1A1A1A"), ("#FDEDEC", "#A93226")]
    for y, lb, (fc, ec) in zip(s1_ys, s1_lbls, s1_cols):
        draw_hex(2.00, y, 1.12, 0.56, lb, fc=fc, ec=ec, text_col=ec, fs=6.8)
        ax.annotate("", xy=(1.44, y), xytext=(1.23, 1.98), arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.2", lw=0.95, color="#222222"), zorder=2)

    # Subset A selection box (takes G_1 & G_2; skips/escalates G_K!)
    draw_hex(3.38, 2.36, 1.20, 0.72, "Optimal $A$\nordered by\n$(1-s_i)/w_i$", fc="#EBF5FB", ec="#0072B2", text_col="#005587", fs=7.0)
    ax.annotate("", xy=(2.78, 2.50), xytext=(2.56, 2.75), arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.2", lw=1.0, color="#0072B2"), zorder=2)
    ax.annotate("", xy=(2.78, 2.22), xytext=(2.56, 1.98), arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.2", lw=1.0, color="#0072B2"), zorder=2)

    # Escalate box for poisoned G_K
    ax.add_patch(Rectangle((2.82, 0.68), 1.12, 0.64, fc="#FDEDEC", ec="#A93226", lw=1.05, zorder=3))
    ax.text(3.38, 1.00, "Escalate $A^c$\nto Oracle\n(0 residual)", ha="center", va="center", fontsize=6.9, color="#78281F", fontweight="bold", zorder=4)
    ax.annotate("", xy=(2.82, 1.05), xytext=(2.56, 1.05), arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.2", lw=1.0, color="#A93226"), zorder=2)

    # Stage 2 box
    ax.add_patch(Rectangle((4.22, 1.85), 1.10, 1.02, fc="#EAFAF1", ec="#1E8449", lw=1.15, zorder=3))
    ax.text(4.77, 2.36, "WoR $Q_2 \\subset A$\nQuota $q_2$ at\nFULL $\\alpha$\nRelease $U$", ha="center", va="center", fontsize=7.2, color="#145A32", fontweight="bold", zorder=4)
    ax.annotate("", xy=(4.22, 2.36), xytext=(3.98, 2.36), arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.2", lw=1.1, color="#1E8449"), zorder=2)

    # Bottom annotation inside Left Panel
    ax.text(2.81, 0.34, "Conditioned on $\\mathcal{F}_1 = \\sigma(Q_1, f_{Q_1})$:  zero $2^K$ union bound!", ha="center", va="center", fontsize=7.6, style="italic", color="#1F3A52", fontweight="bold")

    # === RIGHT PANEL FRAME (Mathematical Zoom-In: Exact Certificates — Reference Image 2 Style!) ===
    ax.add_patch(Rectangle((5.72, 3.85), 5.56, 0.38, fc="#C6C8CA", ec="#1A1A1A", lw=1.0, zorder=2))
    ax.text(8.50, 4.04, "Zoom-In: Exact Finite-Batch Certificates (Theorems 2 & 3)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#111111", zorder=3)
    ax.add_patch(Rectangle((5.72, 0.12), 5.56, 3.73, fc="white", ec="#1F3A52", lw=1.1, ls="--", zorder=1))

    # --- Top Zoom-In: Theorem 2 Anytime DP Operator (exact Reference Image 2 "Neuron" layout!) ---
    # Left input boxes phi_1, phi_2, phi_K
    in_ys = [3.34, 2.86, 2.22]
    in_lbls = ["$\\phi_1$", "$\\phi_2$", "$\\phi_K$"]
    in_ws = ["$r_1$", "$r_2$", "$r_K$"]
    ax.text(6.05, 2.55, "$\\vdots$", ha="center", va="center", fontsize=10, color="#333333")
    for y, lb, wlb in zip(in_ys, in_lbls, in_ws):
        ax.add_patch(Rectangle((5.88, y - 0.16), 0.36, 0.32, fc="white", ec="#1A1A1A", lw=0.95, zorder=3))
        ax.text(6.06, y, lb, ha="center", va="center", fontsize=8.0, zorder=4)
        ax.annotate("", xy=(7.02, 2.82 + (y - 2.82) * 0.45), xytext=(6.24, y),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.18", lw=0.9, color="#222222"), zorder=2)
        ax.text(6.58, y + (0.09 if y > 2.5 else -0.10), wlb, ha="center", va="center", fontsize=7.6, color="#333333")

    # Outer Hexagon container (matching Reference Image 2's hexagon housing the circle + operator squares!)
    hex_pts = [(6.90, 2.82), (7.18, 3.42), (9.42, 3.42), (9.68, 2.82), (9.42, 2.22), (7.18, 2.22)]
    ax.add_patch(Polygon(hex_pts, closed=True, fc="white", ec="#1A1A1A", lw=1.15, zorder=2))

    # Shaded grey summation circle inside hexagon
    ax.add_patch(Circle((7.82, 2.82), 0.50, fc="#B8BDC2", ec="#1A1A1A", lw=1.0, zorder=3))
    ax.text(7.82, 2.82, "$\\min_{\\sum r_g \\geq k}$\n$\\sum_g \\phi_g(r_g)$", ha="center", va="center", fontsize=7.6, color="#111111", linespacing=1.15, zorder=4)

    # Two grey operator squares inside hexagon (e^{-E} and \Delta\psi)
    ax.add_patch(Rectangle((8.50, 2.66), 0.36, 0.32, fc="#9FA4AA", ec="#1A1A1A", lw=0.9, zorder=3))
    ax.text(8.68, 2.82, "$e^{-E}$", ha="center", va="center", fontsize=7.6, color="#111111", zorder=4)
    ax.add_patch(Rectangle((9.04, 2.66), 0.38, 0.32, fc="#9FA4AA", ec="#1A1A1A", lw=0.9, zorder=3))
    ax.text(9.23, 2.82, "$\\Delta\\psi$", ha="center", va="center", fontsize=7.6, color="#111111", zorder=4)

    ax.annotate("", xy=(8.50, 2.82), xytext=(8.32, 2.82), arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.16", lw=0.9, color="#1A1A1A"), zorder=4)
    ax.annotate("", xy=(9.04, 2.82), xytext=(8.86, 2.82), arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.16", lw=0.9, color="#1A1A1A"), zorder=4)

    # Output arrow & Theorem 2 bound
    ax.annotate("", xy=(10.95, 2.82), xytext=(9.42, 2.82), arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", lw=1.1, color="#1A1A1A"), zorder=4)
    ax.text(10.35, 3.04, "Thm 2 Cert.", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#006B4F")
    ax.text(10.42, 2.48, "$\\mathbb{E}[\\psi(R_\\tau)] \\leq \\beta$", ha="center", va="center", fontsize=8.5, color="#111111")

    # Subtle grey callout leader lines (generous spacing, zero text collision!)
    ax.plot([7.82, 7.55], [3.28, 3.63], color="#888888", lw=0.7, zorder=4)
    ax.text(7.50, 3.66, "$O(|S|\\cdot m^2)$ Min-Plus DP", ha="center", va="center", fontsize=7.2, color="#333333")
    ax.plot([8.72, 9.55], [2.98, 3.60], color="#888888", lw=0.7, zorder=4)
    ax.text(9.62, 3.62, "Tail Cap $C$", ha="left", va="center", fontsize=7.2, color="#333333")

    # Subtle divider line between Thm 2 zoom-in and Thm 3 rank-crossing zoom-in
    ax.plot([5.88, 11.12], [1.94, 1.94], color="#CCCCCC", lw=0.9, ls=":", zorder=2)

    # --- Bottom Zoom-In: Theorem 3 Exact Stage-2 Rank-Crossing Tape along pi_A ---
    ax.text(5.90, 1.72, "Stage 2 Ordered Tape $\\pi_A$  (sorted ascending by $(1-s_i)/w_i$):", ha="left", va="center", fontsize=7.8, fontweight="bold", color="#005587")

    # Draw 12 discrete cells representing ordered tape A
    cell_x0, cell_y, cw, ch = 5.95, 1.12, 0.36, 0.38
    cell_states = ["U", "U", "Q0", "U", "Q1", "U", "Q0", "Q1*", "E", "E", "E", "E"]
    for ci, st in enumerate(cell_states):
        cx = cell_x0 + ci * cw
        if st == "U":
            fc, ec, txt, tc = "#EAFAF1", "#1E8449", "$U$", "#145A32"
        elif st == "Q0":
            fc, ec, txt, tc = "#EBF5FB", "#0072B2", "$0$", "#005587"
        elif st == "Q1":
            fc, ec, txt, tc = "#FEF9E7", "#B7950B", "$1$", "#7D6608"
        elif st == "Q1*":
            fc, ec, txt, tc = "#FADBD8", "#C0392B", "$1^*$", "#922B21"
        else:
            fc, ec, txt, tc = "#F2F3F4", "#7F8C8D", "$E$", "#566573"
        ax.add_patch(Rectangle((cx, cell_y), cw - 0.03, ch, fc=fc, ec=ec, lw=0.95, zorder=3))
        ax.text(cx + (cw - 0.03) / 2, cell_y + ch / 2, txt, ha="center", va="center", fontsize=7.2, color=tc, fontweight="bold", zorder=4)

    # Stop rank callout & exact hypergeometric equation (zero overlap!)
    stop_x = cell_x0 + 7 * cw + (cw - 0.03) / 2
    ax.annotate("Stop $r_{\\mathrm{stop}}$\n($(q_2+1)$-st hit)", xy=(stop_x, cell_y), xytext=(10.22, 0.58),
                ha="center", va="center", fontsize=7.1, color="#922B21", fontweight="bold",
                arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.18", lw=0.95, color="#C0392B"), zorder=5)

    # Exact Thm 3 formula box on bottom-left (compact, crisp breathing room before Stop label)
    ax.add_patch(FancyBboxPatch((5.92, 0.25), 3.35, 0.64, boxstyle="round,pad=0.04,rounding_size=0.06", fc="#F8F9FA", ec="#0072B2", lw=0.95, zorder=3))
    ax.text(7.595, 0.57, "$\\mathbb{P}_f(R_{\\mathrm{tot}} > m \\mid \\mathcal{F}_1) \\leq \\mathbb{P}(\\mathrm{Hyp}(L, m{+}1{+}q_2, b_2) \\leq q_2) \\leq \\alpha$", ha="center", va="center", fontsize=6.7, color="#111111", zorder=4)

    _save(fig, "figure2")


# ---------------------------------------------------------------------------
# FIGURE 3: Clean vs Shift Two-Axis Pareto Frontier (Main Body)
# ---------------------------------------------------------------------------

def make_fig3_pareto_shift(g4: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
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
        "V21_StaticRanked": "ARV-SR-Static",
        "SpertusStark_GlobalSM": "Spertus-Stark",
        "Uniform_PPR": "PPR",
        "LTT_Calibration": "LTT",
        "SUPG_IS": "SUPG",
        "BARGAIN_Search": "BARGAIN",
    }
    pos_clean = {
        "LTT_Calibration": (0.125, 52.0),
        "V21_StaticRanked": (0.125, 47.0),
        "ARV_SR_Exact": (0.125, 42.0),
        "SUPG_IS": (0.125, 37.0),
        "BARGAIN_Search": (0.125, 32.0),
        "ARV_SR_Anytime": (0.125, 27.0),
        "SpertusStark_GlobalSM": (0.125, 22.0),
        "Uniform_PPR": (0.125, 17.0),
    }
    pos_shift = {
        "LTT_Calibration": (0.60, 52.5),
        "ARV_SR_Exact": (0.20, 29.5),
        "ARV_SR_Anytime": (0.20, 22.5),
        "V21_StaticRanked": (0.20, 16.5),
        "SpertusStark_GlobalSM": (0.20, 11.5),
        "Uniform_PPR": (0.20, 7.0),
        "SUPG_IS": (0.50, 9.5),
        "BARGAIN_Search": (0.20, 2.8),
    }
    configs = [
        (axes[0], g4["clean_macro"], "Clean Regime (16 Real Corpora)", 0.30, pos_clean, (0.056, 6.0)),
        (axes[1], g4["shift_macro"], "Distribution-Shift Regime (10 Shifted Batches)", 0.90, pos_shift, (0.068, 43.0)),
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
                f"{short_lbl[mname]} ({sy:.1f}%)", xy=(bx, sy), xytext=(tx, ty),
                fontsize=7.6, fontweight="bold" if "ARV_SR" in mname else "normal",
                color=PAL[mname], ha=ha, va="center",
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
    _save(fig, "figure3")


# ---------------------------------------------------------------------------
# FIGURE 4: Compact 2-Panel Real RTX 2050 Hardware Results (NLP + VLM)
# ---------------------------------------------------------------------------

def make_fig4_gpu_nlp_and_vlm(g3: dict, g3b: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.85), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left Panel: Real GPU NLP Phase Transition (IMDB, N = 20 -> 2000)
    ax = axes[0]
    rows = sorted([r for r in g3["phase_transition"] if r["dataset"] == "IMDB"], key=lambda r: r["N"])
    Ns = np.array([r["N"] for r in rows])
    ax.plot(Ns, [r["ceiling_pct"] for r in rows], "--", color=PAL["Ceiling"], lw=1.6, marker="s", ms=3.5, label="Thm 1 Sharp Ceiling")
    ax.plot(Ns, [r["ARV_SR_Exact_calls"] for r in rows], "-", color=PAL["ARV_SR_Exact"], lw=2.0, marker="o", ms=4.5, label="ARV-SR-Exact (Oracle Calls)")
    ax.plot(Ns, [r["ARV_SR_Exact_wall"] for r in rows], "-", color=PAL["ARV_SR_Anytime"], lw=1.8, marker="^", ms=4.5, label="ARV-SR-Exact (Real GPU Wall-Time)")
    ax.plot(Ns, [r["V21_Static_calls"] for r in rows], ":", color=PAL["V21_StaticRanked"], lw=1.6, marker="d", ms=3.5, label="ARV-SR-Static")
    ax.plot(Ns, [r["Uniform_PPR_calls"] for r in rows], "-.", color=PAL["Uniform_PPR"], lw=1.4, marker="v", ms=3.5, label="Uniform PPR")
    ax.axvspan(15, 38, color="#FADBD8", alpha=0.40)
    ax.text(24.5, 43, "$m = 0$\nCollapse", fontsize=7.4, ha="center", color="#922B21", fontweight="bold")
    ax.set_xscale("log")
    ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(-10, 96)
    ax.set_xlabel("Batch Size $N$ (log scale)")
    ax.set_ylabel("Verified Savings (%)")
    ax.set_title("(a) GPU NLP Phase Sweep (IMDB: DistilBERT $\\to$ RoBERTa)", fontsize=9.4)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.9)

    # Right Panel: Real Multimodal VLM Cascade (SigLIP-Base-224 -> SigLIP-Large-384)
    ax2 = axes[1]
    scen_map = {s["scenario"]: s for s in g3b["scenarios"]}
    order = ["OxfordPets_37cls_InDomain", "PACS_Photo_InDomain", "PACS_Photo_to_Art", "PACS_Photo_to_Cartoon", "PACS_Photo_to_Sketch"]
    short = ["OxfordPets\n(37-cls)", "PACS\nPhoto", "Photo$\\to$Art\n(36$\\times$ Shift)", "Photo$\\to$\nCartoon", "Photo$\\to$Sketch\n(21$\\times$ Shift)"]
    x = np.arange(len(order))
    w = 0.16
    bars_spec = [
        ("ARV_SR_Exact", -2 * w, "ARV-SR-Exact (Valid)"),
        ("ARV_SR_Anytime", -1 * w, "ARV-SR-Anytime (0% Br.)"),
        ("V21_StaticRanked", 0.0, "ARV-SR-Static (Valid)"),
        ("SpertusStark_GlobalSM", 1 * w, "Spertus-Stark SM"),
        ("Uniform_PPR", 2 * w, "Uniform PPR"),
        ("LTT_Calibration", 3 * w, "LTT (100% Br. Art/Sketch)"),
    ]
    for mkey, dx, lbl in bars_spec:
        vals = [scen_map[k]["methods"][mkey]["end2end_wall_sav_pct"] for k in order]
        hatch_v = "///" if mkey == "LTT_Calibration" else None
        ax2.bar(x + dx, vals, w, color=PAL[mkey], alpha=0.90 if hatch_v else 1.0, hatch=hatch_v, edgecolor="#222222" if hatch_v else "none", linewidth=0.5, label=lbl)
        if mkey == "LTT_Calibration":
            for i, k in enumerate(order):
                br = scen_map[k]["methods"][mkey]["breach_rate"]
                if br > 0.05:
                    ax2.text(x[i] + dx, vals[i] + 2.0, f"BR={br:.0%}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#A93226")
    ax2.set_xticks(x + 0.5 * w)
    ax2.set_xticklabels(short, fontsize=7.6)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("End-to-End GPU Wall-Time Savings (%)")
    ax2.set_title("(b) Multimodal VLM Cascade (SigLIP-B $\\to$ SigLIP-L, 9.5$\\times$)", fontsize=9.4)
    ax2.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.19), frameon=True, fontsize=7.0)

    fig.tight_layout(w_pad=2.2)
    _save(fig, "figure4")


def make_fig5_generative_llm(g3c: dict) -> None:
    """
    Main Figure 5: Continuous-Loss Generative LLM Cascade (Theorems 4 & 5)
      (a) Real GPU Flan-T5-Small (77M) -> Flan-T5-Large (783M) continuous 1-F1 loss across 4 scenarios
      (b) Exact Hinge-Hypergeometric continuous quota tightness vs Binary Exact & Chernoff bounds
    """
    from scipy.stats import hypergeom
    from scipy.optimize import minimize_scalar
    from arv_sr_continuous import exact_continuous_quota

    scens = {s["scenario"]: s for s in g3c["scenarios"]}
    order = ["SQuAD_InDomain", "SQuAD_MidHallucination", "SQuAD_TopHallucination", "SQuAD_to_AdversarialQA"]
    short = ["SQuAD\n(In-Domain)", "SQuAD\n(Mid-Shift)", "SQuAD\n(Top-Halluc.)", "SQuAD$\\to$AdvQA\n(5$\\times$ Shift)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.65), gridspec_kw={"width_ratios": [1.38, 1.0]})

    x = np.arange(len(order))
    w = 0.135
    bars = [
        ("ARV_SR_Exact_Cont", "ARV-SR-Exact-Cont (Thm 5)", PAL["ARV_SR_Exact"], None, -2.5 * w),
        ("ARV_SR_Anytime_Cont", "ARV-SR-Anytime-Cont (Thm 4)", PAL["ARV_SR_Anytime"], None, -1.5 * w),
        ("ARV_SR_Static_Cont", "ARV-SR-Static-Cont", PAL["V21_StaticRanked"], None, -0.5 * w),
        ("Binary_Naive_ARV_Exact", "Binary Naive ($\\mathbf{1}\\{\\ell_i>0\\}$)", "#7F8C8D", "//", 0.5 * w),
        ("Cont_SpertusStark_Global", "Cont. Spertus-Stark SM", PAL["SpertusStark_GlobalSM"], None, 1.5 * w),
        ("Cont_LTT_Calib", "Cont. LTT (100% Br. Shift)", PAL["LTT_Calibration"], "xx", 2.5 * w),
    ]
    for mkey, lbl, col, hatch, dx in bars:
        vals = [scens[k]["methods"][mkey]["saved_calls_pct"] for k in order]
        kw = {"hatch": hatch, "edgecolor": "#111111", "linewidth": 0.6} if hatch else {}
        ax1.bar(x + dx, vals, w, color=col, label=lbl, **kw)
        if mkey == "Cont_LTT_Calib":
            for i, k in enumerate(order):
                br = scens[k]["methods"][mkey]["breach_rate"]
                if br > 0.05:
                    ax1.text(x[i] + dx, vals[i] + 1.0, f"BR={br:.0%}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#A93226")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short, fontsize=7.6)
    ax1.set_ylim(0, 46)
    ax1.set_ylabel("Verified Oracle Call Savings (%)")
    ax1.set_title("(a) Real GPU Generative QA Cascade (Flan-T5-S $\\to$ L, $1\\!-\\!\\mathrm{F1}$)", fontsize=9.2)
    ax1.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.20), frameon=True, fontsize=6.8)

    # Panel (b): Quota tightness comparison at L=1500, B=75 (eps=5%), alpha=0.05
    L_ref, B_ref, alpha_ref = 1500, 75.0, 0.05
    fracs = np.array([0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25])
    q_bin, q_hinge, q_chern = [], [], []

    def _chernoff_hyp(L, K, b, tau):
        xs = np.arange(max(0, b - (L - K)), min(b, K) + 1)
        pmf = hypergeom.pmf(xs, L, K, b)
        if b * K / L <= tau:
            return 1.0
        def obj(th):
            z = th * (tau - xs)
            m = np.max(z)
            return m + np.log(np.sum(pmf * np.exp(z - m)))
        res = minimize_scalar(obj, bounds=(1e-6, 40.0), method="bounded")
        return float(min(1.0, np.exp(res.fun)))

    for fr in fracs:
        b = int(round(fr * L_ref))
        qb = 0
        for q in range(b + 1):
            if hypergeom.cdf(q, L_ref, int(B_ref) + 1 + q, b) <= alpha_ref:
                qb = q + 1
            else:
                break
        q_bin.append(qb)
        cs = exact_continuous_quota(L_ref, B_ref, b, alpha_ref, tol=0.01)
        q_hinge.append(cs + 1.0 if cs > 0 else (0.0 if cs < 0 else 0.0))
        # Chernoff c* + 1
        lo, hi = 0.0, float(b)
        if _chernoff_hyp(L_ref, int(B_ref), b, 1.0) > alpha_ref:
            q_chern.append(0.0)
        else:
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                if _chernoff_hyp(L_ref, int(B_ref + mid), b, mid + 1.0) <= alpha_ref:
                    lo = mid
                else:
                    hi = mid
            q_chern.append(lo + 1.0)

    ax2.plot(fracs * 100, q_bin, "--s", color=PAL["Ceiling"], lw=1.6, ms=4.2, label="Binary Exact $q_2+1$ (Thm 3, $\\{0,1\\}$ only)")
    ax2.plot(fracs * 100, q_hinge, "-o", color=PAL["ARV_SR_Exact"], lw=2.1, ms=4.8, label="Hinge-Hyp. $c^*\\!+\\!1$ (Thm 5, all $[0,1]^N$)")
    ax2.plot(fracs * 100, q_chern, ":^", color=PAL["LTT_Calibration"], lw=1.6, ms=4.5, label="Chernoff-Hyp. Bound (all $[0,1]^N$)")
    ax2.fill_between(fracs * 100, q_chern, q_hinge, color="#D6EAF8", alpha=0.45)
    ax2.annotate(
        "Hinge Convex-Order\nTightness Gain",
        xy=(19.2, 8.6),
        xytext=(20.4, 3.6),
        fontsize=7.1,
        color="#005587",
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", lw=1.0, color="#005587"),
    )
    ax2.set_xlabel("Stage-2 Audit Fraction $b_2 / L$ (%)")
    ax2.set_ylabel("Valid Stopping Threshold ($c^*+1$)")
    ax2.set_title("(b) Thm 5 Continuous Quota Tightness ($L=1500, \\varepsilon=5\\%$)", fontsize=9.2)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.8)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "figure5")


# ---------------------------------------------------------------------------
# SUPPLEMENTARY / APPENDIX FIGURES (S1, S2, S3)
# ---------------------------------------------------------------------------

def make_figS1_heatmap(g4: dict) -> None:
    Ns = np.geomspace(15, 5000, 120)
    epss = np.geomspace(0.002, 0.10, 90)
    Z = np.zeros((len(epss), len(Ns)), dtype=np.float64)
    for i, ep in enumerate(epss):
        for j, n_val in enumerate(Ns):
            ni = int(round(n_val))
            Z[i, j] = sharp_ceiling_pct(ni, int(math.floor(ep * ni)), alpha=0.05)

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    cf = ax.contourf(Ns, epss * 100.0, Z, levels=np.linspace(0, 100, 21), cmap="viridis")
    cs = ax.contour(Ns, epss * 100.0, Z, levels=[15, 25, 50, 75, 90], colors="white", linewidths=1.1, linestyles="--")
    ax.clabel(cs, fmt="%d%%", fontsize=8.0, inline=True)
    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label("Theorem 1 Sharp Savings Ceiling (%)", fontsize=9.0)

    n_m1 = np.clip(1.0 / epss, 15, 5000)
    ax.plot(n_m1, epss * 100.0, color="#FF4136", lw=2.0, label="$m = 1$ Phase Boundary ($N = 1/\\varepsilon$)")
    ax.text(44, 0.92, "$m = 0$ Collapse Regime\n(Sharp Ceiling $= 5.0\\%$)", color="white", fontsize=8.2, fontweight="bold", ha="center", va="center")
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
    _save(fig, "figureS1")


def make_figS2_gpu_nlp_full(g3: dict) -> None:
    phase = g3["phase_transition"]
    scens = g3["scenarios"]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.7), gridspec_kw={"width_ratios": [1.08, 1.08, 1.30]})
    for idx, (ax, ds) in enumerate(zip(axes[:2], ["IMDB", "Yelp"])):
        rows = sorted([r for r in phase if r["dataset"] == ds], key=lambda r: r["N"])
        Ns = np.array([r["N"] for r in rows])
        ax.plot(Ns, [r["ceiling_pct"] for r in rows], "--", color=PAL["Ceiling"], lw=1.6, marker="s", ms=3.5, label="Thm 1 Sharp Ceiling")
        ax.plot(Ns, [r["ARV_SR_Exact_calls"] for r in rows], "-", color=PAL["ARV_SR_Exact"], lw=2.0, marker="o", ms=4.5, label="ARV-SR-Exact (Oracle Calls)")
        ax.plot(Ns, [r["ARV_SR_Exact_wall"] for r in rows], "-", color=PAL["ARV_SR_Anytime"], lw=1.8, marker="^", ms=4.5, label="ARV-SR-Exact (Real GPU Wall-Time)")
        ax.plot(Ns, [r["V21_Static_calls"] for r in rows], ":", color=PAL["V21_StaticRanked"], lw=1.6, marker="d", ms=3.5, label="ARV-SR-Static")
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
    ax3.bar(x, v21_wall, w, color=PAL["V21_StaticRanked"], label="ARV-SR-Static (Valid)")
    ax3.bar(x + w, ltt_wall, w, color=PAL["LTT_Calibration"], alpha=0.88, label="LTT (Calibration Split)")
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
    _save(fig, "figureS2")


def make_figS3_ablations(abl: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5))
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

    ax = axes[1]
    rows_b = abl["exp4b_heterogeneous_cost"]
    x = np.arange(len(rows_b))
    w = 0.28
    ax.bar(x - w, [r["ARV_CostAware_cost_pct"] for r in rows_b], w, color=PAL["ARV_SR_Exact"], label="ARV-SR Cost-Aware")
    ax.bar(x, [r["ARV_CostBlind_cost_pct"] for r in rows_b], w, color=PAL["ARV_SR_Anytime"], alpha=0.85, label="ARV-SR Cost-Blind")
    ax.bar(x + w, [r["V21_cost_pct"] for r in rows_b], w, color=PAL["V21_StaticRanked"], label="ARV-SR-Static")
    ax.set_xticks(x)
    ax.set_xticklabels([r["dataset"].replace("_1", "") for r in rows_b], rotation=22, ha="right", fontsize=7.6)
    ax.set_ylabel("Verified Oracle Cost Savings (%)")
    ax.set_title("(b) Heterogeneous Cost-Aware Gain")
    ax.legend(loc="upper right", frameon=True, fontsize=7.0)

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
    _save(fig, "figureS3")


def main():
    g3 = json.loads((HERE / "results_g3_gpu_transformer.json").read_text(encoding="utf-8"))
    g3b = json.loads((HERE / "results_g3b_vlm_multimodal.json").read_text(encoding="utf-8"))
    g3c = json.loads((HERE / "results_g3c_generative_llm.json").read_text(encoding="utf-8"))
    g4 = json.loads((HERE / "results_g4_sota_showdown.json").read_text(encoding="utf-8"))
    abl = json.loads((HERE / "results_g4_excess_and_ablation.json").read_text(encoding="utf-8"))

    # 5 Main Body Figures
    make_fig1_pipeline()
    make_fig2_mechanism_zoom()
    make_fig3_pareto_shift(g4)
    make_fig4_gpu_nlp_and_vlm(g3, g3b)
    make_fig5_generative_llm(g3c)

    # 3 Supplementary / Appendix Figures
    make_figS1_heatmap(g4)
    make_figS2_gpu_nlp_full(g3)
    make_figS3_ablations(abl)
    print(f"All 5 main + 3 supplementary figures generated in {OUT_DIR}")


if __name__ == "__main__":
    main()
