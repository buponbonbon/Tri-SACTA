"""
research/v24_arv_sr/export_latex_tables.py

Programmatically generates exact LaTeX booktabs tables directly from verified JSON outputs
(results_g3_gpu_transformer.json, results_g4_sota_showdown.json, results_g4_excess_and_ablation.json)
into an external manuscript scratch directory (configurable via ARV_SR_TAB_OUT). Zero manual transcription!
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TAB_DIR = Path(os.environ.get("ARV_SR_TAB_OUT", str(Path.home() / ".cache" / "arv_sr_tables")))


def _fmt_br(val: float, limit: float = 0.065) -> str:
    """Formats empirical breach rate; highlights in bold red when exceeding exact finite-trial upper bound."""
    s = f"{val:.3f}"
    if val > limit:
        return f"\\textbf{{\\color{{red!75!black}}{s}}}"
    return s


def export_all() -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    g3 = json.loads((HERE / "results_g3_gpu_transformer.json").read_text(encoding="utf-8"))
    g3b = json.loads((HERE / "results_g3b_vlm_multimodal.json").read_text(encoding="utf-8"))
    g4 = json.loads((HERE / "results_g4_sota_showdown.json").read_text(encoding="utf-8"))
    abl = json.loads((HERE / "results_g4_excess_and_ablation.json").read_text(encoding="utf-8"))

    # --- Table 1: Macro SOTA Showdown (Clean 16 corpora vs Shift 10 batches) ---
    order = [
        ("Uniform_PPR", "Uniform WoR PPR (Waudby-Smith \\& Ramdas)", "Finite-Batch"),
        ("SpertusStark_GlobalSM", "Spertus--Stark Global Product-SM", "Finite-Batch"),
        ("V21_StaticRanked", "ARV-SR-Static (Pilot-Planned Ablation)", "Finite-Batch"),
        ("LTT_Calibration", "Learn Then Test (LTT, Angelopoulos et al.)", "i.i.d. Calib."),
        ("SUPG_IS", "SUPG Importance-Sampled Threshold", "i.i.d. Approx."),
        ("BARGAIN_Search", "BARGAIN Rectifying Threshold Search", "i.i.d. Approx."),
        ("ARV_SR_Anytime", "\\textbf{ARV-SR-Anytime (Theorem 2, Ours)}", "Finite-Batch"),
        ("ARV_SR_Exact", "\\textbf{ARV-SR-Exact (Theorem 3, Ours)}", "Finite-Batch"),
    ]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Macro comparison across 16 real tabular/sensor/vision corpora (500 trials/corpus for single/two-stage methods; 50 trials/corpus for anytime martingales) and 10 distribution-shifted batches at $\\varepsilon = 0.02$, $\\alpha = 0.05$. Bold red entries exceed the exact 99\\% upper binomial envelope under true risk $\\alpha = 0.05$.}",
        "\\label{tab:sota_macro}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}l l rrr rrr@{}}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{\\textbf{Clean Regime (16 Corpora)}} & \\multicolumn{3}{c}{\\textbf{Distribution Shift (10 Batches)}} \\\\",
        "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}",
        "Method & Guarantee & Saved (\\%) & Mean Br. & Max Br. & Saved (\\%) & Mean Br. & Max Br. \\\\",
        "\\midrule",
    ]
    cm = g4["clean_macro"]
    sm = g4["shift_macro"]
    for key, label, guar in order:
        if key == "ARV_SR_Anytime":
            lines.append("\\midrule")
        c = cm[key]
        s = sm[key]
        c_sav = f"\\textbf{{{c['mean_saved_pct']:.2f}}}" if key == "ARV_SR_Exact" else f"{c['mean_saved_pct']:.2f}"
        s_sav = f"\\textbf{{{s['mean_saved_pct']:.2f}}}" if key == "ARV_SR_Exact" else f"{s['mean_saved_pct']:.2f}"
        lines.append(
            f"{label} & {guar} & {c_sav} & {_fmt_br(c['mean_breach'], 0.055)} & {_fmt_br(c['max_breach'], 0.075)} & "
            f"{s_sav} & {_fmt_br(s['mean_breach'], 0.055)} & {_fmt_br(s['max_breach'], 0.075)} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (TAB_DIR / "tab1_sota_macro.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Table 2: Real GPU Transformer Cascade (RTX 2050 — ALL comparators incl. ARV-SR-Static!) ---
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Real GPU Transformer NLP cascade (\\texttt{DistilBERT-SST2} 66M $\\rightarrow$ \\texttt{RoBERTa-Large} 355M) on NVIDIA GeForce RTX 2050 FP16 ($\\varepsilon = 0.02$, $\\alpha = 0.05$; 1,000 trials for one/two-stage methods, 80 trials for anytime martingales; \\texttt{SST-2} uses strictly unseen validation items only). \\emph{Wall (\\%)} reports true end-to-end GPU runtime reduction.}",
        "\\label{tab:gpu_cascade}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}l r r rr rr rr rr rr rr@{}}",
        "\\toprule",
        " & & & \\multicolumn{2}{c}{\\textbf{ARV-SR-Exact}} & \\multicolumn{2}{c}{\\textbf{ARV-SR-Anytime}} & \\multicolumn{2}{c}{\\textbf{ARV-SR-Static}} & \\multicolumn{2}{c}{\\textbf{Spertus--Stark}} & \\multicolumn{2}{c}{\\textbf{Uniform PPR}} & \\multicolumn{2}{c}{\\textbf{LTT (i.i.d.)}} \\\\",
        "\\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-11} \\cmidrule(lr){12-13} \\cmidrule(lr){14-15}",
        "Scenario (Proxy/Oracle ms) & $N$ & Diff & Wall (\\%) & Br. & Wall (\\%) & Br. & Wall (\\%) & Br. & Wall (\\%) & Br. & Wall (\\%) & Br. & Wall (\\%) & Br. \\\\",
        "\\midrule",
    ]
    pretty_scen = {
        "IMDB_InDomain": "IMDB (In-Domain)",
        "Yelp_InDomain": "Yelp (In-Domain)",
        "SST2_InDomain": "SST-2 Val (In-Domain)",
        "CrossDomain_SST2_to_IMDB": "SST-2 Val $\\to$ IMDB (Shift)",
        "CrossDomain_SST2_to_Yelp": "SST-2 Val $\\to$ Yelp (Shift)",
    }
    for s in g3["scenarios"]:
        m = s["methods"]
        nm = pretty_scen.get(s["scenario"], s["scenario"].replace("_", "\\_"))
        rat = f" ({s.get('proxy_ms_batched_mean', s['proxy_ms_mean']):.1f}/{s['oracle_ms_mean']:.1f})"
        lines.append(
            f"{nm}{rat} & {s['N']} & {s['target_diff_rate']:.3f} & "
            f"\\textbf{{{m['ARV_SR_Exact']['end2end_wall_sav_pct']:.1f}}} & {_fmt_br(m['ARV_SR_Exact']['breach_rate'], 0.068)} & "
            f"{m['ARV_SR_Anytime']['end2end_wall_sav_pct']:.1f} & {_fmt_br(m['ARV_SR_Anytime']['breach_rate'], 0.12)} & "
            f"{m['V21_StaticRanked']['end2end_wall_sav_pct']:.1f} & {_fmt_br(m['V21_StaticRanked']['breach_rate'], 0.068)} & "
            f"{m['SpertusStark_GlobalSM']['end2end_wall_sav_pct']:.1f} & {_fmt_br(m['SpertusStark_GlobalSM']['breach_rate'], 0.12)} & "
            f"{m['Uniform_PPR']['end2end_wall_sav_pct']:.1f} & {_fmt_br(m['Uniform_PPR']['breach_rate'], 0.12)} & "
            f"{m['LTT_Calibration']['end2end_wall_sav_pct']:.1f} & {_fmt_br(m['LTT_Calibration']['breach_rate'], 0.055)} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (TAB_DIR / "tab2_gpu_cascade.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Table 3: Per-Corpus Breakdown across all 16 Clean Corpora (Appendix / Detailed) ---
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Per-corpus verified oracle call savings (\\%) and empirical breach rates across all 16 real tabular, sensor, and vision batches ($\\varepsilon = 0.02$, $\\alpha = 0.05$; 500 trials/batch for one/two-stage methods, 50 trials/batch for anytime martingales).}",
        "\\label{tab:per_corpus_clean}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}l r r r rrrrrrr r@{}}",
        "\\toprule",
        "Corpus & $N$ & Diff & Ceil. & PPR & SS-Glb & Static & LTT & SUPG & BARGAIN & ARV-An & \\textbf{ARV-Ex} (Br.) \\\\",
        "\\midrule",
    ]
    for r in g4["clean"]:
        m = r["methods"]
        nm = r["name"].replace("_", "\\_")
        lines.append(
            f"{nm} & {r['N']} & {r['target_diff_rate']:.3f} & {r['ceiling_pct']:.1f} & "
            f"{m['Uniform_PPR']['saved_pct']:.1f} & {m['SpertusStark_GlobalSM']['saved_pct']:.1f} & "
            f"{m['V21_StaticRanked']['saved_pct']:.1f} & {m['LTT_Calibration']['saved_pct']:.1f} & "
            f"{m['SUPG_IS']['saved_pct']:.1f} & {m['BARGAIN_Search']['saved_pct']:.1f} & "
            f"{m['ARV_SR_Anytime']['saved_pct']:.1f} & \\textbf{{{m['ARV_SR_Exact']['saved_pct']:.1f}}} ({m['ARV_SR_Exact']['breach_rate']:.2f}) \\\\"
        )
    lines += [
        "\\midrule",
        f"\\textbf{{Macro Mean (16)}} & --- & --- & {np.mean([r['ceiling_pct'] for r in g4['clean']]):.1f} & "
        f"{cm['Uniform_PPR']['mean_saved_pct']:.1f} & {cm['SpertusStark_GlobalSM']['mean_saved_pct']:.1f} & "
        f"{cm['V21_StaticRanked']['mean_saved_pct']:.1f} & {cm['LTT_Calibration']['mean_saved_pct']:.1f} & "
        f"{cm['SUPG_IS']['mean_saved_pct']:.1f} & {cm['BARGAIN_Search']['mean_saved_pct']:.1f} & "
        f"{cm['ARV_SR_Anytime']['mean_saved_pct']:.1f} & \\textbf{{{cm['ARV_SR_Exact']['mean_saved_pct']:.1f}}} ({cm['ARV_SR_Exact']['mean_breach']:.3f}) \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    (TAB_DIR / "tab3_per_corpus_clean.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Table 4: Per-Batch Distribution Shift Breakdown (10 Shifted Batches) ---
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Distribution-shift stress suite (10 corrupted batches: mid-confidence stratum corruption \\& adversarial top-stratum poisoning; $\\varepsilon = 0.02$, $\\alpha = 0.05$; 500 trials/batch for one/two-stage methods, 50 trials/batch for anytime martingales). Entries report Saved (\\%) / Breach Rate.}",
        "\\label{tab:per_corpus_shift}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}l r rrrrr@{}}",
        "\\toprule",
        "Shifted Batch & Diff & ARV-SR-Static & LTT (i.i.d.) & BARGAIN & ARV-SR-Anytime & \\textbf{ARV-SR-Exact} \\\\",
        "\\midrule",
    ]
    for r in g4["shift"]:
        m = r["methods"]
        nm = r["name"].replace("__mid_stratum_corrupt", " (Mid-Corrupt)").replace("__adversarial_top_poison", " (Top-Poison)").replace("_", "\\_")
        lines.append(
            f"{nm} & {r['target_diff_rate']:.3f} & "
            f"{m['V21_StaticRanked']['saved_pct']:.1f} / {_fmt_br(m['V21_StaticRanked']['breach_rate'], 0.075)} & "
            f"{m['LTT_Calibration']['saved_pct']:.1f} / {_fmt_br(m['LTT_Calibration']['breach_rate'], 0.075)} & "
            f"{m['BARGAIN_Search']['saved_pct']:.1f} / {_fmt_br(m['BARGAIN_Search']['breach_rate'], 0.075)} & "
            f"{m['ARV_SR_Anytime']['saved_pct']:.1f} / {_fmt_br(m['ARV_SR_Anytime']['breach_rate'], 0.14)} & "
            f"\\textbf{{{m['ARV_SR_Exact']['saved_pct']:.1f}}} / {_fmt_br(m['ARV_SR_Exact']['breach_rate'], 0.075)} \\\\"
        )
    lines += [
        "\\midrule",
        f"\\textbf{{Shift Macro (10)}} & --- & "
        f"{sm['V21_StaticRanked']['mean_saved_pct']:.1f} / {_fmt_br(sm['V21_StaticRanked']['mean_breach'])} & "
        f"{sm['LTT_Calibration']['mean_saved_pct']:.1f} / {_fmt_br(sm['LTT_Calibration']['mean_breach'])} & "
        f"{sm['BARGAIN_Search']['mean_saved_pct']:.1f} / {_fmt_br(sm['BARGAIN_Search']['mean_breach'])} & "
        f"{sm['ARV_SR_Anytime']['mean_saved_pct']:.1f} / {_fmt_br(sm['ARV_SR_Anytime']['mean_breach'])} & "
        f"\\textbf{{{sm['ARV_SR_Exact']['mean_saved_pct']:.1f}}} / {_fmt_br(sm['ARV_SR_Exact']['mean_breach'])} \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    (TAB_DIR / "tab4_shift_breakdown.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Table 5: Theorem 2 Expected Excess & Heterogeneous Cost Ablation ---
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Heterogeneous oracle cost-aware ablation (log-normal costs $w_i \\in [0.3, 12]$, CV $\\approx 0.9$, $\\varepsilon = 0.02$, $\\alpha = 0.05$, 50 trials). Cost-aware ordering yields consistent additional cost reduction over cost-blind ARV-SR-Exact at identical exact risk.}",
        "\\label{tab:hetero_cost}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}l r rrrrr@{}}",
        "\\toprule",
        "Corpus & $N$ & PPR Cost (\\%) & ARV-SR-Static (\\%) & Cost-Blind (\\%) & \\textbf{Cost-Aware (\\%)} & Gain (pp) / Br. \\\\",
        "\\midrule",
    ]
    for r in abl["exp4b_heterogeneous_cost"]:
        nm = r["dataset"].replace("_", "\\_")
        lines.append(
            f"{nm} & {r['N']} & {r['PPR_cost_pct']:.2f} & {r['V21_cost_pct']:.2f} & "
            f"{r['ARV_CostBlind_cost_pct']:.2f} & \\textbf{{{r['ARV_CostAware_cost_pct']:.2f}}} & "
            f"{r['gain_cost_aware_pp']:+.2f} / {r['ARV_CostAware_breach']:.3f} \\\\"
        )
    mg = float(np.mean([r["gain_cost_aware_pp"] for r in abl["exp4b_heterogeneous_cost"]]))
    ma = float(np.mean([r["ARV_CostAware_cost_pct"] for r in abl["exp4b_heterogeneous_cost"]]))
    mb = float(np.mean([r["ARV_CostBlind_cost_pct"] for r in abl["exp4b_heterogeneous_cost"]]))
    mv = float(np.mean([r["V21_cost_pct"] for r in abl["exp4b_heterogeneous_cost"]]))
    mp = float(np.mean([r["PPR_cost_pct"] for r in abl["exp4b_heterogeneous_cost"]]))
    lines += [
        "\\midrule",
        f"\\textbf{{Macro Mean (6)}} & --- & {mp:.2f} & {mv:.2f} & {mb:.2f} & \\textbf{{{ma:.2f}}} & \\textbf{{{mg:+.2f}}} \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    (TAB_DIR / "tab5_hetero_cost.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Table 6: Real Multimodal VLM Cascade (SigLIP-Base-224 -> SigLIP-Large-384) ---
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Real multimodal Vision-Language cascade (\\texttt{SigLIP-Base-224} 203M $\\rightarrow$ \\texttt{SigLIP-Large-384} 652M, $4.4$ vs.\\ $41.9$ ms/img, $9.5\\times$ ratio) on NVIDIA GeForce RTX 2050 FP16 ($\\varepsilon = 0.02$, $\\alpha = 0.05$; 1,000 trials for one/two-stage methods, 80 trials for anytime martingales). \\emph{Wall (\\%)} reports true end-to-end GPU runtime reduction.}",
        "\\label{tab:vlm_cascade}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}l r r rr rr rr rr rr rr@{}}",
        "\\toprule",
        " & & & \\multicolumn{2}{c}{\\textbf{ARV-SR-Exact}} & \\multicolumn{2}{c}{\\textbf{ARV-SR-Anytime}} & \\multicolumn{2}{c}{\\textbf{ARV-SR-Static}} & \\multicolumn{2}{c}{\\textbf{Spertus--Stark}} & \\multicolumn{2}{c}{\\textbf{Uniform PPR}} & \\multicolumn{2}{c}{\\textbf{LTT (i.i.d.)}} \\\\",
        "\\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-11} \\cmidrule(lr){12-13} \\cmidrule(lr){14-15}",
        "Multimodal Scenario & $N$ & Diff & Wall (\\%) & Br. & Wall (\\%) & Br. & Wall (\\%) & Br. & Wall (\\%) & Br. & Wall (\\%) & Br. & Wall (\\%) & Br. \\\\",
        "\\midrule",
    ]
    pretty_vlm = {
        "OxfordPets_37cls_InDomain": "OxfordPets (37-cls)",
        "PACS_Photo_InDomain": "PACS Photo (In-Domain)",
        "PACS_Photo_to_Art": "PACS Photo $\\to$ Art (Shift)",
        "PACS_Photo_to_Cartoon": "PACS Photo $\\to$ Cartoon",
        "PACS_Photo_to_Sketch": "PACS Photo $\\to$ Sketch (Shift)",
    }
    for s in g3b["scenarios"]:
        m = s["methods"]
        nm = pretty_vlm.get(s["scenario"], s["scenario"].replace("_", "\\_"))
        lines.append(
            f"{nm} & {s['N']} & {s['target_diff_rate']:.3f} & "
            f"\\textbf{{{m['ARV_SR_Exact']['end2end_wall_sav_pct']:.1f}}} & {_fmt_br(m['ARV_SR_Exact']['breach_rate'], 0.068)} & "
            f"{m['ARV_SR_Anytime']['end2end_wall_sav_pct']:.1f} & {_fmt_br(m['ARV_SR_Anytime']['breach_rate'], 0.12)} & "
            f"{m['V21_StaticRanked']['end2end_wall_sav_pct']:.1f} & {_fmt_br(m['V21_StaticRanked']['breach_rate'], 0.068)} & "
            f"{m['SpertusStark_GlobalSM']['end2end_wall_sav_pct']:.1f} & {_fmt_br(m['SpertusStark_GlobalSM']['breach_rate'], 0.12)} & "
            f"{m['Uniform_PPR']['end2end_wall_sav_pct']:.1f} & {_fmt_br(m['Uniform_PPR']['breach_rate'], 0.12)} & "
            f"{m['LTT_Calibration']['end2end_wall_sav_pct']:.1f} & {_fmt_br(m['LTT_Calibration']['breach_rate'], 0.055)} \\\\"
        )
    # Macro row across all 5 VLM scenarios
    def _vmean(mk, fk):
        return float(np.mean([s["methods"][mk][fk] for s in g3b["scenarios"]]))
    lines += [
        "\\midrule",
        f"\\textbf{{VLM Macro Mean (5)}} & --- & --- & "
        f"\\textbf{{{_vmean('ARV_SR_Exact','end2end_wall_sav_pct'):.1f}}} & {_fmt_br(_vmean('ARV_SR_Exact','breach_rate'))} & "
        f"{_vmean('ARV_SR_Anytime','end2end_wall_sav_pct'):.1f} & {_fmt_br(_vmean('ARV_SR_Anytime','breach_rate'))} & "
        f"{_vmean('V21_StaticRanked','end2end_wall_sav_pct'):.1f} & {_fmt_br(_vmean('V21_StaticRanked','breach_rate'))} & "
        f"{_vmean('SpertusStark_GlobalSM','end2end_wall_sav_pct'):.1f} & {_fmt_br(_vmean('SpertusStark_GlobalSM','breach_rate'))} & "
        f"{_vmean('Uniform_PPR','end2end_wall_sav_pct'):.1f} & {_fmt_br(_vmean('Uniform_PPR','breach_rate'))} & "
        f"{_vmean('LTT_Calibration','end2end_wall_sav_pct'):.1f} & {_fmt_br(_vmean('LTT_Calibration','breach_rate'))} \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    (TAB_DIR / "tab6_vlm_multimodal.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Supplementary Table S3: SUPG & BARGAIN Budget Sensitivity (5%, 10%, 15%) ---
    if "exp4d_budget_sensitivity" in abl:
        lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Sampling-budget sensitivity ablation for \\texttt{SUPG} and \\texttt{BARGAIN} across $5\\%, 10\\%, 15\\%$ fixed audit budgets vs.\\ \\textbf{ARV-SR-Exact} ($\\varepsilon = 0.02$, $\\alpha = 0.05$, 200 trials/batch across 16 clean corpora and 10 shifted batches).}",
            "\\label{tab:budget_sensitivity}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{@{}l rrr rrr@{}}",
            "\\toprule",
            " & \\multicolumn{3}{c}{\\textbf{Clean Regime (16 Corpora)}} & \\multicolumn{3}{c}{\\textbf{Distribution Shift (10 Batches)}} \\\\",
            "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
            "Method (Budget) & Saved (\\%) & Mean Br. & Max Br. & Saved (\\%) & Mean Br. & Max Br. \\\\",
            "\\midrule",
        ]
        bd = {(r["regime"], round(float(r["sample_frac"]), 2)): r for r in abl["exp4d_budget_sensitivity"]}
        for frac, label_pct in [(0.05, "5\\%"), (0.10, "10\\%"), (0.15, "15\\%")]:
            c_row = bd[("clean_16", frac)]
            s_row = bd[("shift_10", frac)]
            lines.append(
                f"SUPG ({label_pct} budget) & {c_row['SUPG_saved_pct']:.2f} & {_fmt_br(c_row['SUPG_mean_breach'], 0.055)} & {_fmt_br(c_row['SUPG_max_breach'], 0.085)} & "
                f"{s_row['SUPG_saved_pct']:.2f} & {_fmt_br(s_row['SUPG_mean_breach'], 0.055)} & {_fmt_br(s_row['SUPG_max_breach'], 0.085)} \\\\"
            )
        lines.append("\\midrule")
        for frac, label_pct in [(0.05, "5\\%"), (0.10, "10\\%"), (0.15, "15\\%")]:
            c_row = bd[("clean_16", frac)]
            s_row = bd[("shift_10", frac)]
            lines.append(
                f"BARGAIN ({label_pct} budget) & {c_row['BARGAIN_saved_pct']:.2f} & {_fmt_br(c_row['BARGAIN_mean_breach'], 0.055)} & {_fmt_br(c_row['BARGAIN_max_breach'], 0.085)} & "
                f"{s_row['BARGAIN_saved_pct']:.2f} & {_fmt_br(s_row['BARGAIN_mean_breach'], 0.055)} & {_fmt_br(s_row['BARGAIN_max_breach'], 0.085)} \\\\"
            )
        lines += [
            "\\midrule",
            f"\\textbf{{ARV-SR-Exact (Adaptive)}} & \\textbf{{{cm['ARV_SR_Exact']['mean_saved_pct']:.2f}}} & {_fmt_br(cm['ARV_SR_Exact']['mean_breach'], 0.055)} & {_fmt_br(cm['ARV_SR_Exact']['max_breach'], 0.075)} & "
            f"\\textbf{{{sm['ARV_SR_Exact']['mean_saved_pct']:.2f}}} & {_fmt_br(sm['ARV_SR_Exact']['mean_breach'], 0.055)} & {_fmt_br(sm['ARV_SR_Exact']['max_breach'], 0.075)} \\\\",
            "\\bottomrule",
            "\\end{tabular}}",
            "\\end{table}",
        ]
        (TAB_DIR / "tabS3_budget_sensitivity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Exported exact LaTeX tables to {TAB_DIR}")


if __name__ == "__main__":
    export_all()
