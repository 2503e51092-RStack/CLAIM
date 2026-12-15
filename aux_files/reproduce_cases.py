#!/usr/bin/env python3
"""Reproduce CLAIM Case Studies (#1-#10): planning metrics, core verdicts, Figure 1,
Markdown, LaTeX table, and descriptive PDF report.

IMPORTANT: Cases #2-#4 and #6-#10 are SYNTHETIC scenarios. Their binary win
vectors are generated from the hardcoded counts in CASE_AUDIT_INPUTS below to
demonstrate CLAIM's behaviour under specific (n, k, OOD k) conditions; they are
not empirical measurements. Case #5 aggregates shipped expected/layer2_* CSVs,
and Case #1 replays archived hotel_deception summary counts.

Usage:
  python aux_files/reproduce_cases.py
  python aux_files/reproduce_cases.py --simulate --reps 5000 --out aux_files/case_studies --fig aux_files/case_studies/fig1_case_studies.png --md aux_files/CASE_STUDIES.md --tex aux_files/case_studies/case_studies_table.tex --pdf aux_files/case_studies/CASE_STUDIES.pdf
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
for p in (SRC, ROOT, os.path.join(ROOT, "profiles")):
    if p not in sys.path:
        sys.path.insert(0, p)

import claim_core as C
import profile_check as P


def mde_1split(n: int, m: int, thr: float = C.THR, alpha: float = C.ALPHA,
               min_n: int = C.MIN_CLEAN_N, target: float = 0.80):
    for p in np.arange(thr + 0.005, 0.995, 0.0025):
        if P.power_one(n, float(p), m, thr, alpha, min_n) >= target:
            return round(float(p), 4)
    return None


def k_crit(n: int, m: int, thr: float = C.THR, alpha: float = C.ALPHA, min_n: int = C.MIN_CLEAN_N):
    if n < min_n:
        return None
    a_m = alpha / m
    for k in range(0, n + 1):
        if C.clopper_pearson_lcb(k, n, a_m) >= thr and C.exact_binom_pval_composite(k, n, thr) <= a_m:
            return k
    return None


def eval_case_counts(n: int, k_raw: int, k_clean: int, m: int, ood_n: int, ood_k: int):
    """Run exact claim_core.evaluate_hypotheses on a representative hypothesis inside family size m."""
    def arr(k_val, tot):
        v = np.zeros(tot, dtype=int)
        v[:k_val] = 1
        return v

    cal_w = {"h0": arr(k_clean, n)}
    tst_w = {"h0": arr(k_clean, n)}
    ood_w = {"h0": arr(ood_k, ood_n)}
    for j in range(1, m):
        cal_w[f"h{j}"] = np.zeros(n, dtype=int)
        tst_w[f"h{j}"] = np.zeros(n, dtype=int)
        ood_w[f"h{j}"] = np.zeros(ood_n, dtype=int)

    df = C.evaluate_hypotheses(
        cal_wins=cal_w,
        test_wins=tst_w,
        cal_ids=[f"c{i}" for i in range(n)],
        test_ids=[f"t{i}" for i in range(n)],
        ood_wins=ood_w,
        ood_ids=[f"o{i}" for i in range(ood_n)],
        require_ood=True,
        ledger=C.ValidationLedger(),
    )
    row = df.iloc[0]
    return {
        "n_clean": n,
        "k_raw": k_raw,
        "k_clean": k_clean,
        "ood_n": ood_n,
        "ood_k": ood_k,
        "raw_pct_exact": round(100.0 * k_raw / n, 2),
        "clean_pct_exact": round(float(row["acc_test_clean"]) * 100.0, 2),
        "lcb_bonf": float(row["lcb_bonf_test"]),
        "p_exact": float(row["p_exact_test"]),
        "ood_pct": round(float(row["acc_ood_clean"]) * 100.0, 2),
        "scope_status": str(row["scope_status"]),
        "certified": bool(row["cross_domain_confirmed"]),
    }


def load_hypobench_summary():
    """Summarize shipped expected/layer2_* yields & certified accuracy range for Case #5."""
    strict = sel = 0
    sels = []
    for sub in ("layer2_muse", "layer2_gemini"):
        y = pd.read_csv(os.path.join(ROOT, "expected", sub, "yield.csv"))
        strict += int(y.loc[y["definition"] == "strict", "claim_cross_domain"].sum())
        sel += int(y.loc[y["definition"] == "selected", "claim_cross_domain"].sum())
        sh = pd.read_csv(os.path.join(ROOT, "expected", sub, "selected_hypotheses.csv"))
        sels.append(sh[sh["cross_domain"] == True])
    cert_df = pd.concat(sels, ignore_index=True)
    return {
        "strict_certified": strict,
        "selected_certified": sel,
        "pooled_median_pct": round(float(cert_df["pooled_acc"].median()) * 100.0, 2),
        "pooled_min_pct": round(float(cert_df["pooled_acc"].min()) * 100.0, 2),
        "pooled_max_pct": round(float(cert_df["pooled_acc"].max()) * 100.0, 2),
    }


CASE_META = {
    "case_01_deception.json":         dict(num=1,  data_source="empirical", evidence="Empirical Dataset",  short="#1 [E] Deception (m=14, n=124)",       label="Deception Detection (hotel_deception)",    badge="REJECTED (underpowered m=14)",   desc="Replays archived hotel_deception summary counts across 14 deception cues; multiplicity (m=14, alpha_adj=0.00357) and text-length sanitization drop clean win rate to 62.10% (LCB=0.4966 < 0.55)."),
    "case_02_support_distill.json":   dict(num=2,  data_source="synthetic", evidence="Synthetic Scenario", short="#2 [S] Support Distill v2 (m=2, n=220)", label="Support Distillation (v1 -> v2)",          badge="CERTIFIED (OOD 58.0%)",          desc="Synthetic distillation scenario illustrating token-length parity and a shifted billing-escalation OOD holdout (LCB=0.5597, OOD=58.00%)."),
    "case_03_markdown_bias.json":     dict(num=3,  data_source="synthetic", evidence="Synthetic Scenario", short="#3 [S] Markdown Bias (m=1, n=200)",      label="LLM Judge Markdown/Length Bias",           badge="REJECTED (OOD 47.5% < 50%)",     desc="Synthetic formatting-confounder scenario: 63.50% in-domain clean win rate (LCB=0.5753) collapses to 47.50% (<50% NI floor, shift=0.160 > 0.10) on plain-text OOD."),
    "case_04_prompt_search.json":     dict(num=4,  data_source="synthetic", evidence="Synthetic Scenario", short="#4 [S] Prompt Search (m=20->2, n=250)",  label="Prompt Search (Two-Stage m=20->2)",        badge="CERTIFIED (OOD 57.0%)",          desc="Synthetic two-split selection scenario: 20 candidate prompts screened on validation, locking only the top m=2 survivors for independent test & OOD confirmation (LCB=0.5526)."),
    "case_05_hypobench_768.json":     dict(num=5,  data_source="empirical", evidence="Empirical Dataset",  short="#5 [E] HypoBench Audit (768 hyps)",      label="HypoBench 768-Hypothesis Audit",           badge="AUDIT: 32 STRICT / 53 SEL.",     desc="Empirical audit of 768 executable LLM hypotheses (Muse & Gemini in expected/layer2_*); sandbox AST execution + Bonferroni gating certify 32 strict / 53 selected."),
    "case_06_clustered_support.json": dict(num=6,  data_source="synthetic", evidence="Synthetic Scenario", short="#6 [S] Clustered Support (n_eff=137)",   label="Multi-Turn Clustered Support (D_eff=1.75)",badge="REJECTED (cluster n_eff=137)",   desc="Synthetic clustered-session scenario (4 turns/chat, ICC=0.25): nominal N=240 deflates via D_eff=1.75 to n_eff=137, raising k_crit to 86 so 85/137 (LCB=0.5471) fails."),
    "case_07_legal_ties.json":        dict(num=7,  data_source="synthetic", evidence="Synthetic Scenario", short="#7 [S] Legal Review (35% Ties, n=270)", label="Legal Clause Review (35% Ties)",           badge="CERTIFIED (OOD 59.0%)",          desc="Synthetic high-tie legal adjudication scenario (35% ties) illustrating why dropping ties (tie_rule='drop', n_clean=270, LCB=0.5905) preserves power vs. coin-flipping ties."),
    "case_08_hybrid_judge.json":      dict(num=8,  data_source="synthetic", evidence="Synthetic Scenario", short="#8 [S] Hybrid Judge (n=600, 200 gold)",  label="Hybrid Human/LLM Judge Budget",            badge="CERTIFIED (OOD 61.3%)",          desc="Synthetic proxy-judge deployment scenario pairing n=600 LLM proxy evaluations with 200 human gold-audit items and a 150-item OOD spot-check (LCB=0.5758)."),
    "case_09_rag_leakage.json":       dict(num=9,  data_source="synthetic", evidence="Synthetic Scenario", short="#9 [S] RAG Copy Leakage (m=2, n=242)",   label="Enterprise RAG Citation/Copy Leakage",     badge="REJECTED (copy filter)",         desc="Synthetic RAG leakage scenario where tic/verbatim-copy filtering strips inflated raw wins (65.70% -> 59.50% clean, LCB=0.5303 < 0.55) to block memorized regurgitation."),
    "case_10_code_sql.json":          dict(num=10, data_source="synthetic", evidence="Synthetic Scenario", short="#10 [S] Code Boilerplate (m=3, n=220)",  label="Code/SQL Boilerplate Confounders",         badge="REJECTED (comment/AST bias)",    desc="Synthetic non-text Code/SQL scenario requiring domain ablations (ablations_for_changed_gates); AST-comment verbosity sanitization reduces 66.36% raw to 58.64% clean (LCB=0.5125)."),
}

# Deterministic case audit inputs aligned to the 10 case profiles
CASE_AUDIT_INPUTS = {
    "case_01_deception.json":         dict(n=124, k_raw=83,  k_clean=77,  ood_n=200, ood_k=122),
    "case_02_support_distill.json":   dict(n=220, k_raw=140, k_clean=138, ood_n=200, ood_k=116),
    "case_03_markdown_bias.json":     dict(n=200, k_raw=129, k_clean=127, ood_n=200, ood_k=95),
    "case_04_prompt_search.json":     dict(n=250, k_raw=165, k_clean=154, ood_n=300, ood_k=171),
    "case_05_hypobench_768.json":     None,
    "case_06_clustered_support.json": dict(n=137, k_raw=86,  k_clean=85,  ood_n=200, ood_k=110),  # 85/137 (62.04%) < k_crit=86 -> REJECTED (86/137 has LCB=0.5545 >= 0.55)
    "case_07_legal_ties.json":        dict(n=270, k_raw=177, k_clean=177, ood_n=200, ood_k=118),
    "case_08_hybrid_judge.json":      dict(n=600, k_raw=391, k_clean=373, ood_n=150, ood_k=92),
    "case_09_rag_leakage.json":       dict(n=242, k_raw=159, k_clean=144, ood_n=200, ood_k=108),
    "case_10_code_sql.json":          dict(n=220, k_raw=146, k_clean=129, ood_n=200, ood_k=104),
}


def plot_figure_1(rows: list, hb: dict, fig_path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=300)
    y_pos = np.arange(len(rows))[::-1]

    ax.axvline(55.0, color="#c0392b", linestyle="--", linewidth=1.6, zorder=1, label=r"Certification Floor ($p_0 = 55.0\%$)")
    ax.axvspan(46.0, 55.0, color="#fdecea", alpha=0.35, zorder=0)

    for y, r in zip(y_pos, rows):
        ax.axhline(y, color="#e6e9ef", linewidth=0.8, zorder=0)
        if r["lcb_bonf"] is not None:
            lcb_pct = r["lcb_bonf"] * 100.0
            clean_pct = r["clean_pct_exact"]
            raw_pct = r["raw_pct_exact"]
            ax.plot([lcb_pct, clean_pct], [y, y], color="#1f4e78", linewidth=1.4, zorder=2)
            ax.plot([clean_pct, raw_pct], [y, y], color="#7f8c8d", linestyle=":", linewidth=1.2, zorder=2)
            ax.scatter(raw_pct, y, color="#95a5a6", edgecolor="#34495e", s=55, zorder=3)
            ax.scatter(clean_pct, y, color="#1565c0", marker="s", s=55, zorder=4)
            c_lcb = "#1e8449" if r["certified"] else "#c0392b"
            ax.scatter(lcb_pct, y, color=c_lcb, marker="D", s=58, zorder=5)
            ax.text(
                lcb_pct - 0.55, y, f"{lcb_pct:.2f}%", va="center", ha="right", fontsize=8.5,
                color=c_lcb, fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.85),
                zorder=6,
            )
        else:
            # Case #5 HypoBench 768 certified pooled accuracy range from expected/layer2_*
            ax.plot([hb["pooled_min_pct"], hb["pooled_max_pct"]], [y, y], color="#1e8449", linewidth=2.6, zorder=3)
            ax.scatter(hb["pooled_median_pct"], y, color="#1e8449", marker="D", s=58, zorder=5)
            ax.text(
                hb["pooled_min_pct"] - 0.55, y, f"med {hb['pooled_median_pct']:.1f}%", va="center", ha="right",
                fontsize=8.5, color="#1e8449", fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.85),
                zorder=6,
            )

        badge_bg = "#e8f5e9" if r["certified"] else "#fdecea"
        badge_fg = "#1e8449" if r["certified"] else "#c0392b"
        ax.text(
            71.8, y, r["badge"], va="center", ha="left", fontsize=8.0, fontweight="bold", color=badge_fg,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=badge_bg, edgecolor=badge_fg, linewidth=0.7),
        )

    # Legend proxies
    ax.scatter([], [], color="#95a5a6", edgecolor="#34495e", s=55, label="Raw Win Rate (%)")
    ax.scatter([], [], color="#1565c0", marker="s", s=55, label="CLAIM Clean Win Rate (%)")
    ax.scatter([], [], color="#1e8449", marker="D", s=58, label="1-Sided LCB (Certified)")
    ax.scatter([], [], color="#c0392b", marker="D", s=58, label="1-Sided LCB (Rejected)")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["short"] for r in rows], fontsize=9.2, fontweight="bold")
    ax.set_xlim(46.0, 82.0)
    ax.set_xticks(np.arange(48, 72, 2))
    ax.set_xticklabels([f"{x}%" for x in np.arange(48, 72, 2)], fontsize=8.8)
    ax.set_xlabel("Pairwise Win Rate / Family-Wise 1-Sided Exact Lower Confidence Bound (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("Raw vs. CLAIM Clean Win Rates & 1-Sided Exact Lower Bounds (Cases #1–#10)", fontsize=11.0, fontweight="bold", pad=18)
    ax.text(0.5, 1.015, "[E] Empirical dataset (#1, #5)   |   [S] Synthetic gate-behavior scenario (#2–#4, #6–#10)", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.3, color="#475569")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.23), ncol=3, frameon=True, fontsize=8.5)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(fig_path)), exist_ok=True)
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_markdown(rows: list, hb: dict, md_path: str):
    lines = [
        "# CLAIM Case Studies (#1–#10)",
        "",
        "All numbers below are computed deterministically from `claim_core.py`, `profiles/profile_check.py`, `profiles/case_*.json`, and `expected/layer2_*` via `python aux_files/reproduce_cases.py --simulate`.",
        "",
        "> **Evidence Scope:** Cases **#2–#4 and #6–#10** are **Synthetic Scenarios** whose win vectors are generated from the stated `(n, k_clean, k_ood)` counts to demonstrate gate behaviour; they are not empirical measurements. Case **#5** computes yields directly from shipped `expected/layer2_*` CSVs; Case **#1** replays archived `hotel_deception` summary counts.",
        "",
        "## Executive Summary",
        "",
        "| # | Use Case & Scenario | Evidence Basis | Profile Fingerprint | $m$ | $n_{\\text{clean}}$ | $k_{\\text{crit}}$ | Raw % | Clean % | 1-Sided LCB | OOD % | MDE (1-split / 2-split) | CLAIM Verdict |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        raw_s = f"{r['raw_pct_exact']:.2f}%" if r["raw_pct_exact"] is not None else "—"
        cln_s = f"{r['clean_pct_exact']:.2f}%" if r["clean_pct_exact"] is not None else f"{hb['pooled_median_pct']:.2f}% (med)"
        lcb_s = f"{r['lcb_bonf']:.4f}" if r["lcb_bonf"] is not None else "> 0.55"
        ood_s = f"{r['ood_pct']:.2f}%" if r["ood_pct"] is not None else "≥ 50.0%"
        mde_s = f"{r['mde_1split']*100:.2f}% / {r['mde_2split']*100:.2f}%"
        lines.append(
            f"| {r['num']} | {r['label']} | {r['evidence']} | `{r['fingerprint']}` | {r['m']} | {r['n_planned']} | {r['k_crit']} | "
            f"{raw_s} | {cln_s} | {lcb_s} | {ood_s} | {mde_s} | `{r['scope_status']}` |"
        )

    lines += [
        "",
        "> *Table Note:* Cases **#2–#4 and #6–#10** are synthetic scenarios: binary win vectors are generated from the stated $(n, k_{\\text{clean}}, k_{\\text{ood}})$ counts in `CASE_AUDIT_INPUTS` to demonstrate gate behavior under specific conditions, not empirical measurements. Case **#5** aggregates shipped `expected/layer2_*` outputs (reported as an `AUDIT` yield summary rather than a single-hypothesis verdict); Case **#1** replays archived `hotel_deception` summary counts.",
        "",
        "## Case-by-Case Descriptions",
        "",
    ]
    for r in rows:
        lines.append(f"- **Case #{r['num']} — {r['label']}** *([{r['evidence']}], fingerprint `{r['fingerprint']}`, verdict `{r['scope_status']}`):* {r['desc']}")

    lines += [
        "",
        "## Reproducibility & Consistency Notes",
        "",
        "- **Empirical vs. Synthetic Distinction:** Case `#5` (`HypoBench 768` via `expected/layer2_{muse,gemini}`) recomputes yields directly from shipped empirical CSVs and `#1` replays archived `hotel_deception` summary counts; `#2–#4, #6–#10` are synthetic scenarios demonstrating OOD shift, cluster deflation, tie handling, judge calibration, copy filtering, and non-text AST ablations.",
        "- **1-Split vs. 2-Split Power Planning:** `mde_1split` and `power_1split` measure clearing `claim_core` on a single held-out split (`test`), whereas `profile_check.py` reports two-split (`cal` + `test`) joint power (`power_one ** 2`) and `mde_2split`.",
        f"- **Case #5 (HypoBench 768):** Aggregated from `expected/layer2_{{muse,gemini}}`: **{hb['strict_certified']} strict** / **{hb['selected_certified']} selected** cross-domain certified hypotheses (selected certified pooled accuracy median **{hb['pooled_median_pct']:.2f}%**, range **{hb['pooled_min_pct']:.2f}%–{hb['pooled_max_pct']:.2f}%**).",
        "- **Case #6 (Clustered Support):** At $n_{\\text{eff}} = 137$ ($m = 1$), $k_{\\text{crit}} = 86$ (`LCB = 0.5545 >= 0.55`). Using $k_{\\text{eff}} = 85/137$ (`62.04%`) yields `LCB = 0.5471 < 0.55` (`REJECTED_CAL_STAT`).",
        "- **OOD Sample Sizing (`#2`, `#4`, `#7`, `#8`):** Representative OOD counts use $n_{\\text{ood}} \\in \\{150, 200, 300\\}$ (matching `#8`'s 150-pair human audit spot-check) so `LCB_OOD >= 0.50` holds under Bonferroni $\\alpha / m$.",
        "",
        "## Reproduce Everything",
        "",
        "```bash",
        "python aux_files/reproduce_cases.py --simulate --reps 5000 --out aux_files/case_studies --fig aux_files/case_studies/fig1_case_studies.png --md aux_files/CASE_STUDIES.md --tex aux_files/case_studies/case_studies_table.tex --pdf aux_files/case_studies/CASE_STUDIES.pdf",
        "```",
        "",
    ]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_latex(rows: list, hb: dict, tex_path: str):
    lines = [
        "% Auto-generated by reproduce_cases.py from claim_core.py and profiles/case_*.json",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\caption{CLAIM planning metrics and gate verdicts across Case Studies \\#1--\\#10. Cases \\#1 (archived counts) and \\#5 (shipped \\texttt{expected/layer2\\_*} CSVs) reflect empirical evaluations; \\#2--\\#4 and \\#6--\\#10 are synthetic scenarios generated from the stated $(n, k, \\text{OOD } k)$ counts to illustrate gate behaviour, not empirical measurements. Row \\#5 reports a corpus-wide \\texttt{AUDIT} summary rather than a single-hypothesis verdict.}",
        "\\label{tab:claim_case_studies}",
        "\\begin{tabular}{rllrrrrrrl}",
        "\\toprule",
        "\\# & Scenario & Basis & $m$ & $n_{\\text{clean}}$ & $k_{\\text{crit}}$ & Raw \\% & Clean \\% & 1-Sided LCB & Verdict \\\\",
        "\\midrule",
    ]
    for r in rows:
        raw_s = f"{r['raw_pct_exact']:.2f}\\%" if r["raw_pct_exact"] is not None else "--"
        cln_s = f"{r['clean_pct_exact']:.2f}\\%" if r["clean_pct_exact"] is not None else f"{hb['pooled_median_pct']:.2f}\\%"
        lcb_s = f"{r['lcb_bonf']:.4f}" if r["lcb_bonf"] is not None else "$>0.55$"
        verdict_tex = r["scope_status"].replace("_", "\\_")
        scen_tex = r["label"].replace("->", "$\\to$").replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")
        basis_tex = "Empirical" if "Empirical" in r["evidence"] else "Synthetic"
        lines.append(
            f"{r['num']} & {scen_tex} & {basis_tex} & {r['m']} & {r['n_planned']} & {r['k_crit']} & {raw_s} & {cln_s} & {lcb_s} & \\texttt{{{verdict_tex}}} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ]
    os.makedirs(os.path.dirname(os.path.abspath(tex_path)), exist_ok=True)
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_pdf(rows: list, hb: dict, fig_path: str, pdf_path: str):
    """Compiles a clean PDF report via pdflatex embedding Figure 1 and Case #1-#10."""
    pdflatex = shutil.which("pdflatex")
    if not pdflatex:
        raise RuntimeError("pdflatex not found on PATH; cannot build PDF.")

    def tex_esc(s: str) -> str:
        return (
            s.replace("\\", "\\textbackslash{}")
            .replace("&", "\\&")
            .replace("%", "\\%")
            .replace("$", "\\$")
            .replace("#", "\\#")
            .replace("_", "\\_")
            .replace("->", "$\\to$")
        )

    table_rows = []
    for r in rows:
        raw_s = f"{r['raw_pct_exact']:.2f}\\%" if r["raw_pct_exact"] is not None else "--"
        cln_s = f"{r['clean_pct_exact']:.2f}\\%" if r["clean_pct_exact"] is not None else f"{hb['pooled_median_pct']:.2f}\\%"
        lcb_s = f"{r['lcb_bonf']:.4f}" if r["lcb_bonf"] is not None else "$>0.55$"
        ood_s = f"{r['ood_pct']:.2f}\\%" if r["ood_pct"] is not None else "$\\ge 50.0\\%$"
        basis_s = "\\textbf{Empirical}" if "Empirical" in r["evidence"] else "Synthetic"
        table_rows.append(
            f"{r['num']} & {tex_esc(r['label'])} & {basis_s} & {r['m']} & {r['n_planned']} & "
            f"{r['k_crit']} & {raw_s} & {cln_s} & {lcb_s} & {ood_s} & \\texttt{{{tex_esc(r['scope_status'])}}} \\\\"
        )

    case_items = []
    for r in rows:
        tag = "\\textbf{[Empirical Dataset]}" if "Empirical" in r["evidence"] else "\\textbf{[Synthetic Scenario]}"
        case_items.append(
            f"\\item \\textbf{{Case \\#{r['num']}: {tex_esc(r['label'])}}} {tag} "
            f"(\\texttt{{{r['fingerprint']}}}, verdict: \\texttt{{{tex_esc(r['scope_status'])}}}) --- {tex_esc(r['desc'])}"
        )

    with tempfile.TemporaryDirectory() as td:
        fig_abs = os.path.abspath(fig_path)
        fig_copy = os.path.join(td, "fig1.png")
        shutil.copy2(fig_abs, fig_copy)
        tex_doc = "\n".join([
            r"\documentclass[10pt,letterpaper]{article}",
            r"\usepackage[margin=0.6in]{geometry}",
            r"\usepackage{amsmath,booktabs,graphicx,xcolor,enumitem,array}",
            r"\usepackage[T1]{fontenc}",
            r"\pdfinfo{/Title (CLAIM Case Studies #1-#10) /Author (Mohammad Pasha, Mohammed Ali Shaik) /Subject (Deterministic Gate & Power Verification) /Keywords (CLAIM, statistical gate, LLM evaluation, pre-registration, reproducibility)}",
            r"\setlength{\parindent}{0pt}",
            r"\setlength{\parskip}{4pt}",
            r"\begin{document}",
            r"{\Large\bfseries CLAIM Case Studies (\#1--\#10): Verified Audit Portfolio}\\[3pt]",
            r"{\small Generated deterministically from \texttt{claim\_core.py}, \texttt{profiles/profile\_check.py}, \texttt{profiles/case\_*.json}, and \texttt{expected/layer2\_*} via \texttt{python reproduce\_cases.py --simulate}.}",
            r"\vspace{6pt}",
            r"\begin{center}\fbox{\parbox{0.96\linewidth}{\small\textbf{Evidence Scope Notice:} Cases \textbf{\#2--\#4 and \#6--\#10} are \textbf{Synthetic Scenarios}: their win vectors are generated deterministically from the stated $(n, k_{\text{clean}}, k_{\text{ood}})$ counts in \texttt{CASE\_AUDIT\_INPUTS} to demonstrate specific CLAIM gates (OOD shift, cluster $D_{\text{eff}}$, tie-handling, proxy-judge calibration, copy filtering, and non-text AST ablations); they are \textbf{not} empirical measurements. Case \textbf{\#5 (HypoBench 768)} recomputes yields from shipped \texttt{expected/layer2\_*} CSVs (reported as an \texttt{AUDIT} yield summary), and Case \textbf{\#1 (\texttt{hotel\_deception})} replays archived summary counts.}}\end{center}",
            r"\section*{1. Visual Comparison (Raw vs.\ Clean Win Rate vs.\ 1-Sided LCB)}",
            r"\begin{center}\includegraphics[width=0.98\linewidth]{fig1.png}\end{center}",
            r"\section*{2. Deterministic Case Study Summary Table}",
            r"\begin{center}\scriptsize\setlength{\tabcolsep}{3.5pt}",
            r"\begin{tabular}{rllrrrrrrrl}",
            r"\toprule",
            r"\# & Use Case & Basis & $m$ & $n_{\text{clean}}$ & $k_{\text{crit}}$ & Raw & Clean & LCB & OOD & CLAIM Verdict \\",
            r"\midrule",
            *table_rows,
            r"\bottomrule",
            r"\end{tabular}\end{center}",
            r"{\footnotesize\emph{Table Note:} Rows \#2--\#4 and \#6--\#10 use synthetic win vectors constructed from $(n, k, \text{OOD } k)$ rather than observed deployment data; row \#5 shows an aggregate corpus \texttt{AUDIT} yield rather than a single-hypothesis verdict.}",
            r"\section*{3. Case-by-Case Descriptions (\#1--\#10)}",
            r"\begingroup\sloppy",
            r"\begin{itemize}[leftmargin=1.4em,itemsep=3pt]",
            *case_items,
            r"\end{itemize}",
            r"\endgroup",
            r"\section*{4. Reproducibility}",
            r"Reproduce all profiles, CSV/JSON/LaTeX summaries, Figure 1, \texttt{CASE\_STUDIES.md}, and this PDF with:",
            r"\begin{verbatim}",
            "python aux_files/reproduce_cases.py --simulate --reps 5000 --out aux_files/case_studies \\",
            "  --fig aux_files/case_studies/fig1_case_studies.png --md aux_files/CASE_STUDIES.md \\",
            "  --tex aux_files/case_studies/case_studies_table.tex --pdf aux_files/case_studies/CASE_STUDIES.pdf",
            r"\end{verbatim}",
            r"\end{document}",
        ])
        tex_file = os.path.join(td, "report.tex")
        with open(tex_file, "w", encoding="utf-8") as f:
            f.write(tex_doc)
        for _ in range(2):
            res = subprocess.run([pdflatex, "-interaction=nonstopmode", "report.tex"], cwd=td, capture_output=True, text=True)
            if res.returncode != 0:
                err_lines = "\n".join(line for line in res.stdout.splitlines() if line.startswith("!") or "Error" in line or "Undefined" in line)
                raise RuntimeError(f"pdflatex failed:\n{err_lines}\n---\n{res.stdout[:2000]}\n{res.stderr}")
        os.makedirs(os.path.dirname(os.path.abspath(pdf_path)), exist_ok=True)
        shutil.copy2(os.path.join(td, "report.pdf"), pdf_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true", help="Run profile_check.simulate() on every profile")
    ap.add_argument("--reps", type=int, default=5000)
    ap.add_argument("--out", default=os.path.join(ROOT, "aux_files", "case_studies"), help="Directory to write summary JSON/CSV (pass '' to skip)")
    ap.add_argument("--fig", default=os.path.join(ROOT, "aux_files", "case_studies", "fig1_case_studies.png"), help="Path to save 300-DPI Figure 1 PNG (pass '' to skip)")
    ap.add_argument("--md", default=os.path.join(ROOT, "aux_files", "CASE_STUDIES.md"), help="Path to save Markdown CASE_STUDIES.md (pass '' to skip)")
    ap.add_argument("--tex", default=os.path.join(ROOT, "aux_files", "case_studies", "case_studies_table.tex"), help="Path to save LaTeX table .tex (pass '' to skip)")
    ap.add_argument("--pdf", default=os.path.join(ROOT, "aux_files", "case_studies", "CASE_STUDIES.pdf"), help="Path to compile descriptive PDF report (pass '' to skip)")
    args = ap.parse_args()

    prof_paths = sorted(glob.glob(os.path.join(ROOT, "profiles", "case_*.json")))
    assert len(prof_paths) == 10, f"Expected 10 case profiles, found {len(prof_paths)}"

    rows = []
    hb = load_hypobench_summary()

    for path in prof_paths:
        fname = os.path.basename(path)
        meta = CASE_META[fname]
        prof = json.load(open(path, encoding="utf-8"))
        errs, warns, notes, plan = P.check(prof)
        fp = P.fingerprint(prof)[:16]
        c, d = prof["constants"], prof["design"]
        m, n = d["n_hypotheses_m"], d["pairs_per_split_planned"]
        p_exp = d["expected_true_win_rate"]

        kc = k_crit(n, m, c["thr"], c["alpha"], c["min_clean_n"])
        p1 = round(P.power_one(n, p_exp, m, c["thr"], c["alpha"], c["min_clean_n"]), 4)
        mde1 = mde_1split(n, m, c["thr"], c["alpha"], c["min_clean_n"], d["target_power"])

        rec = {
            **meta,
            "file": fname,
            "profile_name": prof["profile_name"],
            "fingerprint": fp,
            "status": plan.get("status"),
            "errors": len(errs),
            "m": m,
            "n_planned": n,
            "k_crit": kc,
            "mde_1split": mde1,
            "power_1split": p1,
            "mde_2split": plan.get("minimum_detectable_true_win_rate"),
            "power_2split": plan.get("power_cal_and_test"),
        }

        audit_in = CASE_AUDIT_INPUTS[fname]
        if audit_in is not None:
            rec.update(eval_case_counts(m=m, **audit_in))
        else:
            rec.update({
                "n_clean": None,
                "k_raw": None,
                "k_clean": None,
                "ood_n": None,
                "ood_k": None,
                "raw_pct_exact": None,
                "clean_pct_exact": None,
                "lcb_bonf": None,
                "p_exact": None,
                "ood_pct": None,
                "scope_status": f"AUDIT: {hb['strict_certified']} strict / {hb['selected_certified']} selected",
                "certified": True,
            })

        if args.simulate:
            sim = P.simulate(prof, reps=args.reps, seed=20261212)
            rec["sim_fwer_cal"] = round(sim["all_null_at_threshold"]["family_wise_false_claim"]["cal"], 4)
            rec["sim_fwer_cross"] = round(sim["all_null_at_threshold"]["family_wise_false_claim"]["cross_domain"], 4)

        assert not errs, f"{fname} failed profile_check: {errs}"
        assert rec["status"] == "VALIDATED", f"{fname} not VALIDATED: warnings={warns}"
        rows.append(rec)

    df = pd.DataFrame(rows)
    cols = ["profile_name", "fingerprint", "status", "m", "n_planned", "k_crit", "clean_pct_exact", "lcb_bonf", "ood_pct", "scope_status"]
    if args.simulate:
        cols += ["sim_fwer_cal", "sim_fwer_cross"]
    print(df[cols].to_string(index=False))

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        df.to_csv(os.path.join(args.out, "cases_summary.csv"), index=False)
        with open(os.path.join(args.out, "cases_summary.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
    if args.fig:
        plot_figure_1(rows, hb, args.fig)
        print(f"Saved Figure 1 to {args.fig}")
    if args.md:
        write_markdown(rows, hb, args.md)
        print(f"Saved Markdown to {args.md}")
    if args.tex:
        write_latex(rows, hb, args.tex)
        print(f"Saved LaTeX table to {args.tex}")
    if args.pdf:
        write_pdf(rows, hb, args.fig, args.pdf)
        print(f"Saved PDF report to {args.pdf}")


if __name__ == "__main__":
    main()
