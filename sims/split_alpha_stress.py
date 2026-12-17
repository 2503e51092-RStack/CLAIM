#!/usr/bin/env python3
"""
Exact split-level FWER stress test comparing per-split gate thresholds (m=14, alpha=0.05, N=100).

Compares:
1. Current CLAIM (alpha/m on cal, test, ood)
2. sqrt(alpha/m) on cal+test, alpha/m on ood
3. sqrt(alpha/m) on cal+test, OOD free (1)

Across both shared-null configurations and asymmetric single-split nulls
(only cal null or only test null).
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
for _p in (SRC, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import claim_core as C


def exact_pass_prob(n: int, p_true: float, p0: float, level: float) -> float:
    if level >= 1.0:
        return 1.0
    ks = np.arange(n + 2)
    sf = np.where(ks <= n, binom.sf(np.maximum(ks - 1, 0), n, p0), 0.0)
    sf[0] = 1.0
    crit = int(ks[np.argmax(sf <= level)]) if (sf <= level).any() else n + 1
    return float(binom.sf(crit - 1, n, p_true)) if crit <= n else 0.0


def run_stress(m: int = 14, alpha: float = C.ALPHA, n: int = 100) -> pd.DataFrame:
    a_m = alpha / m
    a_sq = math.sqrt(alpha / m)
    schemes = [
        ("Current (a/m, a/m, a/m)", (a_m, a_m, a_m)),
        ("sqrt(a/m) cal+test, a/m OOD", (a_sq, a_sq, a_m)),
        ("sqrt(a/m) cal+test, OOD free", (a_sq, a_sq, 1.0)),
    ]
    scenarios = [
        ("All 3 null\n(0.55, 0.55, 0.50)", (0.55, 0.55, 0.50)),
        ("Both in-domain null\n(0.55, 0.55, 0.80)", (0.55, 0.55, 0.80)),
        ("OOD null only\n(0.80, 0.80, 0.50)", (0.80, 0.80, 0.50)),
        ("Only cal null\n(0.55, 0.85, 0.85)", (0.55, 0.85, 0.85)),
        ("Only test null\n(0.85, 0.55, 0.85)", (0.85, 0.55, 0.85)),
    ]
    rows = []
    for s_name, (ac, at, ao) in schemes:
        for sc_name, (pc, pt, po) in scenarios:
            rc = exact_pass_prob(n, pc, C.THR, ac)
            rt = exact_pass_prob(n, pt, C.THR, at)
            ro = exact_pass_prob(n, po, C.THR - C.OOD_NI_MARGIN, ao)
            p_hyp = rc * rt * ro
            rows.append(
                {
                    "scheme": s_name,
                    "scenario": sc_name,
                    "p_hyp": p_hyp,
                    "union_bound": m * p_hyp,
                    "fwer": 1.0 - (1.0 - p_hyp) ** m,
                }
            )
    return pd.DataFrame(rows)


def make_figure(df: pd.DataFrame, out_png: str) -> None:
    plt.rcParams.update({"font.size": 9.4, "axes.spines.top": False, "axes.spines.right": False})
    scenarios = list(dict.fromkeys(df["scenario"]))
    schemes = list(dict.fromkeys(df["scheme"]))
    colors = ["#0f766e", "#d97706", "#dc2626"]

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=180)
    x = np.arange(len(scenarios))
    w = 0.25
    for idx, (sch, clr) in enumerate(zip(schemes, colors)):
        sub = df[df["scheme"] == sch]
        vals = [float(sub[sub["scenario"] == sc]["fwer"].iloc[0]) for sc in scenarios]
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=clr, label=sch)
        for bar, v in zip(bars, vals):
            if v >= 0.01:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.018,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                )

    ax.axhline(C.ALPHA, color="#0f172a", ls="--", lw=1.3, label=f"FWER budget (alpha={C.ALPHA:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Exact Family-Wise Error Rate (FWER)")
    ax.set_title("Per-Split Gate Thresholds Under Shared vs. Single-Split Nulls (m=14, N=100)")
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, fontsize=8.4)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=180)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--fig",
        default=os.path.join(ROOT, "aux_files", "experiments", "queue_assets", "ch18_split_alpha_stress.png"),
    )
    args = ap.parse_args()
    df = run_stress()
    make_figure(df, args.fig)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
