#!/usr/bin/env python3
"""Analytical binary ICC verification for R6 cluster-correlated Bernoulli trials."""
from __future__ import annotations

import pathlib
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm

ROOT = pathlib.Path(__file__).resolve().parent.parent
P0 = 0.55


def analytical_bin_icc(rho: float, p0: float = P0) -> float:
    """Exact binary ICC for thresholded bivariate standard normal Z ~ N(0, [[1, rho], [rho, 1]])."""
    if rho <= 0.0:
        return 0.0
    thr = float(norm.ppf(p0))
    cov = np.array([[1.0, rho], [rho, 1.0]], dtype=float)
    p_both = float(multivariate_normal.cdf([thr, thr], mean=[0.0, 0.0], cov=cov))
    return (p_both - p0 * p0) / (p0 * (1.0 - p0))


def main() -> None:
    r6_path = ROOT / "work" / "stage2_repro" / "v2_confirmatory" / "r6_clustering.csv"
    df = pd.read_csv(r6_path)
    sub = df[df["adjustment"].str.startswith("deff_")][
        ["cluster_size", "latent_rho", "realized_bin_icc", "adjustment"]
    ].drop_duplicates()

    rows = []
    for _, r in sub.iterrows():
        cs = int(r["cluster_size"])
        rho = float(r["latent_rho"])
        mc_icc = float(r["realized_bin_icc"])
        exact_icc = analytical_bin_icc(rho)
        deff_exact = 1.0 + (cs - 1) * max(exact_icc, 0.0)
        n_eff_exact = max(int(round(250 / deff_exact)), 1)
        rows.append(
            {
                "cs": cs,
                "latent_rho": rho,
                "mc_bin_icc": round(mc_icc, 6),
                "exact_bin_icc": round(exact_icc, 6),
                "diff": round(mc_icc - exact_icc, 6),
                "mc_adj": r["adjustment"],
                "exact_n_eff": n_eff_exact,
            }
        )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
