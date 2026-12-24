#!/usr/bin/env python3
"""Stage 3 Length Stress-Test Suite: raw vs v2.6.2 vs pair_tie_preserving vs v2.7.0 (Option A).

Produces `stage3_length_stress.csv` comparing four length-handling pipelines across
equal-length, unequal-length, 50%-sparse-ties, nonlinear (log1p), Poisson count-diff,
and 1%-outlier regimes (H0: p <= 0.55, one-sided exact binomial alpha=0.05).

Run from repo root (`D:\CLAIM-v2-paper` or `g:\CLAIM-v2-paper`):
    python sims/run_stage3_stress.py --out reports/stage3_length_stress.csv
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import warnings
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = pathlib.Path(__file__).resolve().parent.parent
if (ROOT / "src").exists():
    sys.path.insert(0, str(ROOT / "src"))

import claim_v270 as v270

try:
    import claim_core as C_CORE
except ImportError:
    C_CORE = None

SEED = 20261228
TIE_TOL = 1e-12
P0 = 0.55
ALPHA = 0.05


def _v262_fit_transform(tr_df: pd.DataFrame, te_df: pd.DataFrame, clip: bool) -> np.ndarray:
    """Use frozen claim_core.TextLengthSanitizer when available, else exact OLS-centered replica."""
    if C_CORE is not None:
        san = C_CORE.TextLengthSanitizer(("words_diff",)).fit(tr_df, feature_cols=("score",))
        return san.transform(te_df, clip=clip)["score"].to_numpy(dtype=float)
    # Exact replica of frozen v2.6.2 centered residualization (subtracts intercept + slope * wd)
    X_tr = np.column_stack([np.ones(len(tr_df)), tr_df["words_diff"].to_numpy(dtype=float)])
    y_tr = tr_df["score"].to_numpy(dtype=float)
    coef, *_ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
    res_tr = y_tr - X_tr @ coef
    lo, hi = float(np.quantile(res_tr, 0.01)), float(np.quantile(res_tr, 0.99))
    X_te = np.column_stack([np.ones(len(te_df)), te_df["words_diff"].to_numpy(dtype=float)])
    res_te = te_df["score"].to_numpy(dtype=float) - X_te @ coef
    return np.clip(res_te, lo, hi) if clip else res_te


def _binom_reject(wins: np.ndarray, keep: np.ndarray) -> Tuple[bool, float, int]:
    n = int(keep.sum())
    if n < 50:
        return False, float("nan"), n
    k = int(wins[keep].sum())
    p = float(binom.sf(k - 1, n, P0)) if k > 0 else 1.0
    return bool(p <= ALPHA), float(k / n), n


def eval_regime(
    name: str,
    is_null: bool,
    gen_fn: Callable[[np.random.Generator, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    reps: int = 200,
    n_train: int = 2000,
    n_test: int = 5000,
    seed: int = SEED,
) -> List[dict]:
    rng = np.random.default_rng(seed)
    methods = ("raw", "v262_legacy", "pair_tie_preserving", "v270_optA")
    stats: Dict[str, dict] = {
        m: {"accepted": 0, "refused": 0, "rejected_h0": 0, "shares": [], "kept_n": []}
        for m in methods
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for _ in range(reps):
            wd_tr, sc_tr, wd_te, sc_te = gen_fn(rng, n_train, n_test)
            tr_df = pd.DataFrame({"words_diff": wd_tr, "score": sc_tr})
            te_df = pd.DataFrame({"words_diff": wd_te, "score": sc_te})
            raw_nt = np.isfinite(sc_te) & (np.abs(sc_te) >= TIE_TOL)

            # 1. Raw (unsanitized)
            rej, sh, nk = _binom_reject((sc_te > 0.0).astype(int), raw_nt)
            stats["raw"]["accepted"] += 1
            stats["raw"]["rejected_h0"] += int(rej)
            if np.isfinite(sh):
                stats["raw"]["shares"].append(sh)
            stats["raw"]["kept_n"].append(nk)

            # 2. Legacy v2.6.2 (centered, clip=True, breaks raw ties)
            res_262 = _v262_fit_transform(tr_df, te_df, clip=True)
            keep_262 = np.isfinite(res_262) & (np.abs(res_262) >= TIE_TOL)
            rej, sh, nk = _binom_reject((res_262 > 0.0).astype(int), keep_262)
            stats["v262_legacy"]["accepted"] += 1
            stats["v262_legacy"]["rejected_h0"] += int(rej)
            if np.isfinite(sh):
                stats["v262_legacy"]["shares"].append(sh)
            stats["v262_legacy"]["kept_n"].append(nk)

            # 3. Pair-only tie-preserving (v2.6.2 centered with clip=False + raw ties kept NaN)
            res_ptp = _v262_fit_transform(tr_df, te_df, clip=False)
            keep_ptp = raw_nt & np.isfinite(res_ptp) & (np.abs(res_ptp) >= TIE_TOL)
            rej, sh, nk = _binom_reject((res_ptp > 0.0).astype(int), keep_ptp)
            stats["pair_tie_preserving"]["accepted"] += 1
            stats["pair_tie_preserving"]["rejected_h0"] += int(rej)
            if np.isfinite(sh):
                stats["pair_tie_preserving"]["shares"].append(sh)
            stats["pair_tie_preserving"]["kept_n"].append(nk)

            # 4. Option A hardened v2.7.0 (uncentered, tie-preserving, fail-closed)
            try:
                san = v270.TextLengthSanitizerV270(("words_diff",)).fit(tr_df, feature_cols=("score",))
                res_270 = san.transform(te_df, clip=False)["score"].to_numpy(dtype=float)
                wins_270, keep_270 = v270.binarize_pairwise_v270(sc_te, res_270, np.ones(len(sc_te), dtype=bool))
                rej, sh, nk = _binom_reject(wins_270, keep_270)
                stats["v270_optA"]["accepted"] += 1
                stats["v270_optA"]["rejected_h0"] += int(rej)
                if np.isfinite(sh):
                    stats["v270_optA"]["shares"].append(sh)
                stats["v270_optA"]["kept_n"].append(nk)
            except ValueError:
                stats["v270_optA"]["refused"] += 1

    out_rows = []
    for m in methods:
        st = stats[m]
        acc = st["accepted"]
        out_rows.append(dict(
            regime=name,
            is_null=is_null,
            n_train=n_train,
            n_test=n_test,
            reps=reps,
            method=m,
            accepted=acc,
            refused=st["refused"],
            accept_rate=round(acc / reps, 4),
            reject_h0_count=st["rejected_h0"],
            reject_h0_rate_uncond=round(st["rejected_h0"] / reps, 4),
            reject_h0_rate_cond=round(st["rejected_h0"] / acc, 4) if acc else 0.0,
            mean_win_share=round(float(np.mean(st["shares"])), 4) if st["shares"] else float("nan"),
            mean_kept_n=round(float(np.mean(st["kept_n"])), 1) if st["kept_n"] else 0.0,
        ))
    return out_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("stage3_length_stress.csv"))
    ap.add_argument("--reps", type=int, default=200)
    args = ap.parse_args()

    regimes = [
        (
            "1_equal_len_null", True, 2000, 5000, SEED + 1,
            lambda rng, n1, n2: (
                (w1 := rng.normal(0.0, 5.0, n1)), 0.5 * w1 + rng.normal(0.0, 1.0, n1),
                (w2 := rng.normal(0.0, 5.0, n2)), 0.5 * w2 + rng.normal(0.0, 1.0, n2),
            ),
        ),
        (
            "2_equal_len_edge04", False, 2000, 5000, SEED + 2,
            lambda rng, n1, n2: (
                (w1 := rng.normal(0.0, 5.0, n1)), 0.4 + 0.5 * w1 + rng.normal(0.0, 1.0, n1),
                (w2 := rng.normal(0.0, 5.0, n2)), 0.4 + 0.5 * w2 + rng.normal(0.0, 1.0, n2),
            ),
        ),
        (
            "3_unequal_len_null", True, 2000, 5000, SEED + 3,
            lambda rng, n1, n2: (
                (w1 := rng.normal(10.0, 5.0, n1)), 0.5 * w1 + rng.normal(0.0, 1.0, n1),
                (w2 := rng.normal(10.0, 5.0, n2)), 0.5 * w2 + rng.normal(0.0, 1.0, n2),
            ),
        ),
        (
            "4_unequal_len_edge04", False, 2000, 5000, SEED + 4,
            lambda rng, n1, n2: (
                (w1 := rng.normal(10.0, 5.0, n1)), 0.4 + 0.5 * w1 + rng.normal(0.0, 1.0, n1),
                (w2 := rng.normal(10.0, 5.0, n2)), 0.4 + 0.5 * w2 + rng.normal(0.0, 1.0, n2),
            ),
        ),
        (
            "5_sparse_50pct_ties_null", True, 4000, 5000, SEED + 5,
            lambda rng, n1, n2: (
                (w1 := rng.normal(10.0, 5.0, n1)),
                np.where(rng.random(n1) < 0.50, 0.0, 0.5 * w1 + rng.normal(0.0, 1.0, n1)),
                (w2 := rng.normal(10.0, 5.0, n2)),
                np.where(rng.random(n2) < 0.50, 0.0, 0.5 * w2 + rng.normal(0.0, 1.0, n2)),
            ),
        ),
        (
            "6_nonlinear_log1p_null", True, 2000, 5000, SEED + 6,
            lambda rng, n1, n2: (
                (w1 := rng.normal(10.0, 5.0, n1)), np.sign(w1) * np.log1p(np.abs(w1)) + rng.normal(0.0, 1.0, n1),
                (w2 := rng.normal(10.0, 5.0, n2)), np.sign(w2) * np.log1p(np.abs(w2)) + rng.normal(0.0, 1.0, n2),
            ),
        ),
        (
            "7_poisson_count_null", True, 4000, 5000, SEED + 7,
            lambda rng, n1, n2: (
                (lb1 := np.maximum(10.0, rng.normal(50.0, 15.0, n1))),
                (la1 := np.maximum(10.0, lb1 + rng.normal(15.0, 8.0, n1))),
                (lb2 := np.maximum(10.0, rng.normal(50.0, 15.0, n2))),
                (la2 := np.maximum(10.0, lb2 + rng.normal(15.0, 8.0, n2))),
            ) and (
                la1 - lb1, (rng.poisson(0.05 * la1) - rng.poisson(0.05 * lb1)).astype(float),
                la2 - lb2, (rng.poisson(0.05 * la2) - rng.poisson(0.05 * lb2)).astype(float),
            ),
        ),
        (
            "8_outliers_1pct_linear_null", True, 2000, 5000, SEED + 8,
            lambda rng, n1, n2: (
                (w1 := rng.normal(10.0, 5.0, n1)),
                0.5 * w1 + np.where(rng.random(n1) < 0.01, rng.normal(0.0, 50.0, n1), rng.normal(0.0, 1.0, n1)),
                (w2 := rng.normal(10.0, 5.0, n2)),
                0.5 * w2 + np.where(rng.random(n2) < 0.01, rng.normal(0.0, 50.0, n2), rng.normal(0.0, 1.0, n2)),
            ),
        ),
    ]

    all_rows: List[dict] = []
    for name, is_null, n_tr, n_te, sd, fn in regimes:
        all_rows.extend(eval_regime(name, is_null, fn, reps=args.reps, n_train=n_tr, n_test=n_te, seed=sd))

    df = pd.DataFrame(all_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df[["regime", "is_null", "method", "accept_rate", "reject_h0_rate_uncond", "mean_win_share"]].to_string(index=False))
    print(f"\nSaved {len(df)} rows -> {args.out}")


if __name__ == "__main__":
    main()
