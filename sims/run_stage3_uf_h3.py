#!/usr/bin/env python3
r"""Stage 3 UltraFeedback H3 (`markdown_format`) Secondary Diagnostic Check under Option A v2.7.0.

Runs locally where `g:\CLAIM\work\uf_check\ultrafeedback_audit*.csv` (or
`public_audit/ultrafeedback_audit_tie_preserving.csv`) is present.
Inspects feature distributions, evaluates `TextLengthSanitizerV270` (Option A)
on `H3` (`markdown_format`) and any paired score columns present, and records
whether each feature is certifiable or refused (with exact refusal reasons).

Usage:
    python sims/run_stage3_uf_h3.py --uf-dir g:\CLAIM\work\uf_check --out reports/stage3_uf_h3_v270.csv
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
if (ROOT / "src").exists():
    sys.path.insert(0, str(ROOT / "src"))

import claim_v270 as v270


def audit_csv(csv_path: pathlib.Path) -> list[dict]:
    df = pd.read_csv(csv_path)
    rows = []
    if "words_diff" not in df.columns:
        rows.append(dict(
            source_csv=csv_path.name, n_rows=len(df), feature="(summary_table_only)",
            certifiable=False, n_fit=0, n_unique_fit=0, tail_scale_ratio=np.nan,
            bias_z=np.nan, nonlin_rms_z=np.nan, reasons="no_item_level_words_diff_column",
        ))
        return rows

    score_cols = [
        c for c in df.columns
        if c != "words_diff"
        and pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and c.lower() not in {"id", "pair_id", "winner", "label", "y", "split"}
    ]
    for col in score_cols:
        # Check default fail-closed outcome
        default_error = ""
        try:
            v270.TextLengthSanitizerV270(("words_diff",)).fit(df[["words_diff", col]], feature_cols=(col,))
            default_accepted = True
        except (ValueError, TypeError) as exc:
            default_accepted = False
            default_error = str(exc)

        # Diagnostic fit to capture exact telemetry
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            try:
                san = v270.TextLengthSanitizerV270(("words_diff",)).fit(
                    df[["words_diff", col]],
                    feature_cols=(col,),
                    allow_small_train=True,
                    allow_discrete=True,
                    allow_nonlinear=True,
                    allow_heavy_tails=True,
                    allow_ridge=True,
                )
                p = san.params_[col]
                reasons = []
                if p.discrete_score_warning:
                    reasons.append("discrete")
                if p.small_train_warning:
                    reasons.append("small_train")
                if p.leverage_warning:
                    reasons.append("train_leverage")
                if p.heavy_tail_warning:
                    reasons.append("heavy_tail")
                if p.unidentifiable_confounder_warning:
                    reasons.append("unidentifiable_confounder")
                if p.linear_assumption_flagged:
                    reasons.append("nonlinear")
                rows.append(dict(
                    source_csv=csv_path.name,
                    n_rows=len(df),
                    feature=col,
                    default_accepted=default_accepted,
                    certifiable=bool(p.certifiable),
                    n_fit=int(p.n_fit),
                    n_unique_fit=int(p.n_unique_fit),
                    tail_scale_ratio=round(float(p.tail_scale_ratio), 4),
                    bias_z=round(float(p.slope_leverage_bias_z), 4),
                    nonlin_rms_z=round(float(p.nonlin_rms_z), 4),
                    reasons=";".join(reasons) if reasons else "certifiable",
                    default_error=default_error[:180],
                ))
            except Exception as exc:
                rows.append(dict(
                    source_csv=csv_path.name, n_rows=len(df), feature=col,
                    default_accepted=False, certifiable=False, n_fit=0, n_unique_fit=0,
                    tail_scale_ratio=np.nan, bias_z=np.nan, nonlin_rms_z=np.nan,
                    reasons=f"fit_error:{type(exc).__name__}", default_error=str(exc)[:180],
                ))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uf-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("reports/stage3_uf_h3_v270.csv"))
    args = ap.parse_args()

    csvs = sorted(args.uf_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {args.uf_dir}")

    all_rows = []
    for p in csvs:
        all_rows.extend(audit_csv(p))

    out_df = pd.DataFrame(all_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(out_df.to_string(index=False))
    print(f"\nSaved {len(out_df)} rows -> {args.out}")


if __name__ == "__main__":
    main()
