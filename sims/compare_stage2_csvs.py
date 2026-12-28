#!/usr/bin/env python3
"""Compare Stage 2 reproduced CSVs against golden Part A CSVs.

Deterministic counts / string sets must match EXACTLY.
Monte Carlo rates (FWER, power, pass_rate, mean_FDP, mean_cal_acc, mean_raw_acc)
are checked against 3 * SE (using sqrt(p*(1-p)/reps), with floor sqrt(1/(4*reps))
for rates near 0 or 1, or paired golden FWER_se when present).
"""
from __future__ import annotations

import math
import pathlib
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd

GOLDEN_DIR: pathlib.Path = pathlib.Path(".")
REPRO_DIR: pathlib.Path = pathlib.Path(".")
DEFAULT_REPS = 20_000


def compare_table(rel_path: str, key_cols: List[str], det_cols: List[str], mc_cols: List[str], reps_col: str | None = "reps") -> Tuple[bool, str]:
    gp = GOLDEN_DIR / rel_path
    rp = REPRO_DIR / rel_path
    if not gp.exists() or not rp.exists():
        return False, f"[MISSING] {rel_path}: golden={gp.exists()}, repro={rp.exists()}"

    g = pd.read_csv(gp)
    r = pd.read_csv(rp)
    lines = [f"=== {rel_path} (golden={len(g)}, repro={len(r)}) ==="]
    ok = True
    if len(g) != len(r):
        lines.append(f"  [MISMATCH] row count: golden={len(g)} vs repro={len(r)}")
        ok = False

    if key_cols:
        m = g.merge(r, on=key_cols, suffixes=("_g", "_r"), how="outer", indicator=True)
        only_g = int((m["_merge"] == "left_only").sum())
        only_r = int((m["_merge"] == "right_only").sum())
        if only_g or only_r:
            lines.append(f"  [MISMATCH] unmatched keys: golden_only={only_g}, repro_only={only_r}")
            ok = False
        m = m[m["_merge"] == "both"].copy()
    else:
        m = pd.concat([g.add_suffix("_g"), r.add_suffix("_r")], axis=1)

    for c in det_cols:
        cg, cr = f"{c}_g", f"{c}_r"
        if cg not in m or cr not in m:
            continue
        if pd.api.types.is_numeric_dtype(m[cg]) and pd.api.types.is_numeric_dtype(m[cr]):
            same = (m[cg].fillna(-999999) == m[cr].fillna(-999999)) | (
                np.isclose(m[cg].fillna(0), m[cr].fillna(0), rtol=0, atol=1e-9)
            )
            diff_n = int((~same).sum())
            if diff_n:
                bad = m.loc[~same, key_cols + [cg, cr]].head(5)
                lines.append(f"  [MISMATCH DET] {c}: {diff_n} rows differ\n{bad.to_string(index=False)}")
                ok = False
            else:
                lines.append(f"  [EXACT] {c}: {len(m)}/{len(m)} match")
        else:
            same = m[cg].fillna("<NA>").astype(str) == m[cr].fillna("<NA>").astype(str)
            diff_n = int((~same).sum())
            if diff_n:
                bad = m.loc[~same, key_cols + [cg, cr]].head(5)
                lines.append(f"  [MISMATCH DET] {c}: {diff_n} rows differ\n{bad.to_string(index=False)}")
                ok = False
            else:
                lines.append(f"  [EXACT] {c}: {len(m)}/{len(m)} match")

    for c in mc_cols:
        cg, cr = f"{c}_g", f"{c}_r"
        if cg not in m or cr not in m:
            continue
        gv = pd.to_numeric(m[cg], errors="coerce").to_numpy()
        rv = pd.to_numeric(m[cr], errors="coerce").to_numpy()
        both_nan = np.isnan(gv) & np.isnan(rv)
        one_nan = np.isnan(gv) ^ np.isnan(rv)
        if one_nan.any():
            lines.append(f"  [MISMATCH MC] {c}: {int(one_nan.sum())} NaN mismatches")
            ok = False
        valid = ~both_nan & ~one_nan
        if not valid.any():
            continue
        reps = pd.to_numeric(m[f"{reps_col}_g"], errors="coerce").to_numpy() if (reps_col and f"{reps_col}_g" in m) else np.full(len(m), DEFAULT_REPS)
        # Two-independent-run comparison:
        #   SE_diff = sqrt(p_bar * (1 - p_bar) * (2 / reps)) for continuous/normal rates
        #   exact two-sided Fisher test when expected count is small (mean_k < 20)
        from scipy.stats import fisher_exact
        gvv, rvv, rr = gv[valid], rv[valid], reps[valid]
        adiff = np.abs(rvv - gvv)
        n_exact = int((adiff <= 1e-12).sum())
        p_pool = np.clip(0.5 * (gvv + rvv), 0.0, 1.0)
        se_diff = np.sqrt(np.maximum(p_pool * (1.0 - p_pool) * (2.0 / rr), 1e-16))
        z_diff = np.where(adiff <= 1e-12, 0.0, adiff / se_diff)
        # Also report single-run SE (sqrt(p*(1-p)/reps)) for transparency
        se_single = np.sqrt(np.maximum(np.clip(gvv, 0.0, 1.0) * (1.0 - np.clip(gvv, 0.0, 1.0)), 1.0 / rr) / rr)
        z_single = np.where(adiff <= 1e-12, 0.0, adiff / se_single)
        # Check flags:
        #   for rate columns in [0,1] (exclude mean_FDP / continuous? Fisher applies to integer counts k = round(p*reps))
        bad_flags = []
        rare_note = 0
        for idx_v in range(len(gvv)):
            if z_diff[idx_v] <= 3.0:
                continue
            kg = int(round(gvv[idx_v] * rr[idx_v]))
            kr = int(round(rvv[idx_v] * rr[idx_v]))
            if c in ("FWER", "power", "pass_rate") and (kg + kr < 40):
                _, fp = fisher_exact([[kg, int(rr[idx_v]) - kg], [kr, int(rr[idx_v]) - kr]])
                if fp >= 0.0027:  # 3-sigma two-sided equivalent
                    rare_note += 1
                    continue
            bad_flags.append(idx_v)
        max_adiff = float(adiff.max())
        max_z_diff = float(z_diff.max())
        max_z_single = float(z_single.max())
        n_over = len(bad_flags)
        status = "EXACT" if max_adiff <= 1e-12 else ("OK<=3SE_diff" if n_over == 0 else "MISMATCH>3SE_diff")
        extra = f", rare_fisher_ok={rare_note}" if rare_note else ""
        lines.append(f"  [{status}] {c}: exact={n_exact}/{int(valid.sum())}, max_abs_diff={max_adiff:.6g}, max_z_diff={max_z_diff:.2f}, max_z_single={max_z_single:.2f}, over_3se={n_over}{extra}")
        if n_over:
            bad_idx = np.where(valid)[0][bad_flags][:5]
            lines.append(m.iloc[bad_idx][key_cols + [cg, cr]].to_string(index=False))
            ok = False

    return ok, "\n".join(lines)


def main() -> None:
    global GOLDEN_DIR, REPRO_DIR
    GOLDEN_DIR = pathlib.Path(sys.argv[1])
    REPRO_DIR = pathlib.Path(sys.argv[2])
    specs = [
        ("v2_confirmatory/r1_clean_null.csv", ["regime", "m", "N", "p_true", "n_sig", "method"], ["reps"], ["FWER", "mean_FDP"], "reps"),
        ("v2_confirmatory/r1_clean_mixed.csv", ["regime", "m", "N", "p_true", "n_sig", "method"], ["reps"], ["FWER", "power", "mean_FDP"], "reps"),
        ("v2_confirmatory/r2_correlated_rw.csv", ["regime", "m", "N", "rho_hyp", "n_sig", "p_true", "method"], ["reps"], ["FWER", "power", "mean_FDP"], "reps"),
        ("v2_confirmatory/r3_length_confound.csv", ["regime", "scenario", "variant", "method"], ["is_false"], ["mean_cal_acc", "pass_rate"], None),
        ("v2_confirmatory/r4_tic_leakage.csv", ["regime", "tic_share", "variant", "method"], ["n_clean"], ["mean_raw_acc", "FWER"], None),
        ("v2_confirmatory/r5_ood_shift.csv", ["regime", "scenario", "p_id", "p_ood", "method"], [], ["pass_rate"], None),
        ("v2_confirmatory/r6_clustering.csv", ["regime", "cluster_size", "latent_rho", "adjustment", "method"], [], ["realized_bin_icc", "FWER"], None),
        ("v2_confirmatory/r7_winners_curse.csv", ["regime", "adjustment", "method"], [], ["FWER"], None),
        ("v2_confirmatory/admissibility_summary.csv", ["method"], ["n_null_cells", "admissible", "n_cells_rejected"], ["max_FWER"], None),
        ("v2_shp/shp_rule_summary.csv", ["split", "grouping", "feat_mode", "tic_on", "rule"], ["n_cal_raw", "n_test_raw", "n_ood_raw", "n_certified", "features"], [], None),
        ("v2_shp/shp_item_churn.csv", ["split", "grouping", "toggle", "rule"], ["n_before", "n_after", "entered", "exited", "entered_feats", "exited_feats"], [], None),
        ("v2_shp/shp_feature_details.csv", ["split", "config", "feature"], ["n_cal", "n_test", "n_ood", "n_pooled", "claim_v262", "claim_sqrt_2s", "claim_sqrt_ni", "holm_pooled", "rw_pooled", "e_unif_holm"], [], None),
    ]
    all_ok = True
    for rel, kc, dc, mc, rc in specs:
        ok, msg = compare_table(rel, kc, dc, mc, rc)
        print(msg)
        if not ok:
            all_ok = False
    print("\nOVERALL:", "PASS (zero unexplained mismatches)" if all_ok else "GAPS/MISMATCHES DETECTED (see above)")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
