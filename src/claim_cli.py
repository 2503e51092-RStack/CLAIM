#!/usr/bin/env python3
"""Command-line interface for CLAIM v2.6.1 (audit, plan, verify)."""

import argparse
import hashlib
import json
import os
import sys
from typing import Optional, Sequence

import numpy as np
import pandas as pd

import claim_core as C

FROZEN_SHA256 = {
    "claim_core.py": "2fc2fc1f249ffc5f2117320b954bede8ed9b7fa7d777a5e28f97aedfabc6b668",
    "claim_fast.py": "70b1d15d456d13e79af0b508c14bc69f03d878508c53633fdb56534038606a5b",
}


def _load_pairwise_csv(path: str, prefix: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = ["output_a", "output_b", "winner"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required column(s): {', '.join(missing)}")
    out = df.copy()
    out["_winner_norm"] = out["winner"].astype(str).str.strip().str.upper()
    out = out[out["_winner_norm"].isin(["A", "B"])].reset_index(drop=True)
    if len(out) == 0:
        raise ValueError(f"{path} contains zero decisive ('A'/'B') rows.")
    if "id" in out.columns:
        out["_pair_id"] = out["id"].astype(str)
    else:
        out["_pair_id"] = [f"{prefix}_{i}" for i in range(len(out))]
    return out


def cmd_audit(args: argparse.Namespace) -> int:
    dec = _load_pairwise_csv(args.csv, "pair")
    if len(dec) < 2:
        raise ValueError("Need at least 2 decisive rows to split into calibration and test.")
    shuffled = dec.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    mid = int(len(shuffled) * args.cal_frac)
    if mid < 1 or mid >= len(shuffled):
        raise ValueError("Calibration split resulted in an empty split; adjust --cal-frac or provide more rows.")

    cal_df, test_df = shuffled.iloc[:mid], shuffled.iloc[mid:]
    tic = None if args.no_tic else C.TextPromptShortcutDetector()
    cal_leak = tic.flag_shortcuts(cal_df["output_a"].tolist(), cal_df["output_b"].tolist()) if tic else None
    test_leak = tic.flag_shortcuts(test_df["output_a"].tolist(), test_df["output_b"].tolist()) if tic else None

    ood_wins = ood_ids = ood_leak = None
    require_ood = False
    if args.ood_csv:
        ood_df = _load_pairwise_csv(args.ood_csv, "ood")
        ood_wins = {args.hypothesis: (ood_df["_winner_norm"] == "A").astype(int).tolist()}
        ood_ids = ood_df["_pair_id"].tolist()
        ood_leak = tic.flag_shortcuts(ood_df["output_a"].tolist(), ood_df["output_b"].tolist()) if tic else None
        require_ood = True

    res_df = C.evaluate_hypotheses(
        cal_wins={args.hypothesis: (cal_df["_winner_norm"] == "A").astype(int).tolist()},
        test_wins={args.hypothesis: (test_df["_winner_norm"] == "A").astype(int).tolist()},
        cal_ids=cal_df["_pair_id"].tolist(),
        test_ids=test_df["_pair_id"].tolist(),
        leakage_flag=cal_leak,
        test_leakage_flag=test_leak,
        ood_leakage_flag=ood_leak,
        ood_wins=ood_wins,
        ood_ids=ood_ids,
        require_ood=require_ood,
        thr=args.thr,
        alpha=args.alpha / max(args.m, 1),
        min_clean_n=args.min_clean_n,
    )

    # Length residualization diagnostic (train-fitted on cal_df, evaluated on test_df)
    cal_wdiff = (
        cal_df["output_a"].astype(str).str.split().str.len()
        - cal_df["output_b"].astype(str).str.split().str.len()
    ).astype(float)
    test_wdiff = (
        test_df["output_a"].astype(str).str.split().str.len()
        - test_df["output_b"].astype(str).str.split().str.len()
    ).astype(float)
    san_cal = pd.DataFrame({"words_diff": cal_wdiff, "win": (cal_df["_winner_norm"] == "A").astype(float)})
    san_test = pd.DataFrame({"words_diff": test_wdiff, "win": (test_df["_winner_norm"] == "A").astype(float)})
    san = C.TextLengthSanitizer(("words_diff",)).fit(san_cal, feature_cols=("win",))
    test_len_adj = float(np.clip(san.transform(san_test)["win"].mean(), 0.0, 1.0))

    row = res_df.iloc[0].to_dict()
    row["bonferroni_m"] = args.m
    row["test_length_adjusted_win_rate"] = round(test_len_adj, 6)

    if args.json:
        print(json.dumps(row, indent=2, default=str))
    else:
        print(f"CLAIM v{C.__version__} Audit ({args.hypothesis})")
        print(f"  Verdict: {row['scope_status']} (in_domain={row['in_domain_confirmed']}, cross_domain={row['cross_domain_confirmed']})")
        print(f"  Test:    n_clean={row['n_test_clean']}, acc_raw={row['acc_test_raw']:.4f}, acc_clean={row['acc_test_clean']:.4f}, LCB={row['lcb_bonf_test']:.4f} (thr={args.thr:.2f}, alpha/m={args.alpha / max(args.m, 1):.5f})")
        print(f"  Length:  test_length_adjusted_win_rate={test_len_adj:.4f}")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    prof_dir = os.path.join(here, "profiles")
    if not os.path.isdir(prof_dir):
        prof_dir = os.path.join(os.path.dirname(here), "profiles")
    if prof_dir not in sys.path:
        sys.path.insert(0, prof_dir)
    import profile_check as P

    with open(args.profile, encoding="utf-8") as f:
        prof = json.load(f)
    errs, warns, notes, plan = P.check(prof)
    out = {"fingerprint": P.fingerprint(prof)[:16], "errors": errs, "warnings": warns, "notes": notes, "plan": plan}
    if args.simulate:
        out["simulation"] = P.simulate(prof, reps=args.reps)
    print(json.dumps(out, indent=2))
    return 1 if errs else 0


def cmd_verify(_: argparse.Namespace) -> int:
    root = os.path.dirname(os.path.abspath(__file__))
    all_ok = True
    for fname, expected in FROZEN_SHA256.items():
        path = os.path.join(root, fname)
        actual = hashlib.sha256(open(path, "rb").read()).hexdigest()
        ok = actual == expected
        all_ok = all_ok and ok
        status = "OK" if ok else "MISMATCH"
        print(f"[{status}] {fname}: {actual}")
    return 0 if all_ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="claim-gate", description="CLAIM v2.6.1 CLI: audit pairwise CSVs, plan power profiles, and verify frozen checksums.")
    sub = ap.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Audit a pairwise CSV using claim_core.evaluate_hypotheses")
    p_audit.add_argument("csv", help="CSV with columns output_a, output_b, winner ('A'/'B'/'tie')")
    p_audit.add_argument("--ood-csv", default=None, help="Optional OOD pairwise CSV for cross-domain non-inferiority")
    p_audit.add_argument("--hypothesis", default="H1", help="Hypothesis label (default: H1)")
    p_audit.add_argument("--m", type=int, default=1, help="Pre-registered family size for Bonferroni alpha/m (default: 1)")
    p_audit.add_argument("--alpha", type=float, default=C.ALPHA, help=f"Family-wise alpha (default: {C.ALPHA})")
    p_audit.add_argument("--thr", type=float, default=C.THR, help=f"Composite null margin (default: {C.THR})")
    p_audit.add_argument("--min-clean-n", type=int, default=C.MIN_CLEAN_N, help=f"Minimum clean pairs per split (default: {C.MIN_CLEAN_N})")
    p_audit.add_argument("--cal-frac", type=float, default=0.5, help="Fraction of decisive pairs assigned to calibration (default: 0.5)")
    p_audit.add_argument("--seed", type=int, default=42, help="Split shuffle seed (default: 42)")
    p_audit.add_argument("--no-tic", action="store_true", help="Disable TextPromptShortcutDetector leakage flagging")
    p_audit.add_argument("--json", action="store_true", help="Print JSON output")
    p_audit.set_defaults(func=cmd_audit)

    p_plan = sub.add_parser("plan", help="Validate and simulate a client evaluation profile JSON")
    p_plan.add_argument("profile", help="Path to profile JSON (e.g., profiles/client_profile_template.json)")
    p_plan.add_argument("--simulate", action="store_true", help="Run Monte Carlo error-control simulation")
    p_plan.add_argument("--reps", type=int, default=5000, help="Simulation replications (default: 5000)")
    p_plan.set_defaults(func=cmd_plan)

    p_verify = sub.add_parser("verify", help="Verify SHA-256 checksums of frozen claim_core.py and claim_fast.py")
    p_verify.set_defaults(func=cmd_verify)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
