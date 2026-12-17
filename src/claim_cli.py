#!/usr/bin/env python3
"""Command-line interface for CLAIM v2.6.1 (audit, plan, verify)."""

import argparse
import hashlib
import json
import os
import sys
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import claim_core as C

FROZEN_SHA256 = {
    "claim_core.py": "2fc2fc1f249ffc5f2117320b954bede8ed9b7fa7d777a5e28f97aedfabc6b668",
    "claim_fast.py": "70b1d15d456d13e79af0b508c14bc69f03d878508c53633fdb56534038606a5b",
}


def _load_pairwise_csv(path: str, prefix: str, score_col: Optional[str] = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = ["output_a", "output_b", "winner"]
    if score_col:
        required.append(score_col)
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
    out["_words_diff"] = (
        out["output_a"].astype(str).str.split().str.len()
        - out["output_b"].astype(str).str.split().str.len()
    ).astype(float)
    return out


def _split_sha256(ids: Sequence[str]) -> str:
    payload = "\n".join(str(x) for x in ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_prelocked_splits(
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    score_col = getattr(args, "score_col", None)
    if args.cal_csv or args.test_csv:
        if not (args.cal_csv and args.test_csv):
            raise ValueError("Both --cal-csv and --test-csv must be provided together.")
        if args.csv:
            raise ValueError("Pass either positional `csv` with --split-col OR --cal-csv/--test-csv, not both.")
        cal_df = _load_pairwise_csv(args.cal_csv, "cal", score_col=score_col)
        test_df = _load_pairwise_csv(args.test_csv, "test", score_col=score_col)
        train_df = _load_pairwise_csv(args.train_csv, "train", score_col=score_col) if args.train_csv else None
        ood_df = _load_pairwise_csv(args.ood_csv, "ood", score_col=score_col) if args.ood_csv else None
        return cal_df, test_df, ood_df, train_df

    if not args.csv:
        raise ValueError("Provide either --cal-csv and --test-csv, or a `csv` containing a pre-locked split column.")

    raw = pd.read_csv(args.csv)
    split_col = args.split_col
    if split_col not in raw.columns:
        raise ValueError(
            f"{args.csv} has no '{split_col}' column. Refusing to invent an in-process random split "
            "(re-running seeds allows split fishing). Provide --cal-csv and --test-csv, or add a "
            f"'{split_col}' column with 'cal' and 'test' labels."
        )

    all_df = _load_pairwise_csv(args.csv, "row", score_col=score_col)
    split_norm = all_df[split_col].astype(str).str.strip().str.lower()
    cal_df = all_df[split_norm == "cal"].reset_index(drop=True)
    test_df = all_df[split_norm == "test"].reset_index(drop=True)
    if len(cal_df) == 0 or len(test_df) == 0:
        raise ValueError(f"Column '{split_col}' in {args.csv} must contain non-empty 'cal' and 'test' splits.")

    train_rows = all_df[split_norm == "train"].reset_index(drop=True)
    train_df = _load_pairwise_csv(args.train_csv, "train", score_col=score_col) if args.train_csv else (
        train_rows if len(train_rows) > 0 else None
    )
    if args.ood_csv:
        ood_df = _load_pairwise_csv(args.ood_csv, "ood", score_col=score_col)
    else:
        ood_rows = all_df[split_norm == "ood"].reset_index(drop=True)
        ood_df = ood_rows if len(ood_rows) > 0 else None
    return cal_df, test_df, ood_df, train_df


def _wins_from_df(df: pd.DataFrame, score_vals: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    first_is_a = (df["_winner_norm"] == "A").to_numpy(dtype=bool)
    if score_vals is None:
        return first_is_a.astype(int), np.ones(len(df), dtype=bool)
    vals = np.asarray(score_vals, dtype=float)
    non_tie = np.isfinite(vals) & (np.abs(vals) >= 1e-12)
    pred_a = vals > 0.0
    wins = (pred_a == first_is_a).astype(int)
    return wins, non_tie


def cmd_audit(args: argparse.Namespace) -> int:
    cal_df, test_df, ood_df, train_df = _load_prelocked_splits(args)

    tic = None if args.no_tic else C.TextPromptShortcutDetector()
    cal_leak = tic.flag_shortcuts(cal_df["output_a"].tolist(), cal_df["output_b"].tolist()) if tic else None
    test_leak = tic.flag_shortcuts(test_df["output_a"].tolist(), test_df["output_b"].tolist()) if tic else None
    ood_leak = tic.flag_shortcuts(ood_df["output_a"].tolist(), ood_df["output_b"].tolist()) if (tic and ood_df is not None) else None

    score_col = args.score_col
    if score_col and train_df is None:
        raise ValueError(
            "--score-col requires a separate training split (--train-csv or 'train' rows in --split-col) "
            "so TextLengthSanitizer is not fitted on 'cal' before gating 'cal'."
        )
    fit_df = train_df if train_df is not None else cal_df
    fit_source = "train" if train_df is not None else "cal"

    if score_col:
        san = C.TextLengthSanitizer(("words_diff",)).fit(
            pd.DataFrame({"words_diff": fit_df["_words_diff"], "score": fit_df[score_col].astype(float)}),
            feature_cols=("score",),
        )
        cal_res = san.transform(pd.DataFrame({"words_diff": cal_df["_words_diff"], "score": cal_df[score_col].astype(float)}))["score"].to_numpy()
        test_res = san.transform(pd.DataFrame({"words_diff": test_df["_words_diff"], "score": test_df[score_col].astype(float)}))["score"].to_numpy()
        cal_wins_arr, cal_nt = _wins_from_df(cal_df, cal_res)
        test_wins_arr, test_nt = _wins_from_df(test_df, test_res)
        cal_df = cal_df[cal_nt].reset_index(drop=True)
        test_df = test_df[test_nt].reset_index(drop=True)
        cal_wins_arr = cal_wins_arr[cal_nt]
        test_wins_arr = test_wins_arr[test_nt]
        if cal_leak is not None:
            cal_leak = np.asarray(cal_leak, dtype=bool)[cal_nt]
        if test_leak is not None:
            test_leak = np.asarray(test_leak, dtype=bool)[test_nt]

        ood_wins = ood_ids = None
        if ood_df is not None:
            ood_res = san.transform(pd.DataFrame({"words_diff": ood_df["_words_diff"], "score": ood_df[score_col].astype(float)}))["score"].to_numpy()
            ood_wins_arr, ood_nt = _wins_from_df(ood_df, ood_res)
            ood_df = ood_df[ood_nt].reset_index(drop=True)
            ood_wins = {args.hypothesis: ood_wins_arr[ood_nt].tolist()}
            ood_ids = ood_df["_pair_id"].tolist()
            if ood_leak is not None:
                ood_leak = np.asarray(ood_leak, dtype=bool)[ood_nt]
        length_residualized_in_gate = True
        test_len_adj = float(np.mean(test_wins_arr)) if len(test_wins_arr) else 0.0
    else:
        cal_wins_arr, _ = _wins_from_df(cal_df)
        test_wins_arr, _ = _wins_from_df(test_df)
        ood_wins = {args.hypothesis: _wins_from_df(ood_df)[0].tolist()} if ood_df is not None else None
        ood_ids = ood_df["_pair_id"].tolist() if ood_df is not None else None
        length_residualized_in_gate = False
        # Diagnostic only: binary labels cannot be residualized upstream inside evaluate_hypotheses.
        san_cal = pd.DataFrame({"words_diff": fit_df["_words_diff"], "win": (fit_df["_winner_norm"] == "A").astype(float)})
        san_test = pd.DataFrame({"words_diff": test_df["_words_diff"], "win": (test_df["_winner_norm"] == "A").astype(float)})
        san = C.TextLengthSanitizer(("words_diff",)).fit(san_cal, feature_cols=("win",))
        test_len_adj = float(np.clip(san.transform(san_test)["win"].mean(), 0.0, 1.0))

    cal_ids = cal_df["_pair_id"].tolist()
    test_ids = test_df["_pair_id"].tolist()
    ledger = C.ValidationLedger()
    res_df = C.evaluate_hypotheses(
        cal_wins={args.hypothesis: cal_wins_arr.tolist()},
        test_wins={args.hypothesis: test_wins_arr.tolist()},
        cal_ids=cal_ids,
        test_ids=test_ids,
        leakage_flag=cal_leak,
        test_leakage_flag=test_leak,
        ood_leakage_flag=ood_leak,
        ood_wins=ood_wins,
        ood_ids=ood_ids,
        ledger=ledger,
        require_ood=ood_df is not None,
        thr=args.thr,
        alpha=args.alpha / max(args.m, 1),
        min_clean_n=args.min_clean_n,
    )

    row: Dict[str, Any] = res_df.iloc[0].to_dict()
    row["bonferroni_m"] = args.m
    row["length_residualized_in_gate"] = length_residualized_in_gate
    row["length_sanitizer_fit_split"] = fit_source
    row["test_length_adjusted_win_rate"] = round(test_len_adj, 6)
    row["split_hashes"] = {
        "cal_sha256": _split_sha256(cal_ids),
        "test_sha256": _split_sha256(test_ids),
        "ood_sha256": _split_sha256(ood_ids) if ood_ids is not None else None,
    }

    if args.json:
        print(json.dumps(row, indent=2, default=str))
    else:
        print(f"CLAIM v{C.__version__} Audit ({args.hypothesis})")
        print(f"  Verdict: {row['scope_status']} (in_domain={row['in_domain_confirmed']}, cross_domain={row['cross_domain_confirmed']})")
        print(f"  Test:    n_clean={row['n_test_clean']}, acc_raw={row['acc_test_raw']:.4f}, acc_clean={row['acc_test_clean']:.4f}, LCB={row['lcb_bonf_test']:.4f} (thr={args.thr:.2f}, alpha/m={args.alpha / max(args.m, 1):.5f})")
        if length_residualized_in_gate:
            print(f"  Length:  gate inputs residualized on '{fit_source}' via '{score_col}' (test_win_rate={test_len_adj:.4f})")
        else:
            print(f"  Length:  binary labels NOT residualized in gate (diagnostic test_length_adjusted_win_rate={test_len_adj:.4f}; pass --score-col to residualize continuous scores)")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    try:
        from profiles import profile_check as P
    except ImportError:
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
    ap = argparse.ArgumentParser(prog="claim-gate", description="CLAIM v2.6.1 CLI: audit pre-split pairwise CSVs, plan power profiles, and verify frozen checksums.")
    sub = ap.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Audit pre-locked cal/test (and optional ood) pairwise CSVs using claim_core.evaluate_hypotheses")
    p_audit.add_argument("csv", nargs="?", default=None, help="Pre-split CSV with columns output_a, output_b, winner ('A'/'B'/'tie') and a split column (--split-col)")
    p_audit.add_argument("--split-col", default="split", help="Column in `csv` assigning rows to 'cal', 'test', and optional 'ood'/'train' (default: split)")
    p_audit.add_argument("--cal-csv", default=None, help="Pre-locked calibration CSV (alternative to positional `csv` with --split-col)")
    p_audit.add_argument("--test-csv", default=None, help="Pre-locked test CSV (must be paired with --cal-csv)")
    p_audit.add_argument("--train-csv", default=None, help="Optional dedicated training CSV for fitting TextLengthSanitizer with --score-col")
    p_audit.add_argument("--ood-csv", default=None, help="Optional OOD pairwise CSV for cross-domain non-inferiority")
    p_audit.add_argument("--score-col", default=None, help="Optional continuous hypothesis score (A minus B); requires --train-csv (or 'train' rows in --split-col) so TextLengthSanitizer residualizes scores before binarizing into the gate")
    p_audit.add_argument("--hypothesis", default="H1", help="Hypothesis label (default: H1)")
    p_audit.add_argument("--m", type=int, default=1, help="Pre-registered family size for Bonferroni alpha/m (default: 1)")
    p_audit.add_argument("--alpha", type=float, default=C.ALPHA, help=f"Family-wise alpha (default: {C.ALPHA})")
    p_audit.add_argument("--thr", type=float, default=C.THR, help=f"Composite null margin (default: {C.THR})")
    p_audit.add_argument("--min-clean-n", type=int, default=C.MIN_CLEAN_N, help=f"Minimum clean pairs per split (default: {C.MIN_CLEAN_N})")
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
