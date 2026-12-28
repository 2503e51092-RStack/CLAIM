#!/usr/bin/env python3
"""
Track A1 + ASPLIT + RCLAIM — Real-Data Evaluation on Chatbot Arena 55k.

Applies:
  1. Outcome-blind ASPLIT pre-lock capacity pruning (m_eff <= m_submitted)
     using real Arena tie rates (winner_tie == 1) and prompt-length OOD
     routing (prompt_len >= 200), without peeking at win labels.
  2. SplitLedger SHA-256 lock on surviving hypotheses at m_eff.
  3. RCLAIM Lantern Arm diagnostics (PASS_LOCK, UNDERPOWERED, OOD_SHIFT,
     TIE_MIRAGE, STAT_NULL, EQUIVALENCE_NULL, n_req_claim_per_split).

Runs two evaluations on work/public_audit_cache/arena_55k/train.csv:
  - Part 1: Full-dataset Arena family audit (all pairs with >= 120 prompts),
    comparing ASPLIT m_eff vs unpruned m_submitted and generating RCLAIM Lantern diagnostics.
  - Part 2: Client-sized Monte Carlo (n_eval in {160, 400} raw prompts incl. ties,
    disjoint 50/50 pool/held-out, n_orient=40 leak-free orientation) across 200 draws.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "extensions" / "asplit_claim_ml" / "src"))

from asplit_claim import ml_claim_runner as MCR  # noqa: E402
from asplit_claim import power_gate as PG  # noqa: E402
from asplit_claim import rclaim_ml as RC  # noqa: E402


def _load_arena_with_ties(arena_csv: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(arena_csv)
    df["m1"] = np.minimum(df["model_a"].astype(str), df["model_b"].astype(str))
    df["m2"] = np.maximum(df["model_a"].astype(str), df["model_b"].astype(str))
    m2_is_a = df["model_a"].astype(str) == df["m2"]
    win_a = df["winner_model_a"].to_numpy(dtype=int) == 1
    win_b = df["winner_model_b"].to_numpy(dtype=int) == 1
    tie = df["winner_tie"].to_numpy(dtype=int) == 1

    # outcome: 1 if m2 wins, -1 if m1 wins, 0 if tie
    m2_wins = np.where(m2_is_a, win_a, win_b)
    m1_wins = np.where(m2_is_a, win_b, win_a)
    outcome = np.where(m2_wins, 1, np.where(m1_wins, -1, 0))
    df["outcome_m2"] = outcome
    df["is_tie"] = tie | ((~m2_wins) & (~m1_wins))
    df["prompt_len"] = df["prompt"].astype(str).str.len()
    df["is_ood"] = df["prompt_len"] >= 200
    return df


def _eval_split_counts(outcomes: np.ndarray, flip: bool) -> tuple[int, int, float, float]:
    """Return (k_eff, n_eff, tie_rate, net_lift) from outcome array in {-1, 0, 1}."""
    n_raw = len(outcomes)
    if n_raw == 0:
        return 0, 0, 1.0, 0.0
    dec = outcomes[outcomes != 0]
    n_eff = int(len(dec))
    tie_rate = float(1.0 - (n_eff / n_raw))
    if n_eff == 0:
        return 0, 0, tie_rate, 0.0
    wins = int((dec == (-1 if flip else 1)).sum())
    losses = n_eff - wins
    net_lift = float((wins - losses) / n_raw)
    return wins, n_eff, tie_rate, net_lift


def run_full_arena_asplit_rclaim(
    arena_df: pd.DataFrame,
    min_total_prompts: int = 120,
    min_n: int = PG.MIN_CLEAN_N,
    seed: int = 20261228,
) -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Run ASPLIT pre-lock pruning + SplitLedger + RCLAIM Lantern on full Arena family."""
    rng = np.random.default_rng(seed)
    grouped = arena_df.groupby(["m1", "m2"])

    candidates = []
    for (m1, m2), g in grouped:
        if len(g) < min_total_prompts:
            continue
        g = g.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)
        # Disjoint orientation slice (up to 40 decisive ID rows)
        id_df = g[~g["is_ood"]].reset_index(drop=True)
        ood_df = g[g["is_ood"]].reset_index(drop=True)

        dec_idx = id_df.index[~id_df["is_tie"]].to_numpy()
        n_orient_take = min(40, len(dec_idx) // 4)
        orient_idx = dec_idx[:n_orient_take]
        orient_outcomes = id_df.loc[orient_idx, "outcome_m2"].to_numpy(dtype=int)
        flip = float((orient_outcomes == 1).mean()) < 0.50 if len(orient_outcomes) > 0 else False

        rem_id = id_df.drop(index=orient_idx).reset_index(drop=True)
        mid = len(rem_id) // 2
        cal_df = rem_id.iloc[:mid]
        test_df = rem_id.iloc[mid:]

        # Outcome-blind ASPLIT capacity (only observes is_tie, NEVER outcome_m2)
        n_raw_cal = len(cal_df)
        n_raw_test = len(test_df)
        n_raw_ood = len(ood_df)
        n_eff_cal = int((~cal_df["is_tie"]).sum())
        n_eff_test = int((~test_df["is_tie"]).sum())
        n_eff_ood = int((~ood_df["is_tie"]).sum())
        non_tie_cal = round(n_eff_cal / max(n_raw_cal, 1), 4)

        if n_eff_cal < min_n or n_eff_test < min_n:
            route = "PRUNED_UNDERPOWERED"
        elif n_eff_ood >= min_n:
            route = "FEASIBLE_ID_OOD"
        else:
            route = "IN_DOMAIN_ONLY"

        pair_id = f"{m1}_vs_{m2}" if flip else f"{m2}_vs_{m1}"
        candidates.append(
            {
                "pair": pair_id,
                "route": route,
                "flip": flip,
                "n_raw_cal": n_raw_cal,
                "n_eff_cal": n_eff_cal,
                "n_raw_test": n_raw_test,
                "n_eff_test": n_eff_test,
                "n_raw_ood": n_raw_ood,
                "n_eff_ood": n_eff_ood,
                "non_tie_rate_cal": non_tie_cal,
                "cal_outcomes": cal_df["outcome_m2"].to_numpy(dtype=int),
                "test_outcomes": test_df["outcome_m2"].to_numpy(dtype=int),
                "ood_outcomes": ood_df["outcome_m2"].to_numpy(dtype=int),
                "cal_ids": cal_df.index.astype(str).tolist(),
                "test_ids": test_df.index.astype(str).tolist(),
                "ood_ids": ood_df.index.astype(str).tolist(),
            }
        )

    m_submitted = len(candidates)
    surviving = [c for c in candidates if c["route"] != "PRUNED_UNDERPOWERED"]
    pruned = [c for c in candidates if c["route"] == "PRUNED_UNDERPOWERED"]
    m_eff = len(surviving)

    # Lock SplitLedger only on surviving family
    ledger = MCR.SplitLedger()
    if m_eff > 0:
        ledger.lock_splits(
            [f"{c['pair']}:cal:{i}" for c in surviving for i in c["cal_ids"]],
            [f"{c['pair']}:test:{i}" for c in surviving for i in c["test_ids"]],
            [f"{c['pair']}:ood:{i}" for c in surviving if c["route"] == "FEASIBLE_ID_OOD" for i in c["ood_ids"]] or None,
            hypotheses=[c["pair"] for c in surviving],
            protocol_meta={"m_submitted": m_submitted, "m_eff": m_eff, "mode": "strict_v262"},
        )

    rows: List[dict] = []
    for c in candidates:
        if c["route"] == "PRUNED_UNDERPOWERED":
            rows.append(
                {
                    "hypothesis": c["pair"],
                    "route": c["route"],
                    "m_submitted": m_submitted,
                    "m_eff": m_eff,
                    "alpha_split": round(PG.per_split_alpha(max(m_eff, 1)), 6),
                    "n_raw_cal": c["n_raw_cal"],
                    "k_cal": np.nan,
                    "n_eff_cal": c["n_eff_cal"],
                    "cal_lcb": np.nan,
                    "n_raw_test": c["n_raw_test"],
                    "k_test": np.nan,
                    "n_eff_test": c["n_eff_test"],
                    "test_lcb": np.nan,
                    "test_win_rate": np.nan,
                    "non_tie_rate_cal": c["non_tie_rate_cal"],
                    "d_eff_cal": 1.0,
                    "k_ood": np.nan,
                    "n_eff_ood": c["n_eff_ood"],
                    "ood_win_rate": np.nan,
                    "ood_lcb": np.nan,
                    "in_domain_certified": False,
                    "in_domain_unpruned_m": False,
                    "cross_domain_certified": False,
                    "verdict": f"PRUNED_PRE_LOCK (cal={c['n_eff_cal']}, test={c['n_eff_test']})",
                }
            )
            continue

        k_cal, n_cal, tie_cal, lift_cal = _eval_split_counts(c["cal_outcomes"], c["flip"])
        k_tst, n_tst, tie_tst, lift_tst = _eval_split_counts(c["test_outcomes"], c["flip"])
        v_eff = PG.evaluate_two_split(
            k_cal=k_cal, n_cal=n_cal, k_test=k_tst, n_test=n_tst,
            m=m_eff, mode="strict_v262",
            cal_tie_rate=tie_cal, test_tie_rate=tie_tst,
            cal_net_lift=lift_cal, test_net_lift=lift_tst,
        )
        v_unpruned = PG.evaluate_two_split(
            k_cal=k_cal, n_cal=n_cal, k_test=k_tst, n_test=n_tst,
            m=m_submitted, mode="strict_v262",
            cal_tie_rate=tie_cal, test_tie_rate=tie_tst,
            cal_net_lift=lift_cal, test_net_lift=lift_tst,
        )

        k_ood_val, n_ood_val, ood_rate, ood_lcb_val = np.nan, c["n_eff_ood"], np.nan, np.nan
        cross_ok = False
        verdict = v_eff.reason

        if v_eff.certified and c["route"] == "FEASIBLE_ID_OOD":
            k_ood, n_ood, _, _ = _eval_split_counts(c["ood_outcomes"], c["flip"])
            k_ood_val, n_ood_val = k_ood, n_ood
            ood_rate = round(k_ood / n_ood, 4)
            ood_lcb_val = round(PG.clopper_pearson_lcb(k_ood, n_ood, PG.ALPHA / m_eff), 4)
            shift = abs((k_cal / n_cal) - (k_ood / n_ood))
            if ood_lcb_val >= MCR.OOD_NI_FLOOR and shift <= MCR.OOD_MAX_SHIFT:
                cross_ok = True
                verdict = "CONFIRMED_CROSS_DOMAIN"
            else:
                verdict = f"IN_DOMAIN_ONLY (OOD_FAIL: lcb={ood_lcb_val:.3f}, shift={shift:.3f})"
        elif v_eff.certified and c["route"] == "IN_DOMAIN_ONLY":
            verdict = "CONFIRMED_IN_DOMAIN_ONLY"

        rows.append(
            {
                "hypothesis": c["pair"],
                "route": c["route"],
                "m_submitted": m_submitted,
                "m_eff": m_eff,
                "alpha_split": v_eff.alpha_split,
                "n_raw_cal": c["n_raw_cal"],
                "k_cal": k_cal,
                "n_eff_cal": n_cal,
                "cal_lcb": v_eff.cal_lcb,
                "n_raw_test": c["n_raw_test"],
                "k_test": k_tst,
                "n_eff_test": n_tst,
                "test_lcb": v_eff.test_lcb,
                "test_win_rate": round(k_tst / max(n_tst, 1), 4),
                "non_tie_rate_cal": c["non_tie_rate_cal"],
                "d_eff_cal": 1.0,
                "k_ood": k_ood_val,
                "n_eff_ood": n_ood_val,
                "ood_win_rate": ood_rate,
                "ood_lcb": ood_lcb_val,
                "in_domain_certified": v_eff.certified,
                "in_domain_unpruned_m": v_unpruned.certified,
                "cross_domain_certified": cross_ok,
                "verdict": verdict,
            }
        )

    verdicts_df = pd.DataFrame(rows)
    rclaim_df = RC.diagnose_family(verdicts_df, m_eff=max(m_eff, 1)) if m_eff > 0 else pd.DataFrame()
    summary = {
        "m_submitted": m_submitted,
        "m_eff": m_eff,
        "pruned_count": len(pruned),
        "id_certified_asplit": int(verdicts_df["in_domain_certified"].sum()),
        "id_certified_unpruned_m": int(verdicts_df["in_domain_unpruned_m"].sum()),
        "cross_domain_certified": int(verdicts_df["cross_domain_certified"].sum()),
    }
    return verdicts_df, rclaim_df, summary


def run_mc_client_asplit_rclaim(
    arena_df: pd.DataFrame,
    reps: int = 200,
    n_orient: int = 40,
    seed: int = 20261228,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Client-sized MC (n_eval in {160, 400} raw prompts incl. ties) comparing fixed m=10 vs ASPLIT m_eff + RCLAIM."""
    # Identify the 10 pairs with >= 300 decisive votes (matching Track A1)
    dec_counts = arena_df[~arena_df["is_tie"]].groupby(["m1", "m2"]).size()
    top_pairs = dec_counts[dec_counts >= 300].index.tolist()
    rng = np.random.default_rng(seed)

    pair_pools = {}
    for m1, m2 in top_pairs:
        g = arena_df[(arena_df["m1"] == m1) & (arena_df["m2"] == m2)]
        arr = g["outcome_m2"].to_numpy(dtype=int)
        perm = rng.permutation(len(arr))
        mid = len(arr) // 2
        pool = arr[perm[:mid]]
        held = arr[perm[mid:]]
        held_dec = held[held != 0]
        p_held_m2 = float((held_dec == 1).mean())
        pair_pools[f"{m2}_vs_{m1}"] = (pool, p_held_m2)

    pair_names = sorted(pair_pools.keys())
    m_sub = len(pair_names)
    mc_rows: List[dict] = []
    diag_rows: List[dict] = []

    for n_eval in (160, 400):
        half = n_eval // 2
        for r in range(reps):
            drawn = []
            for pname in pair_names:
                pool, p_held_m2 = pair_pools[pname]
                # Draw raw prompts (including ties)
                draw = rng.choice(pool, size=n_orient + n_eval, replace=True)
                orient_dec = draw[:n_orient]
                orient_dec = orient_dec[orient_dec != 0]
                flip = float((orient_dec == 1).mean()) < 0.50 if len(orient_dec) > 0 else False
                p_held_or = (1.0 - p_held_m2) if flip else p_held_m2

                cal_out = draw[n_orient : n_orient + half]
                tst_out = draw[n_orient + half :]
                k_cal, n_cal, tie_cal, lift_cal = _eval_split_counts(cal_out, flip)
                k_tst, n_tst, tie_tst, lift_tst = _eval_split_counts(tst_out, flip)
                pruned = (n_cal < PG.MIN_CLEAN_N) or (n_tst < PG.MIN_CLEAN_N)
                drawn.append(
                    {
                        "pair": pname,
                        "p_held_or": p_held_or,
                        "k_cal": k_cal,
                        "n_cal": n_cal,
                        "tie_cal": tie_cal,
                        "lift_cal": lift_cal,
                        "k_tst": k_tst,
                        "n_tst": n_tst,
                        "tie_tst": tie_tst,
                        "lift_tst": lift_tst,
                        "pruned": pruned,
                    }
                )

            m_eff = sum(1 for d in drawn if not d["pruned"])
            verdict_records = []
            for d in drawn:
                v_fixed = PG.evaluate_two_split(
                    d["k_cal"], d["n_cal"], d["k_tst"], d["n_tst"],
                    m=m_sub, mode="strict_v262",
                    cal_tie_rate=d["tie_cal"], test_tie_rate=d["tie_tst"],
                    cal_net_lift=d["lift_cal"], test_net_lift=d["lift_tst"],
                )
                if d["pruned"] or m_eff == 0:
                    asplit_cert = False
                    verdict_records.append(
                        {
                            "hypothesis": d["pair"],
                            "verdict": "PRUNED_PRE_LOCK",
                            "alpha_split": np.nan,
                            "n_eff_test": d["n_tst"],
                            "k_test": np.nan,
                            "test_win_rate": np.nan,
                            "cross_domain_certified": False,
                            "m_eff": max(m_eff, 1),
                            "non_tie_rate_cal": 1.0 - d["tie_cal"],
                            "d_eff_cal": 1.0,
                        }
                    )
                else:
                    v_asp = PG.evaluate_two_split(
                        d["k_cal"], d["n_cal"], d["k_tst"], d["n_tst"],
                        m=m_eff, mode="strict_v262",
                        cal_tie_rate=d["tie_cal"], test_tie_rate=d["tie_tst"],
                        cal_net_lift=d["lift_cal"], test_net_lift=d["lift_tst"],
                    )
                    asplit_cert = v_asp.certified
                    verdict_records.append(
                        {
                            "hypothesis": d["pair"],
                            "verdict": "CONFIRMED_IN_DOMAIN_ONLY" if v_asp.certified else v_asp.reason,
                            "alpha_split": v_asp.alpha_split,
                            "n_eff_test": d["n_tst"],
                            "k_test": d["k_tst"],
                            "test_win_rate": d["k_tst"] / max(d["n_tst"], 1),
                            "cross_domain_certified": False,
                            "m_eff": m_eff,
                            "non_tie_rate_cal": 1.0 - d["tie_cal"],
                            "d_eff_cal": 1.0,
                        }
                    )

                mc_rows.append(
                    {
                        "n_eval": n_eval,
                        "rep": r,
                        "pair": d["pair"],
                        "p_held_or": d["p_held_or"],
                        "held_null": d["p_held_or"] <= PG.THR,
                        "held_strong": d["p_held_or"] >= 0.65,
                        "m_eff": m_eff,
                        "pruned": d["pruned"],
                        "claim_fixed_m10": v_fixed.certified,
                        "asplit_claim": asplit_cert,
                    }
                )

            v_df = pd.DataFrame(verdict_records)
            r_df = RC.diagnose_family(v_df, m_eff=max(m_eff, 1))
            for _, rr in r_df.iterrows():
                diag_rows.append({"n_eval": n_eval, "diagnosis": rr["diagnosis"]})

    mc_df = pd.DataFrame(mc_rows)
    agg = []
    for n_eval, g in mc_df.groupby("n_eval"):
        for label, sub in (
            (f"n_raw={n_eval} | Null/Margin (p_held <= 0.55, n={int(g['held_null'].sum())})", g[g["held_null"]]),
            (f"n_raw={n_eval} | Strong (p_held >= 0.65, n={int(g['held_strong'].sum())})", g[g["held_strong"]]),
        ):
            agg.append(
                {
                    "regime": label,
                    "mean_m_eff": round(float(sub["m_eff"].mean()), 2),
                    "pruned_rate": round(float(sub["pruned"].mean()), 4),
                    "claim_fixed_m10": round(float(sub["claim_fixed_m10"].mean()), 4),
                    "asplit_claim": round(float(sub["asplit_claim"].mean()), 4),
                }
            )
    diag_df = pd.DataFrame(diag_rows)
    diag_sum = (
        diag_df.groupby(["n_eval", "diagnosis"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    return pd.DataFrame(agg), diag_sum


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arena-csv", type=pathlib.Path, default=ROOT / "work" / "public_audit_cache" / "arena_55k" / "train.csv")
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "work" / "track_a")
    ap.add_argument("--reps", type=int, default=200)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    arena_df = _load_arena_with_ties(args.arena_csv)

    verdicts_df, rclaim_df, full_summary = run_full_arena_asplit_rclaim(arena_df)
    verdicts_df.to_csv(args.out_dir / "track_a1_asplit_full_verdicts.csv", index=False)
    rclaim_df.to_csv(args.out_dir / "track_a1_rclaim_full_lantern.csv", index=False)

    mc_agg, mc_diag = run_mc_client_asplit_rclaim(arena_df, reps=args.reps)
    mc_agg.to_csv(args.out_dir / "track_a1_asplit_mc_summary.csv", index=False)
    mc_diag.to_csv(args.out_dir / "track_a1_rclaim_mc_diagnostics.csv", index=False)

    print("=== PART 1: FULL ARENA 55K ASPLIT + RCLAIM FAMILY AUDIT ===")
    print(f"Summary: {full_summary}")
    if not rclaim_df.empty:
        print("\n--- RCLAIM Lantern Diagnostic Counts (Full Family) ---")
        print(rclaim_df["diagnosis"].value_counts().to_string())
        cols = [c for c in ("hypothesis", "verdict", "diagnosis", "n_eff_test", "test_win_rate", "n_req_claim_per_split") if c in rclaim_df.columns]
        print("\n--- Sample RCLAIM Lantern Rows (top 15) ---")
        print(rclaim_df[cols].head(15).to_string(index=False))

    print("\n=== PART 2: CLIENT-SIZED MC (n_eval in {160, 400} RAW PROMPTS INCL. TIES) ===")
    print(mc_agg.to_string(index=False))
    print("\n--- RCLAIM Lantern Diagnostics Across 2000 Pair-Draws ---")
    print(mc_diag.to_string(index=False))


if __name__ == "__main__":
    main()
