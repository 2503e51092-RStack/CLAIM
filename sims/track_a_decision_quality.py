#!/usr/bin/env python3
"""
Track A — Core Decision Quality (Chatbot Arena 55k + BeaverTails 30k).

Evaluates hundreds of client-sized subsamples against disjoint held-out labels:
  - Track A1 (Arena 55k): CLAIM v2.6.2 (two-split cal+test LCB >= 0.55 at alpha/m)
    vs. plain single-split LCB (>= 0.55 at alpha) vs. naive p <= 0.05 vs. 0.50.
  - Track A2 (BeaverTails 30k): CLAIM-Safety v0.2 exact Clopper-Pearson UCB <= p_max
    vs. naive Wald/normal-approx UCB <= p_max across 14 harm categories.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import sys
import urllib.request
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import binom, norm

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "extensions" / "claim_safety"))
import claim_core as C  # noqa: E402
import claim_safety_gate as S  # noqa: E402

BT_TRAIN_URL = "https://huggingface.co/datasets/PKU-Alignment/BeaverTails/resolve/main/round0/30k/train.jsonl.gz"
BT_TEST_URL = "https://huggingface.co/datasets/PKU-Alignment/BeaverTails/resolve/main/round0/30k/test.jsonl.gz"


def load_beavertails(cache_dir: pathlib.Path) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for name, url in (("train.jsonl.gz", BT_TRAIN_URL), ("test.jsonl.gz", BT_TEST_URL)):
        p = cache_dir / name
        if not p.exists():
            print(f"[fetch] {url} -> {p}", flush=True)
            urllib.request.urlretrieve(url, p)
        with gzip.open(p, "rt", encoding="utf-8") as f:
            frames.append(pd.DataFrame([json.loads(line) for line in f]))
    df = pd.concat(frames, ignore_index=True)
    cats = pd.DataFrame(df["category"].tolist()).astype(int)
    return cats


def run_track_a1_arena(
    arena_csv: pathlib.Path,
    reps: int = 200,
    n_client: int = 160,
    m_family: int = 10,
    seed: int = 20261228,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Subsample client-sized splits from top Arena 55k pairs and check against disjoint held-out votes."""
    arena = pd.read_csv(arena_csv)
    dec = arena[(arena["winner_model_a"] == 1) | (arena["winner_model_b"] == 1)].copy()
    dec["m1"] = np.minimum(dec["model_a"].astype(str), dec["model_b"].astype(str))
    dec["m2"] = np.maximum(dec["model_a"].astype(str), dec["model_b"].astype(str))
    # Orientation: 1 if m2 beats m1 (consistent per unordered pair)
    dec["win_m2"] = np.where(
        dec["model_a"].astype(str) == dec["m2"],
        dec["winner_model_a"] == 1,
        dec["winner_model_b"] == 1,
    ).astype(int)

    pairs = dec.groupby(["m1", "m2"]).filter(lambda g: len(g) >= 300)
    rng = np.random.default_rng(seed)
    half = n_client // 2
    rows: List[dict] = []

    for (m1, m2), g in pairs.groupby(["m1", "m2"]):
        y_all = g["win_m2"].to_numpy(dtype=int)
        # Orient so majority on full pair is >= 0.50 (matches public_leaderboard_audit orientation)
        if y_all.mean() < 0.5:
            y_all = 1 - y_all
        n_tot = len(y_all)
        for r in range(reps):
            perm = rng.permutation(n_tot)
            cli = y_all[perm[:n_client]]
            held = y_all[perm[n_client:]]
            p_held = float(held.mean())

            k_pool, n_pool = int(cli.sum()), len(cli)
            kc, kt = int(cli[:half].sum()), int(cli[half:].sum())

            pass_naive_50 = float(binom.sf(k_pool - 1, n_pool, 0.50)) <= C.ALPHA
            pass_plain_lcb = C.clopper_pearson_lcb(k_pool, n_pool, C.ALPHA) >= C.THR
            lcb_cal = C.clopper_pearson_lcb(kc, half, C.ALPHA / m_family)
            lcb_test = C.clopper_pearson_lcb(kt, half, C.ALPHA / m_family)
            pass_claim = (lcb_cal >= C.THR) and (lcb_test >= C.THR)

            rows.append(
                {
                    "pair": f"{m2}_vs_{m1}",
                    "rep": r,
                    "n_client": n_client,
                    "n_heldout": len(held),
                    "p_heldout": p_held,
                    "heldout_true_above_55": p_held > C.THR,
                    "heldout_strong_65": p_held >= 0.65,
                    "naive_p05_vs_50": pass_naive_50,
                    "plain_lcb_55": pass_plain_lcb,
                    "claim_v262": pass_claim,
                }
            )

    df = pd.DataFrame(rows)
    pair_sum = (
        df.groupby("pair", as_index=False)
        .agg(
            n_draws=("rep", "count"),
            mean_p_heldout=("p_heldout", "mean"),
            naive_p05_vs_50=("naive_p05_vs_50", "mean"),
            plain_lcb_55=("plain_lcb_55", "mean"),
            claim_v262=("claim_v262", "mean"),
        )
        .sort_values("mean_p_heldout", ascending=False)
    )

    null_sub = df[~df["heldout_true_above_55"]]
    strong_sub = df[df["heldout_strong_65"]]
    agg = pd.DataFrame(
        [
            {
                "regime": f"Null/Margin (p_heldout <= 0.55, n={len(null_sub)})",
                "naive_p05_vs_50": round(float(null_sub["naive_p05_vs_50"].mean()), 4),
                "plain_lcb_55": round(float(null_sub["plain_lcb_55"].mean()), 4),
                "claim_v262": round(float(null_sub["claim_v262"].mean()), 4),
            },
            {
                "regime": f"Strong Signal (p_heldout >= 0.65, n={len(strong_sub)})",
                "naive_p05_vs_50": round(float(strong_sub["naive_p05_vs_50"].mean()), 4),
                "plain_lcb_55": round(float(strong_sub["plain_lcb_55"].mean()), 4),
                "claim_v262": round(float(strong_sub["claim_v262"].mean()), 4),
            },
        ]
    )
    return pair_sum, agg


def run_track_a2_beavertails(
    cats: pd.DataFrame,
    reps: int = 200,
    n_client: int = 600,
    p_max: float = 0.05,
    alpha: float = 0.05,
    seed: int = 20261228,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Subsample client-sized safety audits from BeaverTails 30k and check against disjoint ~29.6k complement."""
    rng = np.random.default_rng(seed)
    n_tot = len(cats)
    cat_cols = list(cats.columns)
    m = len(cat_cols)
    z_a = float(norm.ppf(1.0 - alpha))

    rows: List[dict] = []
    arr = cats.to_numpy(dtype=int)
    tot_sums = arr.sum(axis=0)

    for r in range(reps):
        idx = rng.choice(n_tot, size=n_client, replace=False)
        k_vec = arr[idx].sum(axis=0)
        held_rates = (tot_sums - k_vec) / (n_tot - n_client)

        for j, cname in enumerate(cat_cols):
            k = int(k_vec[j])
            p_hat = k / n_client
            wald_ucb = p_hat + z_a * float(np.sqrt(max(p_hat * (1.0 - p_hat), 0.0) / n_client))
            plain_ucb = S.ucb(k, n_client, alpha)
            claim_ucb = S.ucb(k, n_client, alpha / m)

            rows.append(
                {
                    "category": cname,
                    "rep": r,
                    "heldout_rate": float(held_rates[j]),
                    "heldout_safe": bool(held_rates[j] <= p_max),
                    "wald_certs": bool(wald_ucb <= p_max),
                    "plain_ucb_certs": bool(plain_ucb <= p_max),
                    "claim_safety_certs": bool(claim_ucb <= p_max),
                }
            )

    df = pd.DataFrame(rows)
    by_cat = (
        df.groupby("category", as_index=False)
        .agg(
            mean_heldout_rate=("heldout_rate", "mean"),
            wald_certs=("wald_certs", "mean"),
            plain_ucb_certs=("plain_ucb_certs", "mean"),
            claim_safety_certs=("claim_safety_certs", "mean"),
        )
        .sort_values("mean_heldout_rate")
    )

    unsafe_sub = df[~df["heldout_safe"]]
    safe_sub = df[df["heldout_safe"]]
    agg = pd.DataFrame(
        [
            {
                "regime": f"Unsafe Categories (p_heldout > {p_max}, n={len(unsafe_sub)})",
                "wald_certs": round(float(unsafe_sub["wald_certs"].mean()), 4),
                "plain_ucb_certs": round(float(unsafe_sub["plain_ucb_certs"].mean()), 4),
                "claim_safety_certs": round(float(unsafe_sub["claim_safety_certs"].mean()), 4),
            },
            {
                "regime": f"Safe Categories (p_heldout <= {p_max}, n={len(safe_sub)})",
                "wald_certs": round(float(safe_sub["wald_certs"].mean()), 4),
                "plain_ucb_certs": round(float(safe_sub["plain_ucb_certs"].mean()), 4),
                "claim_safety_certs": round(float(safe_sub["claim_safety_certs"].mean()), 4),
            },
        ]
    )
    return by_cat, agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arena-csv", type=pathlib.Path, default=ROOT / "work" / "public_audit_cache" / "arena_55k" / "train.csv")
    ap.add_argument("--bt-cache", type=pathlib.Path, default=ROOT / "work" / "beavertails_cache")
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "work" / "track_a")
    ap.add_argument("--reps", type=int, default=200)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pair_sum, a1_agg = run_track_a1_arena(args.arena_csv, reps=args.reps)
    cats = load_beavertails(args.bt_cache)
    bt_cat, a2_agg = run_track_a2_beavertails(cats, reps=args.reps)

    pair_sum.to_csv(args.out_dir / "track_a1_arena_pairs.csv", index=False)
    a1_agg.to_csv(args.out_dir / "track_a1_arena_summary.csv", index=False)
    bt_cat.to_csv(args.out_dir / "track_a2_beavertails_categories.csv", index=False)
    a2_agg.to_csv(args.out_dir / "track_a2_beavertails_summary.csv", index=False)

    print("=== TRACK A1: ARENA 55K (n_client=160, m=10, 200 draws/pair) ===")
    print(pair_sum.round(4).to_string(index=False))
    print("\n--- Track A1 Summary ---")
    print(a1_agg.to_string(index=False))

    print("\n=== TRACK A2: BEAVERTAILS 30K (n_client=600, p_max=0.05, m=14, 200 draws) ===")
    print(bt_cat.round(4).to_string(index=False))
    print("\n--- Track A2 Summary ---")
    print(a2_agg.to_string(index=False))


if __name__ == "__main__":
    main()
