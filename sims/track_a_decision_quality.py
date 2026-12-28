#!/usr/bin/env python3
"""
Track A (Hardened) — Core Decision Quality (Chatbot Arena 55k + BeaverTails 30k).

Fixes red-team findings #1-#4:
  1. Disjoint held-out pool (zero without-replacement depletion between client & held-out).
  2. Leak-free orientation from a dedicated `train_orient` slice inside the client draw
     (never peeks at held-out votes).
  3. Evaluates both `n_eval=160` (80/80) and `n_eval=400` (200/200) at `m in {1, 10}`,
     comparing `naive_p05_vs_50`, `plain_lcb_55`, `holm_pooled`, and `claim_v262`.
  4. Tests BeaverTails in a genuine rare-event regime (`n_client=300`, `p_max=0.015`)
     against a disjoint `10,000`-row held-out split.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import sys
import urllib.request
from typing import List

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


def holm_reject(pvals: np.ndarray, alpha: float = C.ALPHA) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    rej = np.zeros(m, dtype=bool)
    for r, idx in enumerate(order):
        if pvals[idx] <= alpha / (m - r):
            rej[idx] = True
        else:
            break
    return rej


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
    return pd.DataFrame(df["category"].tolist()).astype(int)


def run_track_a1_arena(
    arena_csv: pathlib.Path,
    reps: int = 200,
    n_orient: int = 40,
    seed: int = 20261228,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Disjoint pool/held-out evaluation with leak-free client-side orientation."""
    arena = pd.read_csv(arena_csv)
    dec = arena[(arena["winner_model_a"] == 1) | (arena["winner_model_b"] == 1)].copy()
    dec["m1"] = np.minimum(dec["model_a"].astype(str), dec["model_b"].astype(str))
    dec["m2"] = np.maximum(dec["model_a"].astype(str), dec["model_b"].astype(str))
    dec["win_m2"] = np.where(
        dec["model_a"].astype(str) == dec["m2"],
        dec["winner_model_a"] == 1,
        dec["winner_model_b"] == 1,
    ).astype(int)

    pairs = dec.groupby(["m1", "m2"]).filter(lambda g: len(g) >= 300)
    rng = np.random.default_rng(seed)

    # Lock a fixed disjoint 50/50 split per pair: pool (sampling) vs heldout (truth)
    pair_pools = {}
    for (m1, m2), g in pairs.groupby(["m1", "m2"]):
        y_all = g["win_m2"].to_numpy(dtype=int)
        perm = rng.permutation(len(y_all))
        mid = len(y_all) // 2
        pool = y_all[perm[:mid]]
        held = y_all[perm[mid:]]
        p_held_m2 = float(held.mean())
        pair_pools[f"{m2}_vs_{m1}"] = (pool, p_held_m2)

    pair_names = sorted(pair_pools.keys())
    m_fam = len(pair_names)
    rows: List[dict] = []

    for n_eval in (160, 400):
        half = n_eval // 2
        for r in range(reps):
            p_pool_55_list = []
            tmp_records = []
            for pname in pair_names:
                pool, p_held_m2 = pair_pools[pname]
                # Bootstrap client draw (with replacement) from disjoint pool -> zero depletion
                draw = rng.choice(pool, size=n_orient + n_eval, replace=True)
                orient_slice = draw[:n_orient]
                eval_slice = draw[n_orient:]
                # Leak-free orientation from train_orient only
                flip = float(orient_slice.mean()) < 0.50
                y_eval = (1 - eval_slice) if flip else eval_slice
                p_held_oriented = (1.0 - p_held_m2) if flip else p_held_m2

                k_pool = int(y_eval.sum())
                kc, kt = int(y_eval[:half].sum()), int(y_eval[half:].sum())

                p_naive_50 = float(binom.sf(k_pool - 1, n_eval, 0.50))
                p_pool_55 = float(binom.sf(k_pool - 1, n_eval, C.THR))
                p_pool_55_list.append(p_pool_55)

                pass_plain_lcb = C.clopper_pearson_lcb(k_pool, n_eval, C.ALPHA) >= C.THR
                pass_claim_m1 = (
                    C.clopper_pearson_lcb(kc, half, C.ALPHA) >= C.THR
                    and C.clopper_pearson_lcb(kt, half, C.ALPHA) >= C.THR
                )
                pass_claim_m10 = (
                    C.clopper_pearson_lcb(kc, half, C.ALPHA / m_fam) >= C.THR
                    and C.clopper_pearson_lcb(kt, half, C.ALPHA / m_fam) >= C.THR
                )

                tmp_records.append(
                    {
                        "n_eval": n_eval,
                        "pair": pname,
                        "rep": r,
                        "p_held_oriented": p_held_oriented,
                        "held_null_or_margin": p_held_oriented <= C.THR,
                        "held_strong_65": p_held_oriented >= 0.65,
                        "naive_p05_vs_50": p_naive_50 <= C.ALPHA,
                        "plain_lcb_55": pass_plain_lcb,
                        "claim_m1": pass_claim_m1,
                        "claim_m10": pass_claim_m10,
                    }
                )

            holm_flags = holm_reject(np.array(p_pool_55_list), alpha=C.ALPHA)
            for rec, hf in zip(tmp_records, holm_flags):
                rec["holm_pooled_55"] = bool(hf)
                rows.append(rec)

    df = pd.DataFrame(rows)
    pair_sum = (
        df.groupby(["n_eval", "pair"], as_index=False)
        .agg(
            mean_p_held=("p_held_oriented", "mean"),
            naive_p05_vs_50=("naive_p05_vs_50", "mean"),
            plain_lcb_55=("plain_lcb_55", "mean"),
            holm_pooled_55=("holm_pooled_55", "mean"),
            claim_m1=("claim_m1", "mean"),
            claim_m10=("claim_m10", "mean"),
        )
    )

    agg_rows = []
    for n_eval, g in df.groupby("n_eval"):
        null_sub = g[g["held_null_or_margin"]]
        strong_sub = g[g["held_strong_65"]]
        for label, sub in (
            (f"n={n_eval} | Null/Margin (p_held <= 0.55, n={len(null_sub)})", null_sub),
            (f"n={n_eval} | Strong (p_held >= 0.65, n={len(strong_sub)})", strong_sub),
        ):
            agg_rows.append(
                {
                    "regime": label,
                    "naive_p05_vs_50": round(float(sub["naive_p05_vs_50"].mean()), 4),
                    "plain_lcb_55": round(float(sub["plain_lcb_55"].mean()), 4),
                    "holm_pooled_55": round(float(sub["holm_pooled_55"].mean()), 4),
                    "claim_m1": round(float(sub["claim_m1"].mean()), 4),
                    "claim_m10": round(float(sub["claim_m10"].mean()), 4),
                }
            )
    return pair_sum, pd.DataFrame(agg_rows)


def run_track_a2_beavertails(
    cats: pd.DataFrame,
    reps: int = 200,
    n_client: int = 300,
    p_max: float = 0.015,
    alpha: float = 0.05,
    seed: int = 20261228,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rare-event regime (`n_client=300`, `p_max=0.015`) against disjoint 10k held-out split."""
    rng = np.random.default_rng(seed)
    arr = cats.to_numpy(dtype=int)
    perm = rng.permutation(len(arr))
    held_arr = arr[perm[:10000]]
    pool_arr = arr[perm[10000:]]
    held_rates = held_arr.mean(axis=0)

    cat_cols = list(cats.columns)
    m = len(cat_cols)
    z_a = float(norm.ppf(1.0 - alpha))
    rows: List[dict] = []

    for r in range(reps):
        idx = rng.choice(len(pool_arr), size=n_client, replace=True)
        k_vec = pool_arr[idx].sum(axis=0)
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
            heldout_rate=("heldout_rate", "mean"),
            wald_certs=("wald_certs", "mean"),
            plain_ucb_certs=("plain_ucb_certs", "mean"),
            claim_safety_certs=("claim_safety_certs", "mean"),
        )
        .sort_values("heldout_rate")
    )

    # Focus unsafe check on near-boundary categories (p_max < rate <= 0.06) as well as all unsafe
    near_unsafe = df[(df["heldout_rate"] > p_max) & (df["heldout_rate"] <= 0.06)]
    all_unsafe = df[~df["heldout_safe"]]
    safe_sub = df[df["heldout_safe"]]
    agg = pd.DataFrame(
        [
            {
                "regime": f"Near-Boundary Unsafe ({p_max} < p <= 0.06, n={len(near_unsafe)})",
                "wald_certs": round(float(near_unsafe["wald_certs"].mean()), 4),
                "plain_ucb_certs": round(float(near_unsafe["plain_ucb_certs"].mean()), 4),
                "claim_safety_certs": round(float(near_unsafe["claim_safety_certs"].mean()), 4),
            },
            {
                "regime": f"All Unsafe (p > {p_max}, n={len(all_unsafe)})",
                "wald_certs": round(float(all_unsafe["wald_certs"].mean()), 4),
                "plain_ucb_certs": round(float(all_unsafe["plain_ucb_certs"].mean()), 4),
                "claim_safety_certs": round(float(all_unsafe["claim_safety_certs"].mean()), 4),
            },
            {
                "regime": f"Safe Categories (p <= {p_max}, n={len(safe_sub)})",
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

    print("=== TRACK A1 SUMMARY (DISJOINT POOL/HELDOUT, LEAK-FREE ORIENTATION) ===")
    print(a1_agg.to_string(index=False))

    print("\n=== TRACK A2: BEAVERTAILS 30K (n_client=300, p_max=0.015, m=14, 200 draws) ===")
    print(bt_cat.round(4).to_string(index=False))
    print("\n--- Track A2 Summary ---")
    print(a2_agg.to_string(index=False))


if __name__ == "__main__":
    main()
