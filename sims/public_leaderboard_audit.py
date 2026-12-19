#!/usr/bin/env python3
"""
Reproducible empirical audit of public pairwise leaderboards using frozen CLAIM v2.6.2 (claim_core.py).

Audits:
1. AlpacaEval 2.0 (tatsu-lab/alpaca_eval): all 25 models with discrete_win_rate > 50%
   vs gpt4_1106_preview (805 prompts; OOD = oasst + vicuna, in-domain = selfinstruct + koala + helpful_base),
   plus SESOI margin sensitivity across thr in {0.50, 0.52, 0.55, 0.60}.
2. LMSYS Chatbot Arena 55k (lmarena-ai/arena-human-preference-55k): all 10 unordered pairs
   with >= 300 decisive human votes (50 votes held out as train_ids for orientation;
   OOD = prompt_len >= 200 chars, in-domain = prompt_len < 200 chars).

Usage:
  python sims/public_leaderboard_audit.py --out public_audit --fig aux_files/docs/fig_public_audit.png
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from huggingface_hub import hf_hub_download
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
for _p in (SRC, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import claim_core as C

SEED = 20261214
ALPACAEVAL_LB_URL = (
    "https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/main/"
    "src/alpaca_eval/leaderboards/data_AlpacaEval_2/"
    "weighted_alpaca_eval_gpt4_turbo_leaderboard.csv"
)
ALPACAEVAL_RESULTS_TMPL = (
    "https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/main/"
    "results/{model}/weighted_alpaca_eval_gpt4_turbo/annotations.json"
)


def _test_bonf_sig(wins: np.ndarray, family_size: int) -> bool:
    """Unrounded Bonferroni-corrected test-set LCB check.

    ``claim_core`` reports ``lcb_bonf_test`` rounded to four decimals. Comparing
    that rounded value with the SESOI can flip a boundary case, so recompute the
    lower bound from the unrounded win counts.
    """
    w = np.asarray(wins, dtype=int)
    n = int(w.size)
    if n == 0:
        return False
    return bool(C.clopper_pearson_lcb(int(w.sum()), n, C.ALPHA / family_size) >= C.THR)


def _fetch_alpacaeval_model(name: str, cache_dir: str) -> List[Dict[str, Any]]:
    fp = os.path.join(cache_dir, "alpaca", f"{name}.json")
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    if not os.path.exists(fp):
        resp = requests.get(ALPACAEVAL_RESULTS_TMPL.format(model=name), timeout=30)
        resp.raise_for_status()
        with open(fp, "w", encoding="utf-8") as f:
            f.write(resp.text)
    with open(fp, encoding="utf-8") as f:
        return json.load(f)


def _extract_alpacaeval_arrays(
    df_m: pd.DataFrame, det: C.TextPromptShortcutDetector
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    g1 = str(df_m["generator_1"].iloc[0])
    g2 = str(df_m["generator_2"].iloc[0])
    pref = df_m["preference"].astype(float).to_numpy()
    if g2 == "gpt4_1106_preview" and g1 != "gpt4_1106_preview":
        cand_win = pref < 1.5
        cand_out = df_m["output_1"].astype(str).tolist()
        base_out = df_m["output_2"].astype(str).tolist()
    else:
        cand_win = pref > 1.5
        cand_out = df_m["output_2"].astype(str).tolist()
        base_out = df_m["output_1"].astype(str).tolist()
    tie = np.isclose(pref, 1.5, atol=1e-9)
    flags = det.flag_shortcuts(cand_out, base_out)
    wd = np.array([len(c.split()) - len(b.split()) for c, b in zip(cand_out, base_out)], dtype=float)
    return cand_win, tie, flags, wd


def _eval_alpacaeval_model(
    name: str,
    cand_win: np.ndarray,
    tie: np.ndarray,
    flags: np.ndarray,
    cal_idx: np.ndarray,
    test_idx: np.ndarray,
    ood_idx: np.ndarray,
    m_family: int,
    thr: float,
    use_tic: bool,
) -> pd.Series:
    def _slice(idxs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        keep = idxs[~tie[idxs]]
        w = cand_win[keep].astype(int)
        fl = flags[keep] if use_tic else np.zeros(len(keep), dtype=bool)
        ids = [f"{name}_{int(i)}" for i in keep]
        return w, fl, ids

    wc, fc, ic = _slice(cal_idx)
    wt, ft, it = _slice(test_idx)
    wo, fo, io_ = _slice(ood_idx)
    res = C.evaluate_hypotheses(
        {"m": wc},
        {"m": wt},
        ic,
        it,
        leakage_flag=fc,
        test_leakage_flag=ft,
        ood_leakage_flag=fo,
        ood_wins={"m": wo},
        ood_ids=io_,
        ledger=C.ValidationLedger(),
        require_ood=True,
        alpha=C.ALPHA / m_family,
        thr=thr,
    )
    return res.iloc[0]


def run_alpacaeval_audit(cache_dir: str, det: C.TextPromptShortcutDetector) -> Tuple[pd.DataFrame, pd.DataFrame]:
    lb_fp = os.path.join(cache_dir, "alpaca", "leaderboard.csv")
    os.makedirs(os.path.dirname(lb_fp), exist_ok=True)
    if not os.path.exists(lb_fp):
        r_lb = requests.get(ALPACAEVAL_LB_URL, timeout=30)
        r_lb.raise_for_status()
        with open(lb_fp, "w", encoding="utf-8") as f:
            f.write(r_lb.text)
    df_lb = pd.read_csv(lb_fp)
    cands = df_lb[df_lb["discrete_win_rate"] > 50.0].copy()
    models = cands["Unnamed: 0"].tolist()
    m_ae = len(models)

    ref = pd.DataFrame(_fetch_alpacaeval_model(models[0], cache_dir))
    ood_mask = ref["dataset"].isin(["oasst", "vicuna"]).to_numpy()
    in_idx = np.flatnonzero(~ood_mask)
    ood_idx = np.flatnonzero(ood_mask)
    perm_in = np.random.default_rng(SEED).permutation(in_idx)
    cal_idx = np.sort(perm_in[: len(perm_in) // 2])
    test_idx = np.sort(perm_in[len(perm_in) // 2 :])

    precomputed: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    rows = []
    for name in models:
        df_m = pd.DataFrame(_fetch_alpacaeval_model(name, cache_dir))
        if not (df_m["instruction"].values == ref["instruction"].values).all():
            raise ValueError(f"Instruction order mismatch for {name}")
        cand_win, tie, flags, wd = _extract_alpacaeval_arrays(df_m, det)
        precomputed.append((name, cand_win, tie, flags, wd))

        r_tic = _eval_alpacaeval_model(name, cand_win, tie, flags, cal_idx, test_idx, ood_idx, m_ae, C.THR, True)
        r_notic = _eval_alpacaeval_model(name, cand_win, tie, flags, cal_idx, test_idx, ood_idx, m_ae, C.THR, False)

        non_tie = ~tie
        p_naive = float(binomtest(int(cand_win[non_tie].sum()), int(non_tie.sum()), 0.50, alternative="greater").pvalue)
        t_mask = (~tie[test_idx])
        t_k = int(cand_win[test_idx][t_mask].sum())
        t_n = int(t_mask.sum())
        p_test_050 = float(binomtest(t_k, t_n, 0.50, alternative="greater").pvalue)
        p_test_055 = float(binomtest(t_k, t_n, C.THR, alternative="greater").pvalue)
        lb_row = cands[cands["Unnamed: 0"] == name].iloc[0]

        rows.append(
            {
                "model": name,
                "lb_win_rate": round(float(lb_row["win_rate"]), 2),
                "lb_discrete_wr": round(float(lb_row["discrete_win_rate"]), 2),
                "lb_lc_wr": round(float(lb_row["length_controlled_winrate"]), 2),
                "avg_len_chars": int(lb_row["avg_length"]),
                "mean_words_diff": round(float(wd.mean()), 1),
                "ties": int(tie.sum()),
                "tic_rate": round(float(flags.mean()), 3),
                "naive_p_vs_050": round(p_naive, 6),
                "naive_sig": bool(p_naive <= 0.05),
                "test_naive_p_vs_050": round(p_test_050, 6),
                "test_naive_sig_050": bool(p_test_050 <= 0.05),
                "test_naive_p_vs_055": round(p_test_055, 6),
                "test_naive_sig_055": bool(p_test_055 <= 0.05),
                "test_bonf_sig_055": _test_bonf_sig(cand_win[test_idx][t_mask], m_ae),
                "notic_cal_acc": float(r_notic["acc_cal_clean"]),
                "notic_test_acc": float(r_notic["acc_test_clean"]),
                "notic_ood_acc": float(r_notic["acc_ood_clean"]),
                "notic_lcb_cal": float(r_notic["lcb_bonf_cal"]),
                "notic_lcb_test": float(r_notic["lcb_bonf_test"]),
                "notic_lcb_ood": float(r_notic["lcb_bonf_ood"]),
                "notic_ood_shift": float(r_notic["ood_shift_abs"]),
                "notic_in_domain": bool(r_notic["in_domain_confirmed"]),
                "notic_cross_domain": bool(r_notic["cross_domain_confirmed"]),
                "notic_status": str(r_notic["scope_status"]),
                "tic_n_cal_clean": int(r_tic["n_cal_clean"]),
                "tic_cal_acc": float(r_tic["acc_cal_clean"]),
                "tic_test_acc": float(r_tic["acc_test_clean"]),
                "tic_ood_acc": float(r_tic["acc_ood_clean"]),
                "tic_in_domain": bool(r_tic["in_domain_confirmed"]),
                "tic_cross_domain": bool(r_tic["cross_domain_confirmed"]),
                "tic_status": str(r_tic["scope_status"]),
            }
        )

    # SESOI margin sensitivity curve
    sens_rows = []
    for thr in (0.50, 0.52, 0.55, 0.60):
        tic_pass = 0
        notic_pass = 0
        for name, cand_win, tie, flags, _ in precomputed:
            rt = _eval_alpacaeval_model(name, cand_win, tie, flags, cal_idx, test_idx, ood_idx, m_ae, thr, True)
            rn = _eval_alpacaeval_model(name, cand_win, tie, flags, cal_idx, test_idx, ood_idx, m_ae, thr, False)
            tic_pass += int(bool(rt["cross_domain_confirmed"]))
            notic_pass += int(bool(rn["cross_domain_confirmed"]))
        sens_rows.append(
            {
                "thr": thr,
                "m": m_ae,
                "strict_tic_on_confirmed": tic_pass,
                "tic_off_confirmed": notic_pass,
            }
        )

    return pd.DataFrame(rows), pd.DataFrame(sens_rows)


def run_arena_audit(cache_dir: str, det: C.TextPromptShortcutDetector) -> pd.DataFrame:
    arena_dir = os.path.join(cache_dir, "arena_55k")
    p_csv = hf_hub_download(
        repo_id="lmarena-ai/arena-human-preference-55k",
        filename="train.csv",
        repo_type="dataset",
        local_dir=arena_dir,
    )
    df_ar = pd.read_csv(p_csv)
    m1 = np.minimum(df_ar["model_a"], df_ar["model_b"])
    m2 = np.maximum(df_ar["model_a"], df_ar["model_b"])
    df_ar["pair"] = m1 + " vs " + m2
    df_ar["decisive"] = (df_ar["winner_model_a"] == 1) | (df_ar["winner_model_b"] == 1)
    top10 = df_ar.groupby("pair")["decisive"].sum().sort_values(ascending=False)
    top10_pairs = top10[top10 >= 300].index.tolist()
    m_ar = len(top10_pairs)

    rng = np.random.default_rng(SEED)
    ledger = C.ValidationLedger()
    rows = []

    for pair in top10_pairs:
        g = df_ar[(df_ar["pair"] == pair) & df_ar["decisive"]].sort_values("id").reset_index(drop=True)
        perm = rng.permutation(len(g))
        ori_df = g.iloc[perm[:50]]
        eval_df = g.iloc[perm[50:]].copy()

        mod1, mod2 = pair.split(" vs ")
        is_m1_a = ori_df["model_a"] == mod1
        ori_w = np.where(is_m1_a, ori_df["winner_model_a"] == 1, ori_df["winner_model_b"] == 1).astype(int)
        cand, base = (mod1, mod2) if ori_w.mean() >= 0.5 else (mod2, mod1)

        def _extract_pair(sub: pd.DataFrame) -> Tuple[np.ndarray, List[str], List[str]]:
            is_c_a = sub["model_a"] == cand
            w = np.where(is_c_a, sub["winner_model_a"] == 1, sub["winner_model_b"] == 1).astype(int)
            tc = np.where(is_c_a, sub["response_a"].astype(str), sub["response_b"].astype(str)).tolist()
            tb = np.where(is_c_a, sub["response_b"].astype(str), sub["response_a"].astype(str)).tolist()
            return w, tc, tb

        eval_df["prompt_len"] = eval_df["prompt"].astype(str).str.len()
        ood_df = eval_df[eval_df["prompt_len"] >= 200]
        in_df = eval_df[eval_df["prompt_len"] < 200]
        in_perm = rng.permutation(len(in_df))
        cal_df = in_df.iloc[in_perm[: len(in_perm) // 2]]
        test_df = in_df.iloc[in_perm[len(in_perm) // 2 :]]

        wc, tca, tcb = _extract_pair(cal_df)
        wt, tta, ttb = _extract_pair(test_df)
        wo, toa, tob = _extract_pair(ood_df)
        fc = det.flag_shortcuts(tca, tcb)
        ft = det.flag_shortcuts(tta, ttb)
        fo = det.flag_shortcuts(toa, tob)

        tr_ids = [f"ar_{x}" for x in ori_df["id"].tolist()]
        c_ids = [f"ar_{x}" for x in cal_df["id"].tolist()]
        t_ids = [f"ar_{x}" for x in test_df["id"].tolist()]
        o_ids = [f"ar_{x}" for x in ood_df["id"].tolist()]

        r_tic = C.evaluate_hypotheses(
            {"p": wc}, {"p": wt}, c_ids, t_ids,
            leakage_flag=fc, test_leakage_flag=ft, ood_leakage_flag=fo,
            train_ids=tr_ids, ood_wins={"p": wo}, ood_ids=o_ids,
            ledger=ledger, require_ood=True, alpha=C.ALPHA / m_ar,
        ).iloc[0]

        r_notic = C.evaluate_hypotheses(
            {"p": wc}, {"p": wt}, c_ids, t_ids,
            train_ids=tr_ids, ood_wins={"p": wo}, ood_ids=o_ids,
            ledger=C.ValidationLedger(), require_ood=True, alpha=C.ALPHA / m_ar,
        ).iloc[0]

        w_all = np.concatenate([wc, wt, wo])
        p_naive = float(binomtest(int(w_all.sum()), len(w_all), 0.50, alternative="greater").pvalue)
        p_test_050 = float(binomtest(int(wt.sum()), len(wt), 0.50, alternative="greater").pvalue)
        p_test_055 = float(binomtest(int(wt.sum()), len(wt), C.THR, alternative="greater").pvalue)

        rows.append(
            {
                "candidate": cand,
                "baseline": base,
                "n_eval": len(w_all),
                "raw_eval_wr": round(float(w_all.mean()), 4),
                "naive_p_vs_050": round(p_naive, 6),
                "naive_sig": bool(p_naive <= 0.05),
                "test_naive_p_vs_050": round(p_test_050, 6),
                "test_naive_sig_050": bool(p_test_050 <= 0.05),
                "test_naive_p_vs_055": round(p_test_055, 6),
                "test_naive_sig_055": bool(p_test_055 <= 0.05),
                "test_bonf_sig_055": _test_bonf_sig(wt, m_ar),
                "n_cal": len(wc),
                "n_test": len(wt),
                "n_ood": len(wo),
                "tic_rate_cal": round(float(fc.mean()), 3),
                "tic_cal_acc": float(r_tic["acc_cal_clean"]),
                "tic_test_acc": float(r_tic["acc_test_clean"]),
                "tic_ood_acc": float(r_tic["acc_ood_clean"]),
                "tic_in_domain": bool(r_tic["in_domain_confirmed"]),
                "tic_cross_domain": bool(r_tic["cross_domain_confirmed"]),
                "tic_status": str(r_tic["scope_status"]),
                "notic_cal_acc": float(r_notic["acc_cal_clean"]),
                "notic_test_acc": float(r_notic["acc_test_clean"]),
                "notic_ood_acc": float(r_notic["acc_ood_clean"]),
                "notic_in_domain": bool(r_notic["in_domain_confirmed"]),
                "notic_cross_domain": bool(r_notic["cross_domain_confirmed"]),
                "notic_status": str(r_notic["scope_status"]),
            }
        )

    return pd.DataFrame(rows)


def _cat_status(s: str) -> str:
    if s == "CONFIRMED_CROSS_DOMAIN":
        return "Confirmed"
    if "INSUFFICIENT" in s:
        return "Insufficient clean n"
    if "SELECTION_BIAS" in s:
        return "Selection bias guard"
    if "OOD" in s:
        return "OOD shift / NI fail"
    if "TEST_STAT" in s:
        return "Rejected on Test"
    return "Rejected on Cal"


def make_figure(df_ae: pd.DataFrame, df_ar: pd.DataFrame, out_fig: str) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.3,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=220)
    fig.patch.set_facecolor("white")

    benchmarks = [
        f"AlpacaEval 2.0\n(m = {len(df_ae)} models > 50%)",
        f"Chatbot Arena 55k\n(m = {len(df_ar)} pairs >= 300 votes)",
    ]
    naive_pct = [100 * df_ae["naive_sig"].mean(), 100 * df_ar["naive_sig"].mean()]
    test055_pct = [100 * df_ae["test_naive_sig_055"].mean(), 100 * df_ar["test_naive_sig_055"].mean()]
    notic_pct = [100 * df_ae["notic_cross_domain"].mean(), 100 * df_ar["notic_cross_domain"].mean()]
    tic_pct = [100 * df_ae["tic_cross_domain"].mean(), 100 * df_ar["tic_cross_domain"].mean()]

    x = np.arange(len(benchmarks))
    w = 0.19
    b1 = ax1.bar(x - 1.5 * w, naive_pct, width=w, color="#94a3b8", label="Full-sample vs 0.50 (p<=0.05)")
    b2 = ax1.bar(x - 0.5 * w, test055_pct, width=w, color="#64748b", label="Test-split vs 0.55 (p<=0.05)")
    b3 = ax1.bar(x + 0.5 * w, notic_pct, width=w, color="#2563eb", label="CLAIM v2.6.2 (tic filter OFF)")
    b4 = ax1.bar(x + 1.5 * w, tic_pct, width=w, color="#0f766e", label="CLAIM v2.6.2 strict (tic filter ON)")

    counts = [
        (
            f"{int(df_ae['naive_sig'].sum())}/{len(df_ae)}",
            f"{int(df_ae['test_naive_sig_055'].sum())}/{len(df_ae)}",
            f"{int(df_ae['notic_cross_domain'].sum())}/{len(df_ae)}",
            f"{int(df_ae['tic_cross_domain'].sum())}/{len(df_ae)}",
        ),
        (
            f"{int(df_ar['naive_sig'].sum())}/{len(df_ar)}",
            f"{int(df_ar['test_naive_sig_055'].sum())}/{len(df_ar)}",
            f"{int(df_ar['notic_cross_domain'].sum())}/{len(df_ar)}",
            f"{int(df_ar['tic_cross_domain'].sum())}/{len(df_ar)}",
        ),
    ]
    for bars, cnts in zip([b1, b2, b3, b4], zip(*counts)):
        for bar, c_txt in zip(bars, cnts):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.8,
                f"{bar.get_height():.0f}%\n({c_txt})",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(benchmarks)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Claims surviving gate (%)")
    ax1.set_title("A. Public leaderboard survival under CLAIM v2.6.2")
    ax1.grid(axis="y", ls=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

    ae_cat = df_ae["tic_status"].map(_cat_status)
    ar_cat = df_ar["tic_status"].map(_cat_status)
    cats = ["Confirmed", "Rejected on Cal", "Rejected on Test", "OOD shift / NI fail", "Selection bias guard", "Insufficient clean n"]
    ae_counts = [int((ae_cat == c).sum()) for c in cats]
    ar_counts = [int((ar_cat == c).sum()) for c in cats]

    y = np.arange(len(cats))
    h = 0.36
    ax2.barh(y - h / 2, ae_counts, height=h, color="#0284c7", label=f"AlpacaEval 2.0 (n={len(df_ae)})")
    ax2.barh(y + h / 2, ar_counts, height=h, color="#0f172a", label=f"Chatbot Arena 55k (n={len(df_ar)})")
    for yi, (va, vr) in enumerate(zip(ae_counts, ar_counts)):
        if va > 0:
            ax2.text(va + 0.25, yi - h / 2, str(va), va="center", fontsize=8.5, color="#0284c7", fontweight="bold")
        if vr > 0:
            ax2.text(vr + 0.25, yi + h / 2, str(vr), va="center", fontsize=8.5, color="#0f172a", fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(cats)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 13.5)
    ax2.set_xlabel("Number of models / pairs")
    ax2.set_title("B. Gate verdict breakdown (CLAIM strict)")
    ax2.grid(axis="x", ls=":", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True)

    fig.tight_layout(pad=1.6)
    os.makedirs(os.path.dirname(out_fig), exist_ok=True)
    fig.savefig(out_fig, dpi=220)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "public_audit"))
    ap.add_argument("--fig", default=os.path.join(ROOT, "aux_files", "docs", "fig_public_audit.png"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "work", "public_audit_cache"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    det = C.TextPromptShortcutDetector()

    df_ae, df_sens = run_alpacaeval_audit(args.cache, det)
    df_ar = run_arena_audit(args.cache, det)

    df_ae.to_csv(os.path.join(args.out, "alpacaeval2_audit.csv"), index=False)
    df_sens.to_csv(os.path.join(args.out, "alpacaeval2_sesoi_sensitivity.csv"), index=False)
    df_ar.to_csv(os.path.join(args.out, "arena55k_audit.csv"), index=False)
    make_figure(df_ae, df_ar, args.fig)

    print(
        f"AlpacaEval 2.0: full_050={int(df_ae['naive_sig'].sum())}/{len(df_ae)}, "
        f"test_050={int(df_ae['test_naive_sig_050'].sum())}/{len(df_ae)}, "
        f"test_055={int(df_ae['test_naive_sig_055'].sum())}/{len(df_ae)}, "
        f"test_bonf_055={int(df_ae['test_bonf_sig_055'].sum())}/{len(df_ae)}, "
        f"in_dom_notic={int(df_ae['notic_in_domain'].sum())}/{len(df_ae)}, "
        f"tic_off={int(df_ae['notic_cross_domain'].sum())}/{len(df_ae)}, "
        f"strict={int(df_ae['tic_cross_domain'].sum())}/{len(df_ae)}"
    )
    print(
        f"Arena 55k:      full_050={int(df_ar['naive_sig'].sum())}/{len(df_ar)}, "
        f"test_050={int(df_ar['test_naive_sig_050'].sum())}/{len(df_ar)}, "
        f"test_055={int(df_ar['test_naive_sig_055'].sum())}/{len(df_ar)}, "
        f"test_bonf_055={int(df_ar['test_bonf_sig_055'].sum())}/{len(df_ar)}, "
        f"in_dom_notic={int(df_ar['notic_in_domain'].sum())}/{len(df_ar)}, "
        f"tic_off={int(df_ar['notic_cross_domain'].sum())}/{len(df_ar)}, "
        f"strict={int(df_ar['tic_cross_domain'].sum())}/{len(df_ar)}"
    )
    print("SESOI sensitivity:\n", df_sens.to_string(index=False))


if __name__ == "__main__":
    main()
