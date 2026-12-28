#!/usr/bin/env python3
"""Aggregate cached POSIX-scored Part B hypotheses into verdict & summary tables."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "sims"))
import claim_core as C
import v2_partb_analyze as A

MODELS = [
    ("gpt-oss-120b", ROOT / "work" / "responses_v2" / "local_gpt-oss-120b" / "responses_partb.jsonl", ROOT / "work" / "v2_partb" / "cache_gpt_oss_120b"),
    ("gpt-5.4-nano", ROOT / "work" / "responses_v2" / "local_gpt-5.4-nano-2026-03-17" / "responses_partb.jsonl", ROOT / "work" / "v2_partb" / "cache_gpt_5_4_nano"),
    ("gemini-3.5-flash-lite", ROOT / "work" / "responses_v2" / "local_gemini-3.5-flash-lite" / "responses_partb.jsonl", ROOT / "work" / "v2_partb" / "cache_gemini_3_5_flash_lite"),
]


DETECTOR = C.TextPromptShortcutDetector()


def _word_count(text: str) -> int:
    return len(text.split())


def _split_df(sp: dict, kind: str, one_pp_only: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    if kind == "pair":
        a, b, y = sp["a"], sp["b"], sp["y"]
        if one_pp_only and "one_pp" in sp:
            m = sp["one_pp"]
            a = [x for x, keep in zip(a, m) if keep]
            b = [x for x, keep in zip(b, m) if keep]
            y = y[m]
        wd = np.array([_word_count(x) - _word_count(z) for x, z in zip(a, b)], dtype=float)
        tic = DETECTOR.flag_shortcuts(a, b)
        return pd.DataFrame({"words_diff": wd, "_tic": tic}), y
    else:
        a, y = sp["a"], sp["y"]
        wd = np.array([_word_count(x) for x in a], dtype=float)
        tic = DETECTOR.flag_shortcuts(a, [""] * len(a))
        return pd.DataFrame({"words_diff": wd, "_tic": tic}), y


def evaluate_model(model_name: str, resp_path: pathlib.Path, cache_dir: pathlib.Path, tasks: dict, parse_mode: str) -> tuple[pd.DataFrame, dict]:
    hyps, excl, stats = A.load_hyps(resp_path, parse_mode=parse_mode)
    rng = np.random.default_rng(A.RW_SEED)
    rows: List[dict] = []

    for tname, tk in tasks.items():
        kind = tk["kind"]
        use_tic = bool(tk["primary_tic"])
        one_pp = tk["primary_group"] == "cluster_safe_1pp"

        # Precompute split lengths & offsets in flat text list
        offsets = {}
        cur = 0
        for s in ("train", "cal", "test", "ood"):
            sp = tk["splits"][s]
            n_s = len(sp["a"])
            offsets[s] = (cur, cur + n_s, sp["b"] is not None)
            cur += n_s * (2 if sp["b"] is not None else 1)

        base_dfs = {}
        ys = {}
        masks_1pp = {}
        for s in ("train", "cal", "test", "ood"):
            sp = tk["splits"][s]
            df_s, y_s = _split_df(sp, kind, one_pp_only=one_pp)
            base_dfs[s] = df_s
            ys[s] = y_s
            masks_1pp[s] = sp["one_pp"] if (one_pp and "one_pp" in sp) else np.ones(len(sp["a"]), dtype=bool)

        t_hyps = [h for h in hyps if h["task"] == tname]
        # Group by arm for m_arm, or all task hyps
        valid_cols: List[str] = []
        valid_hyps: List[dict] = []
        split_raw: Dict[str, Dict[str, np.ndarray]] = {s: {} for s in ("train", "cal", "test", "ood")}

        for h in t_hyps:
            cf = cache_dir / f"{hashlib.md5(h['hid'].encode()).hexdigest()}.json"
            if not cf.exists():
                continue
            obj = json.loads(cf.read_text(encoding="utf-8"))
            if obj.get("status") != "ok" or obj.get("scores") is None:
                continue
            sc = np.asarray([np.nan if v is None else float(v) for v in obj["scores"]], dtype=float)
            col = h["hid"]
            ok_col = True
            for s in ("train", "cal", "test", "ood"):
                st_idx, _, has_b = offsets[s]
                n_s = len(tk["splits"][s]["a"])
                if has_b:
                    sa = sc[st_idx : st_idx + n_s]
                    sb = sc[st_idx + n_s : st_idx + 2 * n_s]
                    raw_s = (sa - sb)[masks_1pp[s]]
                else:
                    raw_s = sc[st_idx : st_idx + n_s][masks_1pp[s]]
                if not np.isfinite(raw_s).any():
                    ok_col = False
                    break
                split_raw[s][col] = raw_s
            if ok_col:
                valid_cols.append(col)
                valid_hyps.append(h)

        if not valid_cols:
            continue

        # Sanitize & binarize per split (cal/test/ood) with train-fitted TextLengthSanitizer
        df_tr = base_dfs["train"].copy()
        for col in valid_cols:
            df_tr[col] = split_raw["train"][col]

        wins_by_split: Dict[str, Dict[str, np.ndarray]] = {}
        tic_masks: Dict[str, np.ndarray] = {}
        for s in ("cal", "test", "ood"):
            df_ev = base_dfs[s].copy()
            for col in valid_cols:
                df_ev[col] = split_raw[s][col]
            tic_keep = (~df_ev["_tic"].to_numpy()) if use_tic else np.ones(len(df_ev), dtype=bool)
            tic_masks[s] = tic_keep
            wins_by_split[s] = A.sanitize_and_binarize(
                df_tr, df_ev, ys[s], valid_cols, kind=kind, tie_preserving=True, clip=False
            )

        # Evaluate per arm (m = len(arm_hyps))
        for arm in A.ARMS:
            arm_hyps = [h for h in valid_hyps if h["arm"] == arm]
            m_arm = len(arm_hyps)
            if m_arm == 0:
                continue
            cols_arm = [h["hid"] for h in arm_hyps]
            p_cal = np.zeros(m_arm)
            p_test = np.zeros(m_arm)
            p_pool = np.zeros(m_arm)
            p_ood = np.zeros(m_arm)
            p_uncorr = np.zeros(m_arm)
            log_e_pool = np.zeros(m_arm)
            mat_pool = []

            for i, col in enumerate(cols_arm):
                wc = wins_by_split["cal"][col][tic_masks["cal"]]
                wt = wins_by_split["test"][col][tic_masks["test"]]
                wo = wins_by_split["ood"][col][tic_masks["ood"]]
                kc, nc = int(np.nansum(wc)), int(np.sum(~np.isnan(wc)))
                kt, nt = int(np.nansum(wt)), int(np.sum(~np.isnan(wt)))
                ko, no = int(np.nansum(wo)), int(np.sum(~np.isnan(wo)))
                kp, np_ = kc + kt, nc + nt

                p_cal[i] = A.exact_p(kc, nc, A.P0)
                p_test[i] = A.exact_p(kt, nt, A.P0)
                p_pool[i] = A.exact_p(kp, np_, A.P0)
                p_ood[i] = A.exact_p(ko, no, A.P0 - A.OOD_NI)
                p_uncorr[i] = 1.0 if (np_ <= 0 or kp <= 0) else float(binom.sf(kp - 1, np_, 0.50))
                log_e_pool[i] = A.log_e_unif(kp, np_, A.P0)
                mat_pool.append(np.concatenate([wc, wt]))

            mat_arr = np.column_stack(mat_pool)
            holm_p = A.holm_vec(p_pool, A.ALPHA)
            rw_p = A.rw_stepdown(mat_arr, m_arm, rng, B=A.B_RW, alpha=A.ALPHA)
            eholm_p = A.e_holm_vec(log_e_pool, A.ALPHA)

            for i, h in enumerate(arm_hyps):
                wc = wins_by_split["cal"][h["hid"]][tic_masks["cal"]]
                wt = wins_by_split["test"][h["hid"]][tic_masks["test"]]
                wo = wins_by_split["ood"][h["hid"]][tic_masks["ood"]]
                nc, nt, no = int(np.sum(~np.isnan(wc))), int(np.sum(~np.isnan(wt))), int(np.sum(~np.isnan(wo)))
                kc, kt, ko = int(np.nansum(wc)), int(np.nansum(wt)), int(np.nansum(wo))
                ac = kc / nc if nc > 0 else np.nan
                at = kt / nt if nt > 0 else np.nan
                ao = ko / no if no > 0 else np.nan
                shift_ok = (np.isfinite(ac) and np.isfinite(ao) and abs(ac - ao) <= A.OOD_SHIFT)
                n_ok = (nc >= A.MIN_N) and (nt >= A.MIN_N) and (no >= A.MIN_N)
                claim_strict = bool(
                    n_ok
                    and (p_cal[i] <= A.ALPHA / m_arm)
                    and (p_test[i] <= A.ALPHA / m_arm)
                    and (p_ood[i] <= A.ALPHA / m_arm)
                    and shift_ok
                )
                rows.append(
                    {
                        "model": model_name,
                        "parse_mode": parse_mode,
                        "task": tname,
                        "arm": arm,
                        "hid": h["hid"],
                        "m_arm": m_arm,
                        "n_cal": nc,
                        "acc_cal": round(ac, 4) if np.isfinite(ac) else np.nan,
                        "n_test": nt,
                        "acc_test": round(at, 4) if np.isfinite(at) else np.nan,
                        "n_ood": no,
                        "acc_ood": round(ao, 4) if np.isfinite(ao) else np.nan,
                        "claim_v262_tie_pres": claim_strict,
                        "holm_pooled": bool((nc + nt >= 2 * A.MIN_N) and holm_p[i]),
                        "rw_pooled": bool((nc + nt >= 2 * A.MIN_N) and rw_p[i]),
                        "e_unif_holm": bool((nc + nt >= 2 * A.MIN_N) and eholm_p[i]),
                        "uncorr_050": bool((nc + nt > 0) and (p_uncorr[i] <= A.ALPHA)),
                    }
                )

    return pd.DataFrame(rows), stats


def main() -> None:
    tasks = A.load_partb_tasks()
    all_dfs = []
    for mode in ("repaired", "strict"):
        for model_name, resp_path, cache_dir in MODELS:
            df_m, _ = evaluate_model(model_name, resp_path, cache_dir, tasks, mode)
            all_dfs.append(df_m)
    full = pd.concat(all_dfs, ignore_index=True)
    out_csv = ROOT / "work" / "v2_partb" / "partb_verdicts_all.csv"
    full.to_csv(out_csv, index=False)

    summary = (
        full.groupby(["parse_mode", "model", "task"], as_index=False)
        .agg(
            n_eval=("hid", "count"),
            claim_v262=("claim_v262_tie_pres", "sum"),
            holm_pooled=("holm_pooled", "sum"),
            rw_pooled=("rw_pooled", "sum"),
            e_unif_holm=("e_unif_holm", "sum"),
            uncorr_050=("uncorr_050", "sum"),
        )
    )
    sum_csv = ROOT / "work" / "v2_partb" / "partb_summary_by_task.csv"
    summary.to_csv(sum_csv, index=False)
    print("=== PART B SUMMARY BY TASK ===")
    print(summary.to_string(index=False))

    tot = (
        full.groupby(["parse_mode", "model"], as_index=False)
        .agg(
            n_eval=("hid", "count"),
            claim_v262=("claim_v262_tie_pres", "sum"),
            holm_pooled=("holm_pooled", "sum"),
            rw_pooled=("rw_pooled", "sum"),
            e_unif_holm=("e_unif_holm", "sum"),
            uncorr_050=("uncorr_050", "sum"),
        )
    )
    print("\n=== PART B TOTALS BY MODEL ===")
    print(tot.to_string(index=False))


if __name__ == "__main__":
    main()
