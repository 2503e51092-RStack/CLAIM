#!/usr/bin/env python3
"""
Label-free + basic structural profiler across ALL real HypoBench tasks
(4 used in v1 + 5 unused directories), using frozen src/claim_core.py v2.6.2
TextPromptShortcutDetector. Never opens .pkl files.

Outputs: d:/CLAIM-git/work/v2_task_profile.csv and summary tables.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import claim_core as C  # frozen v2.6.2

DATA_ROOT = ROOT / "work" / "data" / "real"


def load_json_df(path: Path) -> pd.DataFrame:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return pd.DataFrame(obj)


def extract_task(
    name: str,
    kind: str,
    files: Dict[str, Path],
    cols: Tuple[str, ...],
    pos_fn: Callable[[str], bool],
    used_v1: bool,
) -> Dict[str, Any]:
    splits: Dict[str, Dict[str, Any]] = {}
    for sname, fpath in files.items():
        if not fpath.exists():
            continue
        df = load_json_df(fpath)
        y = df["label"].astype(str).map(pos_fn).astype(int).to_numpy()
        if kind == "pair":
            a = df[cols[0]].astype(str).tolist()
            b = df[cols[1]].astype(str).tolist()
            wd = np.array([len(x.split()) - len(y_.split()) for x, y_ in zip(a, b)], dtype=float)
            keys = [f"{x.strip()} ||| {y_.strip()}" for x, y_ in zip(a, b)]
            alt_keys = [f"{y_.strip()} ||| {x.strip()}" for x, y_ in zip(a, b)]
        else:
            if len(cols) == 2:
                # e.g., citation title + abstract
                a = [f"{t} {ab}".strip() for t, ab in zip(df[cols[0]].astype(str), df[cols[1]].astype(str))]
            else:
                a = df[cols[0]].astype(str).tolist()
            b = None
            wd = np.array([len(x.split()) for x in a], dtype=float)
            keys = [x.strip() for x in a]
            alt_keys = []
        splits[sname] = dict(a=a, b=b, y=y, wd=wd, keys=keys, alt_keys=alt_keys)
    return dict(name=name, kind=kind, used_v1=used_v1, splits=splits)


def build_tasks() -> List[Dict[str, Any]]:
    t = []
    # 4 v1 tasks
    t.append(extract_task(
        "persuasive_pairs", "pair",
        dict(train=DATA_ROOT/"persuasive_pairs/persuasive_pairs_human_gt_ind_train.json",
             test=DATA_ROOT/"persuasive_pairs/persuasive_pairs_human_gt_ind_test.json",
             ood=DATA_ROOT/"persuasive_pairs/persuasive_pairs_human_gt_ood.json"),
        ("argument_1", "argument_2"), lambda l: l == "first", True))
    t.append(extract_task(
        "headline_binary", "pair",
        dict(train=DATA_ROOT/"headline_binary/headline_binary_train.json",
             test=DATA_ROOT/"headline_binary/headline_binary_test.json",
             ood=DATA_ROOT/"headline_binary/headline_binary_ood.json"),
        ("headline_1", "headline_2"), lambda l: l.startswith("Headline 1"), True))
    t.append(extract_task(
        "retweet", "pair",
        dict(train=DATA_ROOT/"retweet/retweet_train.json",
             test=DATA_ROOT/"retweet/retweet_test.json",
             ood=DATA_ROOT/"retweet/retweet_ood.json"),
        ("first_tweet", "second_tweet"), lambda l: l == "first", True))
    t.append(extract_task(
        "deceptive_reviews", "single",
        dict(train=DATA_ROOT/"deceptive_reviews/hotel_reviews_train.json",
             test=DATA_ROOT/"deceptive_reviews/hotel_reviews_test.json",
             ood=DATA_ROOT/"deceptive_reviews/ood_hotel_reviews_all.json"),
        ("review_sentence",), lambda l: l == "deceptive", True))

    # Unused tasks
    t.append(extract_task(
        "dreaddit", "single",
        dict(train=DATA_ROOT/"dreaddit/dreaddit_ind_train.json",
             val=DATA_ROOT/"dreaddit/dreaddit_ind_val.json",
             test=DATA_ROOT/"dreaddit/dreaddit_ind_test.json",
             ood=DATA_ROOT/"dreaddit/dreaddit_ood.json"),
        ("text",), lambda l: l == "has stress", False))
    t.append(extract_task(
        "gptgc_detect (ood=llama)", "single",
        dict(train=DATA_ROOT/"gptgc_detect/WP_aigc_detect_train.json",
             val=DATA_ROOT/"gptgc_detect/WP_aigc_detect_val.json",
             test=DATA_ROOT/"gptgc_detect/WP_aigc_detect_test.json",
             ood=DATA_ROOT/"llamagc_detect/WP_aigc_detect_test.json"),
        ("story",), lambda l: l.upper() != "HUMAN", False))
    t.append(extract_task(
        "llamagc_detect (ood=gpt)", "single",
        dict(train=DATA_ROOT/"llamagc_detect/WP_aigc_detect_train.json",
             val=DATA_ROOT/"llamagc_detect/WP_aigc_detect_val.json",
             test=DATA_ROOT/"llamagc_detect/WP_aigc_detect_test.json",
             ood=DATA_ROOT/"gptgc_detect/WP_aigc_detect_test.json"),
        ("story",), lambda l: l.upper() != "HUMAN", False))
    for sub in ("same_journal_health", "same_journal_nips", "same_journal_radiology"):
        base = DATA_ROOT / "journal_same" / sub
        t.append(extract_task(
            sub, "single",
            dict(train=base/"citation_train.json",
                 val=base/"citation_val.json",
                 test=base/"citation_test.json",
                 ood=base/"ood_citation_test.json"),
            ("title", "abstract"), lambda l: l == "impactful", False))
    for sub in ("cross_journal_health_nips", "cross_journal_nips_health", "cross_journal_radiology_nips"):
        base = DATA_ROOT / "journal_cross" / sub
        if base.exists():
            t.append(extract_task(
                sub, "single",
                dict(train=base/"citation_train.json",
                     val=base/"citation_val.json",
                     test=base/"citation_test.json",
                     ood=base/"ood_citation_test.json"),
                ("title", "abstract"), lambda l: l == "impactful", False))
    return t


def fit_len_rule(tr: Dict[str, Any], kind: str) -> Tuple[float, int]:
    """Fit trivial length-only predictor strictly on train."""
    wd, y = tr["wd"], tr["y"]
    if kind == "pair":
        acc_pos = float(np.mean((wd > 0) == y))
        acc_neg = float(np.mean((wd < 0) == y))
        return 0.0, (1 if acc_pos >= acc_neg else -1)
    med = float(np.median(wd))
    acc_pos = float(np.mean((wd > med) == y))
    acc_neg = float(np.mean((wd <= med) == y))
    return med, (1 if acc_pos >= acc_neg else -1)


def eval_len_rule(sp: Dict[str, Any], kind: str, thr: float, sign: int, mask: np.ndarray) -> float:
    wd, y = sp["wd"][mask], sp["y"][mask]
    if len(y) == 0:
        return np.nan
    if kind == "pair":
        nz = wd != 0
        if nz.sum() == 0:
            return np.nan
        pred = (wd[nz] > 0) if sign > 0 else (wd[nz] < 0)
        return float(np.mean(pred == y[nz]))
    pred = (wd > thr) if sign > 0 else (wd <= thr)
    return float(np.mean(pred == y))


def main() -> None:
    det = C.TextPromptShortcutDetector()
    tasks = build_tasks()
    rows: List[Dict[str, Any]] = []
    ov_rows: List[Dict[str, Any]] = []

    for tk in tasks:
        name, kind, splits = tk["name"], tk["kind"], tk["splits"]
        thr, sign = fit_len_rule(splits["train"], kind)
        for sname, sp in splits.items():
            a, b, y, wd = sp["a"], sp["b"], sp["y"], sp["wd"]
            n = len(y)
            tic = np.asarray(det.flag_shortcuts(a, b if b is not None else [""] * n), bool)
            clean = ~tic
            n_clean = int(clean.sum())
            pos_m, neg_m = (y == 1), (y == 0)
            tic_pos = float(tic[pos_m].mean()) if pos_m.any() else np.nan
            tic_neg = float(tic[neg_m].mean()) if neg_m.any() else np.nan
            n_pos_c = int(y[clean].sum())
            n_neg_c = n_clean - n_pos_c
            min_cls_c = min(n_pos_c, n_neg_c)
            pos_share_raw = float(y.mean())
            pos_share_c = float(y[clean].mean()) if n_clean else np.nan
            keys = sp["keys"]
            dup_in = n - len(set(keys))
            rho_raw = float(spearmanr(wd, y).statistic) if (np.std(wd) > 0 and np.std(y) > 0) else 0.0
            rho_c = float(spearmanr(wd[clean], y[clean]).statistic) if (n_clean > 2 and np.std(wd[clean]) > 0 and np.std(y[clean]) > 0) else np.nan
            len_acc_raw = eval_len_rule(sp, kind, thr, sign, np.ones(n, bool))
            len_acc_c = eval_len_rule(sp, kind, thr, sign, clean)
            rows.append(dict(
                task=name, used_v1=tk["used_v1"], kind=kind, split=sname,
                N_raw=n, n_clean=n_clean, tic_rate=float(tic.mean()),
                tic_pos=tic_pos, tic_neg=tic_neg,
                pos_raw=pos_share_raw, pos_clean=pos_share_c, min_cls_clean=min_cls_c,
                dup_within=dup_in,
                len_rho_raw=rho_raw, len_rho_clean=rho_c,
                len_acc_raw=len_acc_raw, len_acc_clean=len_acc_c,
            ))

        # Cross-split exact overlap (incl. swapped pairs for pair tasks)
        def overlap(s1: str, s2: str) -> int:
            if s1 not in splits or s2 not in splits:
                return -1
            set1 = set(splits[s1]["keys"]) | set(splits[s1]["alt_keys"])
            return sum(1 for k in splits[s2]["keys"] if k in set1)

        ov_rows.append(dict(
            task=name,
            tr_te=overlap("train", "test"),
            tr_ood=overlap("train", "ood"),
            te_ood=overlap("test", "ood"),
            val_te=overlap("val", "test"),
        ))

    df = pd.DataFrame(rows)
    ov = pd.DataFrame(ov_rows)
    out_csv = ROOT / "work" / "v2_task_profile.csv"
    df.to_csv(out_csv, index=False)
    ov.to_csv(ROOT / "work" / "v2_task_overlap.csv", index=False)

    print("=== TEST & OOD PROFILES (all 7 real HypoBench tasks / variants) ===")
    sub = df[df.split.isin(["test", "ood"])].copy()
    cols_show = ["task", "split", "N_raw", "n_clean", "tic_rate", "tic_pos", "tic_neg", "pos_raw", "pos_clean", "min_cls_clean", "dup_within", "len_rho_raw", "len_acc_raw", "len_acc_clean"]
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 220)
    print(sub[cols_show].round(3).to_string(index=False))

    print("\n=== CROSS-SPLIT EXACT OVERLAP (raw text / pair, incl. swapped) ===")
    print(ov.to_string(index=False))

    # Highlight journal_same / journal_cross total sizes across train+val+test
    print("\n=== TRAIN+VAL+TEST SIZES FOR CITATION TASKS ===")
    cit = df[df.task.str.contains("journal") & df.split.isin(["train", "val", "test", "ood"])]
    print(cit.pivot_table(index="task", columns="split", values="N_raw").to_string())


if __name__ == "__main__":
    main()
