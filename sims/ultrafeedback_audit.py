#!/usr/bin/env python3
"""
Power-aligned, post-hoc audit on UltraFeedback GPT-4 preference judgements
using frozen CLAIM v2.6.2 (claim_core.py).

Design (post-hoc protocol; pinned dataset revision):
- Dataset: argilla/ultrafeedback-binarized-preferences-cleaned (GPT-4 ratings,
  revision 770076f077c4c5e298498fa32f804857f46d5134, file data/train-00000-of-00001.parquet;
  DATASET_FILE matches DATASET_REV — if the dataset is re-tagged, update both)
- In-domain sources: sharegpt, ultrachat, evol_instruct
- OOD sources: flan_v2_cot, false_qa, flan_v2_p3
- Sample size: N_raw = 800 per split (train=800, cal=800, test=800, ood=800)
  -> At <=15% tic flagging, n_clean >= 680 gives >=87% two-split power at p=0.62, m=3.
- Family size: m = 3 continuous-score arms evaluated in ONE single
  evaluate_hypotheses() call with ONE shared ValidationLedger (fitted on train, clip=False):
  1. H1_oracle_rating_margin: Oracle label-preservation sanity check (chosen-rating - rejected-rating;
     raw accuracy = 1.000 by construction) testing whether TextLengthSanitizer preserves true signal.
  2. H2_length_only:          Sanitizer invariance check (words_A - words_B residualized on words_diff;
     collapses to ~0.50 by construction).
  3. H3_markdown_format:      Confounded formatting proxy (markdown_A - markdown_B), residualized on words_diff.
- Scope: Post-hoc protocol; labels are GPT-4 judgements (not human ground truth).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
try:
    from huggingface_hub import hf_hub_download
    _HF_IMPORT_ERROR = None
except ImportError as exc:  # optional [audit] extra; keeps module importable for unit tests
    hf_hub_download = None  # type: ignore[assignment]
    _HF_IMPORT_ERROR = exc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
for _p in (SRC, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import claim_core as C

DATASET_ID = "argilla/ultrafeedback-binarized-preferences-cleaned"
DATASET_REV = "770076f077c4c5e298498fa32f804857f46d5134"
DATASET_FILE = "data/train-00000-of-00001.parquet"
SEED = 20261223
N_RAW_PER_SPLIT = 800
FAMILY_SIZE = 3
IN_DOMAIN_SOURCES = ("sharegpt", "ultrachat", "evol_instruct")
OOD_SOURCES = ("flan_v2_cot", "false_qa", "flan_v2_p3")
MD_RE = re.compile(r"(\*\*|```|`|^\s*#+\s|^\s*[-*]\s|^\s*\d+\.\s)", re.MULTILINE)


def _extract_assistant_text(conv: object) -> str:
    if isinstance(conv, (list, np.ndarray)):
        for msg in reversed(conv):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                return str(msg.get("content", ""))
        if len(conv) > 0 and isinstance(conv[-1], dict):
            return str(conv[-1].get("content", ""))
    return str(conv)


def _markdown_count(text: str) -> float:
    return float(len(MD_RE.findall(text)))


def _prepare_splits(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED)

    decisive = df[df["chosen-rating"] > df["rejected-rating"]].copy().reset_index(drop=True)
    in_df = decisive[decisive["source"].isin(IN_DOMAIN_SOURCES)].copy().reset_index(drop=True)
    ood_pool = decisive[decisive["source"].isin(OOD_SOURCES)].copy().reset_index(drop=True)

    if len(in_df) < 3 * N_RAW_PER_SPLIT:
        raise ValueError(f"Insufficient in-domain rows: {len(in_df)} < {3 * N_RAW_PER_SPLIT}")
    if len(ood_pool) < N_RAW_PER_SPLIT:
        raise ValueError(f"Insufficient OOD rows: {len(ood_pool)} < {N_RAW_PER_SPLIT}")

    in_idx = rng.permutation(len(in_df))[: 3 * N_RAW_PER_SPLIT]
    ood_idx = rng.permutation(len(ood_pool))[:N_RAW_PER_SPLIT]

    train_df = in_df.iloc[in_idx[:N_RAW_PER_SPLIT]].copy().reset_index(drop=True)
    cal_df = in_df.iloc[in_idx[N_RAW_PER_SPLIT : 2 * N_RAW_PER_SPLIT]].copy().reset_index(drop=True)
    test_df = in_df.iloc[in_idx[2 * N_RAW_PER_SPLIT :]].copy().reset_index(drop=True)
    ood_df = ood_pool.iloc[ood_idx].copy().reset_index(drop=True)

    for tag, part in (("train", train_df), ("cal", cal_df), ("test", test_df), ("ood", ood_df)):
        flip = rng.random(len(part)) < 0.5
        c_txt = [_extract_assistant_text(x) for x in part["chosen"]]
        r_txt = [_extract_assistant_text(x) for x in part["rejected"]]
        c_rat = part["chosen-rating"].to_numpy(dtype=float)
        r_rat = part["rejected-rating"].to_numpy(dtype=float)

        part["pair_id"] = [f"uf_{tag}_{i}" for i in range(len(part))]
        part["output_a"] = [r if f else c for c, r, f in zip(c_txt, r_txt, flip)]
        part["output_b"] = [c if f else r for c, r, f in zip(c_txt, r_txt, flip)]
        part["first_is_chosen"] = ~flip
        part["words_diff"] = [len(a.split()) - len(b.split()) for a, b in zip(part["output_a"], part["output_b"])]
        part["H1_oracle_rating_margin"] = np.where(flip, r_rat - c_rat, c_rat - r_rat)
        part["H2_length_only"] = part["words_diff"].astype(float)
        part["H3_markdown_format"] = [
            _markdown_count(a) - _markdown_count(b) for a, b in zip(part["output_a"], part["output_b"])
        ]
    return train_df, cal_df, test_df, ood_df


def run_audit(out_dir: str, tie_preserving: bool = False) -> pd.DataFrame:
    if hf_hub_download is None:
        raise ImportError(
            "Optional [audit] dependency missing. Run: pip install '.[audit]'"
        ) from _HF_IMPORT_ERROR
    pq_path = hf_hub_download(DATASET_ID, DATASET_FILE, repo_type="dataset", revision=DATASET_REV)
    raw_df = pd.read_parquet(pq_path)
    train_df, cal_df, test_df, ood_df = _prepare_splits(raw_df)

    hyps = ["H1_oracle_rating_margin", "H2_length_only", "H3_markdown_format"]
    san = C.TextLengthSanitizer(("words_diff",)).fit(train_df[["words_diff"] + hyps], feature_cols=hyps)

    det = C.TextPromptShortcutDetector()
    cal_tic = det.flag_shortcuts(cal_df["output_a"].tolist(), cal_df["output_b"].tolist())
    test_tic = det.flag_shortcuts(test_df["output_a"].tolist(), test_df["output_b"].tolist())
    ood_tic = det.flag_shortcuts(ood_df["output_a"].tolist(), ood_df["output_b"].tolist())

    def _binarize_wins(
        df: pd.DataFrame,
        scores: np.ndarray,
        raw_scores: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        non_tie = np.isfinite(scores) & (np.abs(scores) >= 1e-12)
        if tie_preserving and raw_scores is not None:
            non_tie = non_tie & np.isfinite(raw_scores) & (np.abs(raw_scores) >= 1e-12)
        wins = ((scores > 0.0) == df["first_is_chosen"].to_numpy(dtype=bool)).astype(int)
        return wins, non_tie

    res_cal = san.transform(cal_df[["words_diff"] + hyps], clip=False)
    res_test = san.transform(test_df[["words_diff"] + hyps], clip=False)
    res_ood = san.transform(ood_df[["words_diff"] + hyps], clip=False)

    cal_w_all, cal_nt_all = {}, {}
    test_w_all, test_nt_all = {}, {}
    ood_w_all, ood_nt_all = {}, {}
    raw_cal_acc, raw_test_acc = {}, {}
    raw_nt_counts, broken_tie_counts = {}, {}

    for hyp in hyps:
        raw_cal = cal_df[hyp].to_numpy(dtype=float)
        raw_test = test_df[hyp].to_numpy(dtype=float)
        raw_ood = ood_df[hyp].to_numpy(dtype=float)
        res_cal_h = res_cal[hyp].to_numpy(dtype=float)
        res_test_h = res_test[hyp].to_numpy(dtype=float)
        res_ood_h = res_ood[hyp].to_numpy(dtype=float)

        cal_w_all[hyp], cal_nt_all[hyp] = _binarize_wins(cal_df, res_cal_h, raw_cal)
        test_w_all[hyp], test_nt_all[hyp] = _binarize_wins(test_df, res_test_h, raw_test)
        ood_w_all[hyp], ood_nt_all[hyp] = _binarize_wins(ood_df, res_ood_h, raw_ood)

        raw_tie_test = (~np.isfinite(raw_test)) | (np.abs(raw_test) < 1e-12)
        res_nontie_test = np.isfinite(res_test_h) & (np.abs(res_test_h) >= 1e-12)
        raw_nt_counts[hyp] = int((~raw_tie_test).sum())
        broken_tie_counts[hyp] = int((raw_tie_test & res_nontie_test).sum())

        wc_raw, kc_raw = _binarize_wins(cal_df, raw_cal)
        wt_raw, kt_raw = _binarize_wins(test_df, raw_test)
        raw_cal_acc[hyp] = round(float(wc_raw[kc_raw].mean()), 4) if kc_raw.any() else 0.0
        raw_test_acc[hyp] = round(float(wt_raw[kt_raw].mean()), 4) if kt_raw.any() else 0.0

    # Common decisive masks so all m=3 hypotheses are evaluated in ONE single call with ONE ValidationLedger
    kc = np.logical_and.reduce([cal_nt_all[h] for h in hyps])
    kt = np.logical_and.reduce([test_nt_all[h] for h in hyps])
    ko = np.logical_and.reduce([ood_nt_all[h] for h in hyps])

    ledger = C.ValidationLedger()
    out_df = C.evaluate_hypotheses(
        cal_wins={h: cal_w_all[h][kc] for h in hyps},
        test_wins={h: test_w_all[h][kt] for h in hyps},
        cal_ids=cal_df.loc[kc, "pair_id"].tolist(),
        test_ids=test_df.loc[kt, "pair_id"].tolist(),
        leakage_flag=cal_tic[kc],
        test_leakage_flag=test_tic[kt],
        ood_leakage_flag=ood_tic[ko],
        train_ids=train_df["pair_id"].tolist(),
        ood_wins={h: ood_w_all[h][ko] for h in hyps},
        ood_ids=ood_df.loc[ko, "pair_id"].tolist(),
        ledger=ledger,
        require_ood=True,
        family_size=FAMILY_SIZE,
    )

    out_df["raw_pre_sanitizer_cal_acc"] = [raw_cal_acc[h] for h in out_df["hypothesis"]]
    out_df["raw_pre_sanitizer_test_acc"] = [raw_test_acc[h] for h in out_df["hypothesis"]]
    out_df["raw_nonties_test_indiv"] = [raw_nt_counts[h] for h in out_df["hypothesis"]]
    out_df["broken_ties_test_indiv"] = [broken_tie_counts[h] for h in out_df["hypothesis"]]
    out_df["tie_preserving"] = bool(tie_preserving)
    out_df["cal_tic_rate"] = round(float(cal_tic[kc].mean()), 4) if kc.any() else 0.0
    out_df["test_tic_rate"] = round(float(test_tic[kt].mean()), 4) if kt.any() else 0.0
    out_df["ood_tic_rate"] = round(float(ood_tic[ko].mean()), 4) if ko.any() else 0.0
    out_df["label_scope"] = "Post-hoc GPT-4 preference judgements (UltraFeedback); H1 oracle sanity check, H2 invariance check"

    os.makedirs(out_dir, exist_ok=True)
    out_name = "ultrafeedback_audit_tie_preserving.csv" if tie_preserving else "ultrafeedback_audit.csv"
    out_csv = os.path.join(out_dir, out_name)
    out_df.to_csv(out_csv, index=False)

    if not tie_preserving:
        cfg = {
            "protocol": "post-hoc",
            "dataset": DATASET_ID,
            "dataset_revision": DATASET_REV,
            "label_scope": "GPT-4 preference judgements",
            "seed": SEED,
            "n_raw_per_split": N_RAW_PER_SPLIT,
            "family_size": FAMILY_SIZE,
            "in_domain_sources": list(IN_DOMAIN_SOURCES),
            "ood_sources": list(OOD_SOURCES),
            "hypotheses": hyps,
            "h1_note": "Oracle label-preservation sanity check (raw=1.000 by construction)",
            "h2_note": "Sanitizer invariance check (collapses to ~0.50 by construction)",
        }
        with open(os.path.join(out_dir, "ultrafeedback_config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
            f.write("\n")
    return out_df


def main() -> None:
    ap = argparse.ArgumentParser(description="Run power-aligned UltraFeedback audit under CLAIM v2.6.2")
    ap.add_argument("--out", default=os.path.join(ROOT, "public_audit"), help="Output directory")
    ap.add_argument(
        "--tie-preserving",
        action="store_true",
        help="Keep raw ties (|raw| < 1e-12) out of sanitized evaluation and write ultrafeedback_audit_tie_preserving.csv",
    )
    args = ap.parse_args()
    df = run_audit(args.out, tie_preserving=args.tie_preserving)
    cols = [
        "hypothesis", "raw_nonties_test_indiv", "broken_ties_test_indiv",
        "raw_pre_sanitizer_test_acc", "n_cal_clean", "n_test_clean", "n_ood_clean",
        "acc_cal_clean", "acc_test_clean", "acc_ood_clean", "lcb_bonf_test", "lcb_bonf_ood",
        "ood_shift_abs", "scope_status",
    ]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
