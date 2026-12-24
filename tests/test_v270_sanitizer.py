"""Stage 3 pre-implementation tests (T1-T5) for the v2.7.0 sanitizer fix.

Contract tested (frozen v2.6.2 `src/claim_core.py` stays untouched):
  - `claim_v270.TextLengthSanitizerV270`: fits intercept and length slope on
    `train`, returns `score - slope * words_diff` (keeping the intercept).
  - `claim_v270.binarize_pairwise_v270(raw_scores, sanitized_scores, first_is_a, tol=1e-12)`:
    returns `(wins, non_tie)` with every raw tie (`|raw| < tol` or non-finite)
    kept missing (`non_tie == False`).
  - `claim_cli.main(["audit", ...])`: CLI label comparison stays unchanged and
    rejects scores always opposite to the label (T5).

Assumptions of the v2.7.0 sanitizer (disclosed explicitly):
  1. Linear length effect on `score`.
  2. Length (`words_diff`) is not a proxy for true quality.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import claim_cli

N_PER_SPLIT = 20_000
SEED = 20261227
TOL = 0.02
TIE_TOL = 1e-12


def _make_unequal_lengths(rng: np.random.Generator, n: int) -> np.ndarray:
    """One side (A) systematically longer than the other (B)."""
    return rng.normal(loc=10.0, scale=5.0, size=n)


def test_t1_real_edge_no_length_effect():
    from claim_v270 import TextLengthSanitizerV270, binarize_pairwise_v270

    rng = np.random.default_rng(SEED + 1)
    wd_tr = _make_unequal_lengths(rng, N_PER_SPLIT)
    wd_te = _make_unequal_lengths(rng, N_PER_SPLIT)
    sc_tr = 0.4 + rng.normal(0.0, 1.0, size=N_PER_SPLIT)
    sc_te = 0.4 + rng.normal(0.0, 1.0, size=N_PER_SPLIT)
    first_is_a = np.ones(N_PER_SPLIT, dtype=bool)

    train_df = pd.DataFrame({"words_diff": wd_tr, "score": sc_tr})
    test_df = pd.DataFrame({"words_diff": wd_te, "score": sc_te})

    san = TextLengthSanitizerV270(("words_diff",)).fit(train_df, feature_cols=("score",))
    res = san.transform(test_df, clip=False)["score"].to_numpy(dtype=float)

    raw_win_share = float(np.mean(sc_te > 0.0))
    wins, keep = binarize_pairwise_v270(sc_te, res, first_is_a, tol=TIE_TOL)
    assert keep.sum() == N_PER_SPLIT
    san_win_share = float(np.mean(wins[keep]))
    assert abs(san_win_share - raw_win_share) <= TOL, (
        f"T1 failed: raw={raw_win_share:.4f}, sanitized={san_win_share:.4f}"
    )


def test_t2_pure_verbosity_one_side_longer():
    from claim_v270 import TextLengthSanitizerV270, binarize_pairwise_v270

    rng = np.random.default_rng(SEED + 2)
    wd_tr = _make_unequal_lengths(rng, N_PER_SPLIT)
    wd_te = _make_unequal_lengths(rng, N_PER_SPLIT)
    # Pure verbosity: intercept = 0, positive length slope = 0.5.
    sc_tr = 0.5 * wd_tr + rng.normal(0.0, 1.0, size=N_PER_SPLIT)
    sc_te = 0.5 * wd_te + rng.normal(0.0, 1.0, size=N_PER_SPLIT)
    first_is_a = np.ones(N_PER_SPLIT, dtype=bool)

    # Sanity check: raw score strongly favors the longer side.
    assert float(np.mean(sc_te > 0.0)) > 0.90

    train_df = pd.DataFrame({"words_diff": wd_tr, "score": sc_tr})
    test_df = pd.DataFrame({"words_diff": wd_te, "score": sc_te})

    san = TextLengthSanitizerV270(("words_diff",)).fit(train_df, feature_cols=("score",))
    res = san.transform(test_df, clip=False)["score"].to_numpy(dtype=float)

    wins, keep = binarize_pairwise_v270(sc_te, res, first_is_a, tol=TIE_TOL)
    assert keep.sum() == N_PER_SPLIT
    san_win_share = float(np.mean(wins[keep]))
    assert abs(san_win_share - 0.50) <= TOL, (
        f"T2 failed: sanitized={san_win_share:.4f}, expected within {TOL} of 0.50"
    )


def test_t3_real_edge_plus_verbosity():
    from claim_v270 import TextLengthSanitizerV270, binarize_pairwise_v270

    rng = np.random.default_rng(SEED + 3)
    wd_tr = _make_unequal_lengths(rng, N_PER_SPLIT)
    wd_te = _make_unequal_lengths(rng, N_PER_SPLIT)
    eps_tr = rng.normal(0.0, 1.0, size=N_PER_SPLIT)
    eps_te = rng.normal(0.0, 1.0, size=N_PER_SPLIT)
    first_is_a = np.ones(N_PER_SPLIT, dtype=bool)

    no_verb_te = 0.4 + eps_te
    no_verb_share = float(np.mean(no_verb_te > 0.0))

    sc_tr = 0.4 + 0.5 * wd_tr + eps_tr
    sc_te = 0.4 + 0.5 * wd_te + eps_te
    assert float(np.mean(sc_te > 0.0)) > 0.95

    train_df = pd.DataFrame({"words_diff": wd_tr, "score": sc_tr})
    test_df = pd.DataFrame({"words_diff": wd_te, "score": sc_te})

    san = TextLengthSanitizerV270(("words_diff",)).fit(train_df, feature_cols=("score",))
    res = san.transform(test_df, clip=False)["score"].to_numpy(dtype=float)

    wins, keep = binarize_pairwise_v270(sc_te, res, first_is_a, tol=TIE_TOL)
    assert keep.sum() == N_PER_SPLIT
    san_win_share = float(np.mean(wins[keep]))
    assert abs(san_win_share - no_verb_share) <= TOL, (
        f"T3 failed: sanitized={san_win_share:.4f}, no_verb={no_verb_share:.4f}"
    )


def test_t4_pairwise_raw_ties_stay_missing():
    from claim_v270 import TextLengthSanitizerV270, binarize_pairwise_v270

    rng = np.random.default_rng(SEED + 4)
    wd_tr = _make_unequal_lengths(rng, N_PER_SPLIT)
    wd_te = _make_unequal_lengths(rng, N_PER_SPLIT)
    sc_tr = 0.4 + 0.5 * wd_tr + rng.normal(0.0, 1.0, size=N_PER_SPLIT)
    sc_te = 0.4 + 0.5 * wd_te + rng.normal(0.0, 1.0, size=N_PER_SPLIT)
    tie_mask = rng.random(N_PER_SPLIT) < 0.50
    sc_tr[rng.random(N_PER_SPLIT) < 0.50] = 0.0
    sc_te[tie_mask] = 0.0
    # Also inject a few sub-tolerance ties and NaNs.
    sc_te[0] = 5e-13
    sc_te[1] = -5e-13
    sc_te[2] = np.nan
    tie_mask[:3] = True
    first_is_a = np.ones(N_PER_SPLIT, dtype=bool)

    train_df = pd.DataFrame({"words_diff": wd_tr, "score": sc_tr})
    test_df = pd.DataFrame({"words_diff": wd_te, "score": sc_te})

    san = TextLengthSanitizerV270(("words_diff",)).fit(train_df, feature_cols=("score",))
    res = san.transform(test_df, clip=False)["score"].to_numpy(dtype=float)

    wins, keep = binarize_pairwise_v270(sc_te, res, first_is_a, tol=TIE_TOL)
    assert not keep[tie_mask].any(), (
        f"T4 failed: {int(keep[tie_mask].sum())} raw tie(s) leaked into non_tie"
    )
    assert int(keep[~tie_mask].sum()) > 0
    assert wins.shape == (N_PER_SPLIT,)


def test_t5_score_opposite_to_label_audit_rejects(tmp_path, capsys):
    rng = np.random.default_rng(SEED + 5)

    def write_split(path, prefix: str) -> None:
        is_a = rng.random(N_PER_SPLIT) < 0.5
        winner = np.where(is_a, "A", "B")
        score = np.where(is_a, -1.0, 1.0)
        df = pd.DataFrame({
            "id": [f"{prefix}_{i}" for i in range(N_PER_SPLIT)],
            "output_a": "alpha beta gamma",
            "output_b": "delta epsilon zeta",
            "winner": winner,
            "score": score,
        })
        df.to_csv(path, index=False)

    tr_p = tmp_path / "train.csv"
    cal_p = tmp_path / "cal.csv"
    tst_p = tmp_path / "test.csv"
    write_split(tr_p, "tr")
    write_split(cal_p, "cal")
    write_split(tst_p, "tst")

    rc = claim_cli.main([
        "audit",
        "--train-csv", str(tr_p),
        "--cal-csv", str(cal_p),
        "--test-csv", str(tst_p),
        "--score-col", "score",
        "--json",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["in_domain_confirmed"] is False
    assert out["claim"] is False
    assert str(out["scope_status"]).startswith("REJECTED")
    assert out["acc_cal_clean"] == pytest.approx(0.0)
    assert out["acc_test_clean"] == pytest.approx(0.0)
