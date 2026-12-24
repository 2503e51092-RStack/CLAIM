"""Stage 3 pre-implementation tests (T1-T8) for the new v2.7.0 sanitizer module.

Targets `src/claim_v270.py` (`TextLengthSanitizerV270`, `binarize_pairwise_v270`)
directly so frozen v2.6.2 (`src/claim_core.py`, `src/claim_fast.py`, and
`src/claim_cli.py`) stays untouched:
  - T1 real edge, no length effect: sanitized win share within 0.02 of raw.
  - T2 pure verbosity, one side longer: sanitized share within 0.02 of 0.50.
  - T3 real edge plus verbosity: within 0.02 of the no-verbosity value.
  - T4 pairwise raw ties: every tie stays missing (both NaN residual and keep=False).
  - T5 score always opposite to the label: audit rejects (v2.6.2 CLI unchanged
       AND v2.7.0 sanitizer + v2.6.2 evaluate_hypotheses gate).
  - T6 (B2) pairwise raw ties excluded from slope fit (50% length-independent ties,
       pure verbosity): sanitized share within 0.02 of 0.50 (keeping ties gives ~0.941).
  - T7 (B3) finite-train guard: fit rejects n_fit < 1000 by default (unless
       allow_small_train=True), records slope_se, and holds pure-verbosity false
       rejects <= 0.03 at train=1000, test=500.
  - T8 (B4) nonlinear length diagnostic: flags f(wd) = sign(wd)*log1p(|wd|)
       (delta_r2 >> 0.005, p < 0.01) and does not flag linear 0.5*wd.

Assumptions (disclosed explicitly):
  1. Linear length effect on `score` (T8 flags departures from linearity).
  2. Length (`words_diff`) is not a proxy for true quality.
  3. Excluding raw ties from the slope fit (T6) assumes ties are independent of length.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

import claim_cli
import claim_core as C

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
    sc_tr = 0.5 * wd_tr + rng.normal(0.0, 1.0, size=N_PER_SPLIT)
    sc_te = 0.5 * wd_te + rng.normal(0.0, 1.0, size=N_PER_SPLIT)
    first_is_a = np.ones(N_PER_SPLIT, dtype=bool)

    raw_win_share = float(np.mean(sc_te > 0.0))
    assert raw_win_share > 0.90

    train_df = pd.DataFrame({"words_diff": wd_tr, "score": sc_tr})
    test_df = pd.DataFrame({"words_diff": wd_te, "score": sc_te})

    san = TextLengthSanitizerV270(("words_diff",)).fit(train_df, feature_cols=("score",))
    res = san.transform(test_df, clip=False)["score"].to_numpy(dtype=float)

    wins, keep = binarize_pairwise_v270(sc_te, res, first_is_a, tol=TIE_TOL)
    assert keep.sum() == N_PER_SPLIT
    san_win_share = float(np.mean(wins[keep]))
    assert abs(san_win_share - 0.50) <= TOL, (
        f"T2 failed: raw={raw_win_share:.4f}, sanitized={san_win_share:.4f}, target=0.5000"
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
    raw_win_share = float(np.mean(sc_te > 0.0))
    assert raw_win_share > 0.95

    train_df = pd.DataFrame({"words_diff": wd_tr, "score": sc_tr})
    test_df = pd.DataFrame({"words_diff": wd_te, "score": sc_te})

    san = TextLengthSanitizerV270(("words_diff",)).fit(train_df, feature_cols=("score",))
    res = san.transform(test_df, clip=False)["score"].to_numpy(dtype=float)

    wins, keep = binarize_pairwise_v270(sc_te, res, first_is_a, tol=TIE_TOL)
    assert keep.sum() == N_PER_SPLIT
    san_win_share = float(np.mean(wins[keep]))
    assert abs(san_win_share - no_verb_share) <= TOL, (
        f"T3 failed: raw={raw_win_share:.4f}, sanitized={san_win_share:.4f}, no_verb={no_verb_share:.4f}"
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
    sc_te[0] = 5e-13
    sc_te[1] = -5e-13
    sc_te[2] = np.nan
    tie_mask[:3] = True
    first_is_a = np.ones(N_PER_SPLIT, dtype=bool)

    train_df = pd.DataFrame({"words_diff": wd_tr, "score": sc_tr})
    test_df = pd.DataFrame({"words_diff": wd_te, "score": sc_te})

    san = TextLengthSanitizerV270(("words_diff",)).fit(train_df, feature_cols=("score",))
    res = san.transform(test_df, clip=False, preserve_raw_ties=True)["score"].to_numpy(dtype=float)

    assert np.isnan(res[tie_mask]).all(), "T4 failed: raw ties were not kept NaN in transform output"
    wins, keep = binarize_pairwise_v270(sc_te, res, first_is_a, tol=TIE_TOL)
    leaked = int(keep[tie_mask].sum())
    assert leaked == 0, (
        f"T4 failed: {leaked}/{int(tie_mask.sum())} raw tie(s) leaked into non_tie"
    )
    assert int(keep[~tie_mask].sum()) > 0
    assert wins.shape == (N_PER_SPLIT,)


def test_t5_score_opposite_to_label_audit_rejects(tmp_path, capsys):
    from claim_v270 import TextLengthSanitizerV270, binarize_pairwise_v270

    rng = np.random.default_rng(SEED + 5)

    def make_split_df(prefix: str) -> pd.DataFrame:
        is_a = rng.random(N_PER_SPLIT) < 0.5
        return pd.DataFrame({
            "id": [f"{prefix}_{i}" for i in range(N_PER_SPLIT)],
            "output_a": "alpha beta gamma",
            "output_b": "delta epsilon zeta",
            "winner": np.where(is_a, "A", "B"),
            "score": np.where(is_a, -1.0, 1.0),
            "words_diff": 0.0,
        })

    tr_df, cal_df, tst_df = make_split_df("tr"), make_split_df("cal"), make_split_df("tst")
    tr_p, cal_p, tst_p = tmp_path / "train.csv", tmp_path / "cal.csv", tmp_path / "test.csv"
    cols = ["id", "output_a", "output_b", "winner", "score"]
    tr_df[cols].to_csv(tr_p, index=False)
    cal_df[cols].to_csv(cal_p, index=False)
    tst_df[cols].to_csv(tst_p, index=False)

    # 1. Frozen CLI label comparison stays unchanged and rejects.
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

    # 2. v2.7.0 sanitizer + frozen v2.6.2 evaluate_hypotheses also rejects.
    san = TextLengthSanitizerV270(("words_diff",)).fit(tr_df, feature_cols=("score",))
    cal_res = san.transform(cal_df, clip=False)["score"].to_numpy(dtype=float)
    tst_res = san.transform(tst_df, clip=False)["score"].to_numpy(dtype=float)
    cw, ck = binarize_pairwise_v270(cal_df["score"].to_numpy(), cal_res, (cal_df["winner"] == "A").to_numpy())
    tw, tk = binarize_pairwise_v270(tst_df["score"].to_numpy(), tst_res, (tst_df["winner"] == "A").to_numpy())
    ledger = C.ValidationLedger()
    gate = C.evaluate_hypotheses(
        cal_wins={"h_opp": cw[ck].tolist()},
        test_wins={"h_opp": tw[tk].tolist()},
        cal_ids=cal_df.loc[ck, "id"].tolist(),
        test_ids=tst_df.loc[tk, "id"].tolist(),
        train_ids=tr_df["id"].tolist(),
        ledger=ledger,
        require_ood=False,
    ).iloc[0]
    assert bool(gate["in_domain_confirmed"]) is False
    assert float(gate["acc_cal_clean"]) == pytest.approx(0.0)
    assert float(gate["acc_test_clean"]) == pytest.approx(0.0)


def test_t6_pairwise_ties_excluded_from_slope_fit():
    from claim_v270 import TextLengthSanitizerV270, binarize_pairwise_v270

    rng = np.random.default_rng(SEED + 6)
    wd_tr = _make_unequal_lengths(rng, N_PER_SPLIT)
    wd_te = _make_unequal_lengths(rng, N_PER_SPLIT)
    sc_tr = 0.5 * wd_tr + rng.normal(0.0, 1.0, size=N_PER_SPLIT)
    sc_te = 0.5 * wd_te + rng.normal(0.0, 1.0, size=N_PER_SPLIT)
    tie_tr = rng.random(N_PER_SPLIT) < 0.50
    tie_te = rng.random(N_PER_SPLIT) < 0.50
    sc_tr[tie_tr] = 0.0
    sc_te[tie_te] = 0.0
    first_is_a = np.ones(N_PER_SPLIT, dtype=bool)

    train_df = pd.DataFrame({"words_diff": wd_tr, "score": sc_tr})
    test_df = pd.DataFrame({"words_diff": wd_te, "score": sc_te})

    san = TextLengthSanitizerV270(("words_diff",)).fit(
        train_df, feature_cols=("score",), drop_raw_ties=True
    )
    p = san.params_["score"]
    assert p.n_ties_dropped == int(tie_tr.sum())
    assert p.n_fit == N_PER_SPLIT - int(tie_tr.sum())

    res = san.transform(test_df, clip=False, preserve_raw_ties=True)["score"].to_numpy(dtype=float)
    wins, keep = binarize_pairwise_v270(sc_te, res, first_is_a, tol=TIE_TOL)
    assert not keep[tie_te].any()
    san_win_share = float(np.mean(wins[keep]))
    assert abs(san_win_share - 0.50) <= TOL, (
        f"T6 failed (B2): sanitized={san_win_share:.4f}, expected within {TOL} of 0.50"
    )


def test_t7_minimum_train_size_guard_and_finite_train_control():
    from claim_v270 import MIN_FIT_N, TextLengthSanitizerV270, binarize_pairwise_v270

    assert MIN_FIT_N == 1000
    rng = np.random.default_rng(SEED + 7)
    small_tr = pd.DataFrame({
        "words_diff": _make_unequal_lengths(rng, 200),
        "score": 0.5 * rng.normal(10.0, 5.0, 200),
    })
    with pytest.raises(ValueError, match="n_fit"):
        TextLengthSanitizerV270(("words_diff",)).fit(small_tr, feature_cols=("score",))

    # Explicit opt-in records slope_se and small_train_warning.
    san_small = TextLengthSanitizerV270(("words_diff",)).fit(
        small_tr, feature_cols=("score",), allow_small_train=True
    )
    ps = san_small.params_["score"]
    assert ps.small_train_warning is True
    assert ps.slope_se_vec[0] > 0.0

    # At train=1000, test=500 pure verbosity (H0: p <= 0.55, one-sided alpha=0.05),
    # rejection rate stays low (well below train=100's 15.2% and train=200's 8.2%).
    reps = 200
    rej = 0
    for _ in range(reps):
        w1 = _make_unequal_lengths(rng, 1000)
        w2 = _make_unequal_lengths(rng, 500)
        s1 = 0.5 * w1 + rng.normal(0.0, 1.0, 1000)
        s2 = 0.5 * w2 + rng.normal(0.0, 1.0, 500)
        san = TextLengthSanitizerV270(("words_diff",)).fit(
            pd.DataFrame({"words_diff": w1, "score": s1}), feature_cols=("score",)
        )
        res = san.transform(pd.DataFrame({"words_diff": w2, "score": s2}), clip=False)["score"].to_numpy()
        wins, keep = binarize_pairwise_v270(s2, res, np.ones(500, dtype=bool))
        k = int(wins[keep].sum())
        n = int(keep.sum())
        pval = float(binom.sf(k - 1, n, 0.55)) if k > 0 else 1.0
        if pval <= 0.05:
            rej += 1
    assert rej / reps <= 0.03, f"T7 failed (B3): false reject rate {rej}/{reps} > 0.03"


def test_t8_nonlinear_length_diagnostic():
    from claim_v270 import TextLengthSanitizerV270

    rng = np.random.default_rng(SEED + 8)
    wd_lin = _make_unequal_lengths(rng, N_PER_SPLIT)
    sc_lin = 0.5 * wd_lin + rng.normal(0.0, 1.0, size=N_PER_SPLIT)
    san_lin = TextLengthSanitizerV270(("words_diff",)).fit(
        pd.DataFrame({"words_diff": wd_lin, "score": sc_lin}), feature_cols=("score",)
    )
    pl = san_lin.params_["score"]
    assert pl.linear_assumption_flagged is False
    assert pl.nonlin_delta_r2 < 0.005

    wd_nl = _make_unequal_lengths(rng, N_PER_SPLIT)
    sc_nl = np.sign(wd_nl) * np.log1p(np.abs(wd_nl)) + rng.normal(0.0, 1.0, size=N_PER_SPLIT)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        san_nl = TextLengthSanitizerV270(("words_diff",)).fit(
            pd.DataFrame({"words_diff": wd_nl, "score": sc_nl}), feature_cols=("score",)
        )
    pn = san_nl.params_["score"]
    assert pn.linear_assumption_flagged is True
    assert pn.nonlin_delta_r2 >= 0.005
    assert pn.nonlin_p_value < 0.01
    assert any("nonlinear" in str(w.message).lower() for w in caught)
