"""Stage 3 tests (T1-T16) for the Option A hardened v2.7.0 sanitizer module (`src/claim_v270.py`).

Frozen v2.6.2 (`src/claim_core.py`, `src/claim_fast.py`, `src/claim_cli.py`)
remains completely untouched.

Original Tests (T1-T11, preserved verbatim):
  - T1 real edge, no length effect: sanitized win share within 0.02 of raw.
  - T2 pure verbosity, one side longer: sanitized share within 0.02 of 0.50.
  - T3 real edge plus verbosity: within 0.02 of the no-verbosity value.
  - T4 pairwise raw ties: every tie stays missing (NaN residual and keep=False).
  - T5 score always opposite to the label: audit rejects (frozen v2.6.2 CLI
       unchanged AND v2.7.0 sanitizer diagnostic + evaluate_hypotheses gate).
  - T6 (B2) pairwise raw ties excluded from slope fit (50% length-independent ties,
       pure verbosity): sanitized share within 0.02 of 0.50.
  - T7 (B3) finite-train guard: fit rejects n_fit < 1000 by default (unless
       allow_small_train=True), records slope_se, and holds pure-verbosity false
       rejects <= 0.03 in the leverage-permitted regime (mu=10, sd=5, train=2000, test=500).
  - T8 (B4) nonlinear length diagnostic: flags f(wd) = sign(wd)*log1p(|wd|)
       (p < 0.01, rms_z >= 0.05) and does not flag linear 0.5*wd.
  - T9 (review #1) sign-valued (-1/+1) scores refused by default (certifiable=False
       with allow_discrete=True; transform refuses unless allow_uncertifiable=True).
  - T10 (review #2) high-leverage finite train (mean_wd=30, sd=5, train=1000) and
       eval-shift leverage (fit mu=0 -> transform mu=30) refused by default.
  - T11 (review #3) biased curved effects (log sd 1/3/5, tanh(wd/3) sd 1/3,
       sign(wd) step sd 1) refused by default; under allow_nonlinear=True they
       are marked certifiable=False and default transform refuses.

Option A Red-Team Hardening Tests (T12-T16):
  - T12 (discrete/ordinal/lattice guard): refuses Poisson count-diff (Skellam),
        5-point Likert diff, 3-level {-1,0,+1}, and binary + 1 jittered point.
  - T13 (heavy-tail / outlier scale guard): refuses 1% N(0,50^2) outlier
        contamination (both linear and log1p) and severe tail heteroskedasticity
        via resid_sd / mad_sd > MAX_TAIL_SCALE_RATIO (1.50).
  - T14 (Code Bug 8): constant non-zero confounder (words_diff == 10.0) fails
        closed in fit() and does not steal the intercept in diagnostic mode;
        constant zero confounder in train fails closed if eval has non-zero values.
  - T15 (Code Bug 9): transform() rejects boolean feature series with TypeError.
  - T16 (ridge shrinkage bias): ridge_alpha > 0 fails closed in fit() unless
        allow_ridge=True, and remains certifiable=False.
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


def _make_unequal_lengths(rng: np.random.Generator, n: int, loc: float = 10.0) -> np.ndarray:
    """One side (A) systematically longer than the other (B)."""
    return rng.normal(loc=loc, scale=5.0, size=n)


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
    assert san.params_["score"].certifiable is True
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
    assert san.params_["score"].certifiable is True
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
    assert san.params_["score"].certifiable is True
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
    assert leaked == 0, f"T4 failed: {leaked}/{int(tie_mask.sum())} raw tie(s) leaked into non_tie"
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

    # 1. Frozen v2.6.2 CLI label comparison stays unchanged and rejects.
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

    # 2. v2.7.0 diagnostic path (score is binary {-1,+1}) + v2.6.2 gate also rejects.
    san = TextLengthSanitizerV270(("words_diff",)).fit(
        tr_df, feature_cols=("score",), allow_discrete=True
    )
    cal_res = san.transform(cal_df, clip=False, allow_uncertifiable=True)["score"].to_numpy(dtype=float)
    tst_res = san.transform(tst_df, clip=False, allow_uncertifiable=True)["score"].to_numpy(dtype=float)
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
    assert p.certifiable is True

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
    w_sm = _make_unequal_lengths(rng, 200)
    small_tr = pd.DataFrame({
        "words_diff": w_sm,
        "score": 0.5 * w_sm + rng.normal(0.0, 1.0, 200),
    })
    with pytest.raises(ValueError, match="n_fit"):
        TextLengthSanitizerV270(("words_diff",)).fit(small_tr, feature_cols=("score",))

    san_small = TextLengthSanitizerV270(("words_diff",)).fit(
        small_tr, feature_cols=("score",), allow_small_train=True
    )
    ps = san_small.params_["score"]
    assert ps.small_train_warning is True
    assert ps.certifiable is False
    assert ps.slope_se_vec[0] > 0.0

    reps = 200
    rej = 0
    for _ in range(reps):
        w1 = _make_unequal_lengths(rng, 2000, loc=10.0)
        w2 = _make_unequal_lengths(rng, 500, loc=10.0)
        s1 = 0.5 * w1 + rng.normal(0.0, 1.0, 2000)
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
    assert pl.certifiable is True
    assert pl.nonlin_rms_z < 0.05

    wd_nl = _make_unequal_lengths(rng, N_PER_SPLIT)
    sc_nl = np.sign(wd_nl) * np.log1p(np.abs(wd_nl)) + rng.normal(0.0, 1.0, size=N_PER_SPLIT)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        san_nl = TextLengthSanitizerV270(("words_diff",)).fit(
            pd.DataFrame({"words_diff": wd_nl, "score": sc_nl}),
            feature_cols=("score",),
            allow_nonlinear=True,
        )
    pn = san_nl.params_["score"]
    assert pn.linear_assumption_flagged is True
    assert pn.certifiable is False
    assert pn.nonlin_rms_z >= 0.05
    assert pn.nonlin_p_value < 0.01
    assert any("nonlinear" in str(w.message).lower() for w in caught)


def test_t9_sign_valued_score_refused():
    from claim_v270 import TextLengthSanitizerV270

    for beta in (0.05, 0.1, 0.2):
        rng = np.random.default_rng(SEED + 9 + int(beta * 100))
        wd = _make_unequal_lengths(rng, N_PER_SPLIT, loc=10.0)
        sc = np.sign(beta * wd + rng.normal(0.0, 1.0, size=N_PER_SPLIT))
        df = pd.DataFrame({"words_diff": wd, "score": sc})

        with pytest.raises(ValueError, match="discrete|binary|sign"):
            TextLengthSanitizerV270(("words_diff",)).fit(df, feature_cols=("score",))

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            san_diag = TextLengthSanitizerV270(("words_diff",)).fit(
                df, feature_cols=("score",), allow_discrete=True, allow_nonlinear=True
            )
        assert san_diag.params_["score"].discrete_score_warning is True
        assert san_diag.params_["score"].certifiable is False
        with pytest.raises(ValueError, match="certifiable"):
            san_diag.transform(df)


def test_t10_high_leverage_mean_wd_30_and_eval_shift_refused():
    from claim_v270 import TextLengthSanitizerV270

    rng = np.random.default_rng(SEED + 10)
    w30 = _make_unequal_lengths(rng, 1000, loc=30.0)
    s30 = 0.5 * w30 + rng.normal(0.0, 1.0, size=1000)
    df30 = pd.DataFrame({"words_diff": w30, "score": s30})
    with pytest.raises(ValueError, match="leverage"):
        TextLengthSanitizerV270(("words_diff",)).fit(df30, feature_cols=("score",))

    w0 = _make_unequal_lengths(rng, 1000, loc=0.0)
    s0 = 0.5 * w0 + rng.normal(0.0, 1.0, size=1000)
    san0 = TextLengthSanitizerV270(("words_diff",)).fit(
        pd.DataFrame({"words_diff": w0, "score": s0}), feature_cols=("score",)
    )
    assert san0.params_["score"].certifiable is True
    with pytest.raises(ValueError, match="leverage"):
        san0.transform(df30)


def test_t11_nonlinear_biased_cases_flagged_and_refused():
    from claim_v270 import TextLengthSanitizerV270

    cases = [
        ("log_sd1", lambda w: np.sign(w) * np.log1p(np.abs(w)), 1.0),
        ("log_sd3", lambda w: np.sign(w) * np.log1p(np.abs(w)), 3.0),
        ("log_sd5", lambda w: np.sign(w) * np.log1p(np.abs(w)), 5.0),
        ("tanh_sd1", lambda w: np.tanh(w / 3.0), 1.0),
        ("tanh_sd3", lambda w: np.tanh(w / 3.0), 3.0),
        ("step_sd1", np.sign, 1.0),
    ]
    for idx, (label, fn, noise) in enumerate(cases):
        rng = np.random.default_rng(SEED + 100 + idx)
        wd = _make_unequal_lengths(rng, N_PER_SPLIT, loc=10.0)
        sc = fn(wd) + noise * rng.normal(0.0, 1.0, size=N_PER_SPLIT)
        df = pd.DataFrame({"words_diff": wd, "score": sc})

        with pytest.raises(ValueError, match="nonlinear"):
            TextLengthSanitizerV270(("words_diff",)).fit(df, feature_cols=("score",))

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            san_nl = TextLengthSanitizerV270(("words_diff",)).fit(
                df, feature_cols=("score",), allow_nonlinear=True
            )
        p = san_nl.params_["score"]
        assert p.linear_assumption_flagged is True, f"{label} was not flagged"
        assert p.certifiable is False, f"{label} stayed certifiable"
        with pytest.raises(ValueError, match="certifiable"):
            san_nl.transform(df)


def test_t12_discrete_poisson_likert_3level_and_jitter_refused():
    from claim_v270 import TextLengthSanitizerV270

    rng = np.random.default_rng(SEED + 12)
    # 1. Poisson count-diff (Skellam)
    len_b = np.maximum(10.0, rng.normal(50.0, 15.0, 4000))
    wd_p = rng.normal(15.0, 8.0, 4000)
    len_a = np.maximum(10.0, len_b + wd_p)
    df_pois = pd.DataFrame({
        "words_diff": len_a - len_b,
        "score": (rng.poisson(0.05 * len_a) - rng.poisson(0.05 * len_b)).astype(float),
    })
    with pytest.raises(ValueError, match="discrete|lattice|ordinal"):
        TextLengthSanitizerV270(("words_diff",)).fit(df_pois, feature_cols=("score",))

    # 2. 5-point Likert diff
    wd_l = rng.normal(10.0, 5.0, 4000)
    lb = rng.normal(50.0, 10.0, 4000)
    sa = np.clip(np.round(3.0 + 0.08 * (lb + wd_l - 50.0) + rng.normal(0, 1.0, 4000)), 1, 5)
    sb = np.clip(np.round(3.0 + 0.08 * (lb - 50.0) + rng.normal(0, 1.0, 4000)), 1, 5)
    df_lik = pd.DataFrame({"words_diff": wd_l, "score": (sa - sb).astype(float)})
    with pytest.raises(ValueError, match="discrete|ordinal"):
        TextLengthSanitizerV270(("words_diff",)).fit(df_lik, feature_cols=("score",))

    # 3. 3-level {-1, 0, +1} with drop_raw_ties=False
    wd_3 = rng.normal(10.0, 5.0, 2000)
    lat = 0.08 * wd_3 + rng.normal(0, 1.0, 2000)
    sc_3 = np.where(lat > 0.4, 1.0, np.where(lat < -0.4, -1.0, 0.0))
    with pytest.raises(ValueError, match="discrete|ordinal"):
        TextLengthSanitizerV270(("words_diff",)).fit(
            pd.DataFrame({"words_diff": wd_3, "score": sc_3}),
            feature_cols=("score",),
            drop_raw_ties=False,
        )

    # 4. Binary {-1, +1} + 1 jittered outlier point
    sc_jit = np.sign(0.10 * wd_3 + rng.normal(0, 1.0, 2000))
    sc_jit[0] = 1.0001
    with pytest.raises(ValueError, match="discrete|ordinal"):
        TextLengthSanitizerV270(("words_diff",)).fit(
            pd.DataFrame({"words_diff": wd_3, "score": sc_jit}),
            feature_cols=("score",),
        )


def test_t13_heavy_tail_outliers_and_tail_heteroskedasticity_refused():
    from claim_v270 import TextLengthSanitizerV270

    rng = np.random.default_rng(SEED + 13)
    wd = rng.normal(10.0, 5.0, 2000)
    eps = rng.normal(0.0, 1.0, 2000)
    m = rng.random(2000) < 0.01
    eps[m] = rng.normal(0.0, 50.0, int(m.sum()))
    df_out = pd.DataFrame({"words_diff": wd, "score": 0.5 * wd + eps})
    with pytest.raises(ValueError, match="heavy-tail|outlier"):
        TextLengthSanitizerV270(("words_diff",)).fit(df_out, feature_cols=("score",))

    sig = np.where(np.abs(wd - 10.0) > 7.5, 8.0, 1.0)
    df_het = pd.DataFrame({"words_diff": wd, "score": 0.5 * wd + rng.normal(0.0, sig)})
    with pytest.raises(ValueError, match="heavy-tail|outlier"):
        TextLengthSanitizerV270(("words_diff",)).fit(df_het, feature_cols=("score",))


def test_t14_constant_confounder_guard():
    from claim_v270 import TextLengthSanitizerV270

    rng = np.random.default_rng(SEED + 14)
    sc = 0.4 + rng.normal(0.0, 1.0, 2000)
    df_c10 = pd.DataFrame({"words_diff": np.full(2000, 10.0), "score": sc})

    # Constant non-zero confounder is unidentifiable -> refused by default
    with pytest.raises(ValueError, match="constant non-zero confounder|unidentifiable"):
        TextLengthSanitizerV270(("words_diff",)).fit(df_c10, feature_cols=("score",))

    # Diagnostic mode keeps slope=0.0 so the real edge is never erased
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        san_d = TextLengthSanitizerV270(("words_diff",)).fit(
            df_c10, feature_cols=("score",), allow_small_train=True
        )
    assert san_d.params_["score"].slope_vec == [0.0]
    assert san_d.params_["score"].certifiable is False
    res_d = san_d.transform(df_c10, allow_uncertifiable=True)["score"].to_numpy()
    assert abs(float(np.mean(res_d > 0.0)) - float(np.mean(sc > 0.0))) < 1e-12

    # Constant zero confounder passes fit, but eval with non-zero confounder is refused
    df_c0 = pd.DataFrame({"words_diff": np.zeros(2000), "score": sc})
    san_0 = TextLengthSanitizerV270(("words_diff",)).fit(df_c0, feature_cols=("score",))
    assert san_0.params_["score"].certifiable is True
    with pytest.raises(ValueError, match="constant in train|unidentifiable"):
        san_0.transform(df_c10)


def test_t15_boolean_score_rejected_in_transform():
    from claim_v270 import TextLengthSanitizerV270

    rng = np.random.default_rng(SEED + 15)
    tr = pd.DataFrame({"words_diff": rng.normal(0.0, 5.0, 2000), "score": rng.normal(0.0, 1.0, 2000)})
    san = TextLengthSanitizerV270(("words_diff",)).fit(tr, feature_cols=("score",))
    te_bool = pd.DataFrame({"words_diff": rng.normal(0.0, 5.0, 100), "score": rng.random(100) > 0.5})
    with pytest.raises(TypeError, match="non-boolean numeric"):
        san.transform(te_bool)


def test_t16_ridge_alpha_positive_refused_for_certification():
    from claim_v270 import TextLengthSanitizerV270

    rng = np.random.default_rng(SEED + 16)
    wd = rng.normal(10.0, 5.0, 2000)
    df = pd.DataFrame({"words_diff": wd, "score": 0.5 * wd + rng.normal(0.0, 1.0, 2000)})
    with pytest.raises(ValueError, match="ridge_alpha"):
        TextLengthSanitizerV270(("words_diff",), ridge_alpha=1500.0).fit(df, feature_cols=("score",))

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        san_r = TextLengthSanitizerV270(("words_diff",), ridge_alpha=1500.0).fit(
            df, feature_cols=("score",), allow_ridge=True
        )
    assert san_r.params_["score"].ridge_warning is True
    assert san_r.params_["score"].certifiable is False
    with pytest.raises(ValueError, match="certifiable"):
        san_r.transform(df)


def test_t17_complex_dtype_rejected_in_fit_and_transform():
    """Complex128 must be rejected instead of silently dropping imaginary parts."""
    from claim_v270 import TextLengthSanitizerV270

    rng = np.random.default_rng(17)
    n = 1200
    wd = rng.normal(0.0, 40.0, n)
    sc = 0.01 * wd + rng.normal(0.0, 0.5, n)

    df_complex_sc = pd.DataFrame({"words_diff": wd, "score": sc + 1j * 5.0})
    with pytest.raises(TypeError, match="non-boolean numeric"):
        TextLengthSanitizerV270(("words_diff",)).fit(df_complex_sc, feature_cols=("score",))

    df_complex_c = pd.DataFrame({"words_diff": wd + 1j * 2.0, "score": sc})
    with pytest.raises(TypeError, match="non-boolean numeric"):
        TextLengthSanitizerV270(("words_diff",)).fit(df_complex_c, feature_cols=("score",))

    df_ok = pd.DataFrame({"words_diff": wd, "score": sc})
    san = TextLengthSanitizerV270(("words_diff",)).fit(df_ok, feature_cols=("score",))
    with pytest.raises(TypeError, match="non-boolean numeric"):
        san.transform(df_complex_sc.iloc[:20])


def test_t18_binarize_pairwise_v270_returns_minus_one_for_dropped_ties():
    """Dropped ties (non_tie=False) must return sentinel -1 so unmasked callers fail closed."""
    from claim_v270 import binarize_pairwise_v270

    raw = np.array([0.0, 1.0, -1.0, np.nan, 0.5])
    san = np.array([0.2, 0.3, -0.4, 0.1, np.nan])
    first = np.array([True, True, False, True, False])
    wins, non_tie = binarize_pairwise_v270(raw, san, first)

    assert non_tie.tolist() == [False, True, True, False, False]
    assert wins.tolist() == [-1, 1, 1, -1, -1]
    assert wins[non_tie].tolist() == [1, 1]
    with pytest.raises(ValueError):
        C._validate_binary_wins(wins, len(wins), "h_unmasked", "test")


def test_t19_validation_ledger_v270_canonical_ids_and_strict_from_dict():
    """Fix #6: int 1 and float 1.0 must collide; malformed from_dict must fail closed."""
    from claim_v270 import ValidationLedgerV270

    led = ValidationLedgerV270("t19")
    with pytest.raises(ValueError, match="overlapping"):
        led.verify_and_lock_splits(cal_ids=[1, 2, 3], test_ids=[1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="overlapping"):
        led.verify_and_lock_splits(cal_ids=["1.0", "2"], test_ids=[1, 99])

    for bad in [{}, {"ledger_id": "x"}, {"ledger_id": "x", "evaluated_eval_id_hashes": ["not-a-hash"], "seen_train_id_hashes": []}]:
        with pytest.raises(ValueError):
            ValidationLedgerV270.from_dict(bad)

    led_ok = ValidationLedgerV270("t19-ok")
    led_ok.verify_and_lock_splits(cal_ids=[10, 11], test_ids=[12, 13])
    restored = ValidationLedgerV270.from_dict(led_ok.to_dict())
    with pytest.raises(RuntimeError, match="fishing"):
        restored.verify_and_lock_splits(cal_ids=[10.0, 20], test_ids=[21, 22])


def test_t20_evaluate_hypotheses_v270_ood_effective_threshold():
    """Fix #1: OOD leakage/selection guards must use thr - ni_margin (0.50), not thr (0.55)."""
    from claim_v270 import ValidationLedgerV270, evaluate_hypotheses_v270

    cal_w = np.array([1] * 80 + [0] * 20)
    test_w = np.array([1] * 80 + [0] * 20)

    # Selection flip crossing 0.50 (0.49 -> 0.5213)
    ood_w1 = np.array([1] * 49 + [0] * 51)
    ood_f1 = np.zeros(100, dtype=bool)
    ood_f1[94:100] = True
    r1 = evaluate_hypotheses_v270(
        {"H1": cal_w}, {"H1": test_w},
        [f"c{i}" for i in range(100)], [f"t{i}" for i in range(100)],
        ood_wins={"H1": ood_w1}, ood_ids=[f"o{i}" for i in range(100)],
        ood_leakage_flag=ood_f1, ledger=ValidationLedgerV270("t20-sel"),
    ).iloc[0]
    assert bool(r1["selection_bias_blocked"]) is True
    assert r1["scope_status"].startswith("REJECTED_OOD_SELECTION_BIAS")

    # Leakage drop crossing 0.50 (0.54 -> 0.425, drop = 0.115 > 0.05)
    ood_w2 = np.array([1] * 54 + [0] * 46)
    ood_f2 = np.zeros(100, dtype=bool)
    ood_f2[:20] = True
    r2 = evaluate_hypotheses_v270(
        {"H1": cal_w}, {"H1": test_w},
        [f"c{i}" for i in range(100)], [f"t{i}" for i in range(100)],
        ood_wins={"H1": ood_w2}, ood_ids=[f"o{i}" for i in range(100)],
        ood_leakage_flag=ood_f2, ledger=ValidationLedgerV270("t20-leak"),
    ).iloc[0]
    assert bool(r2["leakage_blocked"]) is True
    assert r2["scope_status"] == "REJECTED_OOD_LEAKAGE"


def test_t21_evaluate_hypotheses_v270_one_sided_ood_drop_and_metadata():
    """Fixes #3, #4, #7: better OOD is not blocked by default; frozen_parameters tracks all options; gaps logged."""
    from claim_v270 import ValidationLedgerV270, evaluate_hypotheses_v270

    cal_w = np.array([1] * 70 + [0] * 30)
    test_w = np.array([1] * 70 + [0] * 30)
    ood_better = np.array([1] * 85 + [0] * 15)

    r_one = evaluate_hypotheses_v270(
        {"H1": cal_w}, {"H1": test_w},
        [f"c{i}" for i in range(100)], [f"t{i}" for i in range(100)],
        ood_wins={"H1": ood_better}, ood_ids=[f"o{i}" for i in range(100)],
        ledger=ValidationLedgerV270("t21-one"),
    ).iloc[0]
    assert bool(r_one["cross_domain_confirmed"]) is True
    assert r_one["scope_status"] == "CONFIRMED_CROSS_DOMAIN"
    assert r_one["ood_drop"] == pytest.approx(-0.15)
    assert bool(r_one["frozen_parameters"]) is True
    assert r_one["test_selection_gap"] == 0.0
    assert r_one["ood_selection_gap"] == 0.0

    r_two = evaluate_hypotheses_v270(
        {"H1": cal_w}, {"H1": test_w},
        [f"c{i}" for i in range(100)], [f"t{i}" for i in range(100)],
        ood_wins={"H1": ood_better}, ood_ids=[f"o{i}" for i in range(100)],
        ledger=ValidationLedgerV270("t21-two"),
        two_sided_ood_shift=True,
    ).iloc[0]
    assert bool(r_two["ood_blocked"]) is True
    assert "SHIFT" in r_two["scope_status"]
    assert bool(r_two["frozen_parameters"]) is False

    r_no_ood = evaluate_hypotheses_v270(
        {"H1": cal_w}, {"H1": test_w},
        [f"c{i}" for i in range(100)], [f"t{i}" for i in range(100)],
        ledger=ValidationLedgerV270("t21-noood"),
        require_ood=False,
    ).iloc[0]
    assert r_no_ood["scope_status"] == "IN_DOMAIN_ONLY"
    assert bool(r_no_ood["frozen_parameters"]) is False


def test_t22_validation_ledger_reload_preserves_train_ids():
    """Critical regression: from_dict must restore _seen_train_ids, not a misspelled attribute."""
    from claim_v270 import ValidationLedgerV270

    led = ValidationLedgerV270("t22")
    led.verify_and_lock_splits(
        cal_ids=["c1", "c2"], test_ids=["t1", "t2"], train_ids=["tr1", "tr2"]
    )
    restored = ValidationLedgerV270.from_dict(led.to_dict())
    with pytest.raises(RuntimeError, match="TRAIN"):
        restored.verify_and_lock_splits(cal_ids=["tr1", "c3"], test_ids=["t3", "t4"])
    with pytest.raises(RuntimeError, match="TRAIN"):
        restored.verify_and_lock_splits(cal_ids=["c3", "c4"], test_ids=["tr2", "t4"])


def test_t23_binarize_strict_bool_and_tol_zero_drops_ties():
    """High regressions: reject non-bool first_is_a; tol=0 must still drop exact raw ties."""
    from claim_v270 import TextLengthSanitizerV270, binarize_pairwise_v270

    for bad_first in (["False"], [None], [np.nan], [1]):
        with pytest.raises(TypeError, match="boolean"):
            binarize_pairwise_v270([1.0], [1.0], bad_first)

    wins, non_tie = binarize_pairwise_v270([0.0, 1.0], [0.5, 0.0], [True, True], tol=0.0)
    assert non_tie.tolist() == [False, False]
    assert wins.tolist() == [-1, -1]

    rng = np.random.default_rng(23)
    wd = rng.normal(0.0, 5.0, 1500)
    sc = 0.2 * wd + rng.normal(0.0, 1.0, 1500)
    sc[:50] = 0.0
    df = pd.DataFrame({"words_diff": wd, "score": sc})
    san = TextLengthSanitizerV270(("words_diff",), tie_tol=0.0).fit(df, feature_cols=("score",))
    assert san.params_["score"].n_ties_dropped == 50
    res = san.transform(df.iloc[:60])["score"].to_numpy()
    assert np.isnan(res[:50]).all()


def test_t24_canonicalize_id_exact_and_no_long_string_collision():
    """Medium regressions: bytes/zero-padded/sci notation collide; >2^53 strings stay distinct."""
    from claim_v270 import ValidationLedgerV270, _canonicalize_id_v270

    assert _canonicalize_id_v270(b"3") == "3"
    assert _canonicalize_id_v270("003") == "3"
    assert _canonicalize_id_v270("3e0") == "3"
    assert _canonicalize_id_v270("-0.0") == "0"

    id1 = "100000000000000000001.0"
    id2 = "100000000000000000002.0"
    assert _canonicalize_id_v270(id1) == "100000000000000000001"
    assert _canonicalize_id_v270(id2) == "100000000000000000002"
    assert _canonicalize_id_v270(id1) != _canonicalize_id_v270(id2)

    led = ValidationLedgerV270("t24")
    led.verify_and_lock_splits(cal_ids=[id1, b"3"], test_ids=[id2, "4"])
    for alias in (3, "003", "3e0", b"3"):
        with pytest.raises(RuntimeError, match="fishing"):
            led.check_splits(cal_ids=[alias, "99"], test_ids=["100", "101"])


def test_t25_lattice_guard_threshold_stays_099():
    """Verify INT_LATTICE_FRAC remains at 0.99 (un-tuned) and still catches 0.5% jitter."""
    from claim_v270 import INT_LATTICE_FRAC, TextLengthSanitizerV270

    assert INT_LATTICE_FRAC == 0.99
    rng = np.random.default_rng(42)
    lb = np.maximum(10.0, rng.normal(50.0, 15.0, 2000))
    wd = rng.normal(0.0, 8.0, 2000)
    la = np.maximum(10.0, lb + wd)
    sc = (rng.poisson(0.05 * la) - rng.poisson(0.05 * lb)).astype(float)
    jit = rng.random(2000) < 0.005
    sc[jit] += rng.normal(0.0, 0.01, int(jit.sum()))
    with pytest.raises(ValueError, match="discrete|lattice"):
        TextLengthSanitizerV270(("words_diff",)).fit(
            pd.DataFrame({"words_diff": la - lb, "score": sc}), feature_cols=("score",)
        )


def test_t26_exact_ood_drop_010_not_rejected_by_float_rounding():
    """Medium regression: 0.73 - 0.63 = 0.10000000000000009 must pass ood_max_shift=0.10."""
    from claim_v270 import ValidationLedgerV270, evaluate_hypotheses_v270

    cal_w = np.array([1] * 73 + [0] * 27)
    test_w = np.array([1] * 73 + [0] * 27)
    ood_w = np.array([1] * 63 + [0] * 37)
    r = evaluate_hypotheses_v270(
        {"H1": cal_w}, {"H1": test_w},
        [f"c{i}" for i in range(100)], [f"t{i}" for i in range(100)],
        ood_wins={"H1": ood_w}, ood_ids=[f"o{i}" for i in range(100)],
        ledger=ValidationLedgerV270("t26"),
    ).iloc[0]
    assert bool(r["ood_blocked"]) is False
    assert r["scope_status"] == "CONFIRMED_CROSS_DOMAIN"


def test_t27_option_a_opt_in_skew_and_shift_guards():
    """Option A: skew & shift refusals are opt-in; shifted eval still marks non-certifiable."""
    from claim_v270 import TextLengthSanitizerV270

    rng = np.random.default_rng(27)
    wd = rng.normal(0.0, 10.0, 2000)
    eps_skew = -(rng.exponential(1.0, 2000) - 1.0)
    df_skew = pd.DataFrame({"words_diff": wd, "score": 0.2 * wd + eps_skew})

    # Default (win-share null): records skewed_resid_warning=True without refusing.
    san_default = TextLengthSanitizerV270(("words_diff",)).fit(df_skew, feature_cols=("score",))
    assert san_default.params_["score"].skewed_resid_warning is True
    assert san_default.params_["score"].certifiable is True

    # Opt-in strict refusal: reject_skewed=True raises ValueError.
    with pytest.raises(ValueError, match="symmetry|skew"):
        TextLengthSanitizerV270(("words_diff",)).fit(
            df_skew, feature_cols=("score",), reject_skewed=True
        )

    # Small unflagged curve (0.00015 keeps train nonlin_rms_z < 0.05) + shifted eval (mean=10 keeps eval_bias_z < 0.05).
    wd_tr = rng.normal(0.0, 10.0, 2000)
    sc_tr = 0.02 * wd_tr + 0.00015 * (wd_tr ** 2) + rng.normal(0.0, 1.0, 2000)
    san_c = TextLengthSanitizerV270(("words_diff",)).fit(
        pd.DataFrame({"words_diff": wd_tr, "score": sc_tr}), feature_cols=("score",)
    )
    wd_te = rng.normal(10.0, 10.0, 1000)
    sc_te = 0.02 * wd_te + 0.00015 * (wd_te ** 2) + rng.normal(0.0, 1.0, 1000)
    df_te = pd.DataFrame({"words_diff": wd_te, "score": sc_te})

    # Default (Option A safeguard): returns output with warning AND records last_transform_certifiable_=False.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_df = san_c.transform(df_te)
    assert len(out_df) == 1000
    assert san_c.last_transform_certifiable_["score"] is False
    assert any("eval_confounder_shift" in str(w.message) for w in caught)

    # Opt-in strict refusal: reject_eval_shift=True raises ValueError.
    with pytest.raises(ValueError, match="confounder-shift"):
        san_c.transform(df_te, reject_eval_shift=True)


def test_t28_cal_screen_passed_replaces_claim_column():
    """Rename claim -> cal_screen_passed and remove claim so callers fail loudly."""
    from claim_v270 import ValidationLedgerV270, evaluate_hypotheses_v270

    cal_pass = np.array([1] * 80 + [0] * 20)
    test_fail = np.array([1] * 50 + [0] * 50)
    test_pass = np.array([1] * 80 + [0] * 20)
    ood_fail = np.array([1] * 40 + [0] * 60)

    df_test_fail = evaluate_hypotheses_v270(
        {"H1": cal_pass}, {"H1": test_fail},
        [f"c{i}" for i in range(100)], [f"t{i}" for i in range(100)],
        ood_wins={"H1": test_pass}, ood_ids=[f"o{i}" for i in range(100)],
        ledger=ValidationLedgerV270("t28-testfail"),
    )
    assert "claim" not in df_test_fail.columns
    assert "cal_screen_passed" in df_test_fail.columns
    r1 = df_test_fail.iloc[0]
    assert bool(r1["cal_screen_passed"]) is True
    assert bool(r1["in_domain_confirmed"]) is False
    assert bool(r1["cross_domain_confirmed"]) is False
    assert r1["scope_status"].startswith("REJECTED_TEST_STAT")

    df_ood_fail = evaluate_hypotheses_v270(
        {"H1": cal_pass}, {"H1": test_pass},
        [f"c{i}" for i in range(100)], [f"t{i}" for i in range(100)],
        ood_wins={"H1": ood_fail}, ood_ids=[f"o{i}" for i in range(100)],
        ledger=ValidationLedgerV270("t28-oodfail"),
    )
    r2 = df_ood_fail.iloc[0]
    assert bool(r2["cal_screen_passed"]) is True
    assert bool(r2["in_domain_confirmed"]) is True
    assert bool(r2["cross_domain_confirmed"]) is False
    assert r2["scope_status"].startswith("REJECTED_OOD")
