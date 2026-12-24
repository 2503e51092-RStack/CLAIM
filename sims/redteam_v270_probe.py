#!/usr/bin/env python3
"""Red-team adversarial probe suite for `src/claim_v270.py` (commit d8532ac).

Run inside `g:\CLAIM-v2-paper` (with `src/` on PYTHONPATH or editable install):
    python redteam_v270_probe.py

Tests 9 mathematical, statistical, and code-level attack vectors under pure
verbosity null (H0: p <= 0.55, one-sided exact binomial alpha=0.05) and
prints an execution-driven Trust Card table.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy.stats import binom

try:
    import claim_v270 as v270
except ImportError:
    import claim_v270_local as v270

warnings.filterwarnings("ignore", category=UserWarning)


def run_null_attack(name, gen_fn, reps=100, n_train=2000, n_test=5000, seed=42, init_kw=None, fit_kw=None):
    init_kw = init_kw or {}
    fit_kw = fit_kw or {}
    rng = np.random.default_rng(seed)
    acc = ref = frej = 0
    shares = []
    for _ in range(reps):
        wd_tr, sc_tr, wd_te, sc_te = gen_fn(rng, n_train, n_test)
        tr_df = pd.DataFrame({"words_diff": wd_tr, "score": sc_tr})
        te_df = pd.DataFrame({"words_diff": wd_te, "score": sc_te})
        try:
            san = v270.TextLengthSanitizerV270(("words_diff",), **init_kw).fit(
                tr_df, feature_cols=("score",), **fit_kw
            )
            res = san.transform(te_df, clip=False)["score"].to_numpy(dtype=float)
            acc += 1
            wins, keep = v270.binarize_pairwise_v270(sc_te, res, np.ones(len(sc_te), dtype=bool))
            k = int(wins[keep].sum())
            n = int(keep.sum())
            if n > 0:
                shares.append(k / n)
                pval = float(binom.sf(k - 1, n, 0.55)) if k > 0 else 1.0
                if pval <= 0.05:
                    frej += 1
        except ValueError:
            ref += 1
    return {
        "attack": name,
        "accepted": f"{acc}/{reps}",
        "false_rej": frej,
        "fwer_cond": round(frej / acc, 4) if acc else 0.0,
        "fwer_uncond": round(frej / reps, 4),
        "mean_share": round(float(np.mean(shares)), 4) if shares else None,
        "max_share": round(float(np.max(shares)), 4) if shares else None,
    }


def main():
    rows = []

    # 1. Poisson count-difference (Skellam) - real NLP count features
    def gen_poisson(rng, n_tr, n_te, rate=0.05):
        def _one(n):
            len_b = np.maximum(10.0, rng.normal(50.0, 15.0, n))
            wd = rng.normal(15.0, 8.0, n)
            len_a = np.maximum(10.0, len_b + wd)
            return (len_a - len_b), (rng.poisson(rate * len_a) - rng.poisson(rate * len_b)).astype(float)
        return (*_one(n_tr), *_one(n_te))

    rows.append(run_null_attack("1a_poisson_count_drop_ties", gen_poisson, reps=100, n_train=4000, seed=701))
    rows.append(run_null_attack("1b_poisson_count_keep_ties", gen_poisson, reps=100, n_train=4000, seed=701, fit_kw={"drop_raw_ties": False}))

    # 2. Discrete / Ordinal Likert & Jitter bypass
    def gen_likert5(rng, n_tr, n_te, beta=0.08):
        def _one(n):
            len_b = rng.normal(50.0, 10.0, n)
            wd = rng.normal(10.0, 5.0, n)
            sa = np.clip(np.round(3.0 + beta * (len_b + wd - 50.0) + rng.normal(0, 1.0, n)), 1, 5)
            sb = np.clip(np.round(3.0 + beta * (len_b - 50.0) + rng.normal(0, 1.0, n)), 1, 5)
            return wd, (sa - sb).astype(float)
        return (*_one(n_tr), *_one(n_te))

    rows.append(run_null_attack("2a_likert5_diff", gen_likert5, reps=100, n_train=4000, seed=104))

    def gen_3level(rng, n_tr, n_te):
        def _one(n):
            wd = rng.normal(10.0, 5.0, n)
            lat = 0.08 * wd + rng.normal(0, 1.0, n)
            return wd, np.where(lat > 0.4, 1.0, np.where(lat < -0.4, -1.0, 0.0))
        return (*_one(n_tr), *_one(n_te))

    rows.append(run_null_attack("2b_3level_keep_ties", gen_3level, reps=100, n_train=2000, seed=102, fit_kw={"drop_raw_ties": False}))

    def gen_bin_jitter(rng, n_tr, n_te):
        def _one(n):
            wd = rng.normal(10.0, 5.0, n)
            sc = np.sign(0.10 * wd + rng.normal(0, 1.0, n))
            sc[0] = 1.0001
            return wd, sc
        return (*_one(n_tr), *_one(n_te))

    rows.append(run_null_attack("2c_binary_1_jitter", gen_bin_jitter, reps=100, n_train=2000, seed=103))

    # 3. 1% Outlier contamination (resid_sd cancellation + nonlinearity masking)
    def gen_lin_outliers(rng, n_tr, n_te):
        def _one(n):
            wd = rng.normal(10.0, 5.0, n)
            eps = rng.normal(0, 1.0, n)
            m = rng.random(n) < 0.01
            eps[m] = rng.normal(0, 50.0, m.sum())
            return wd, 0.5 * wd + eps
        return (*_one(n_tr), *_one(n_te))

    rows.append(run_null_attack("3a_linear_1pct_outliers", gen_lin_outliers, reps=200, n_train=2000, seed=231))

    def gen_log_outliers(rng, n_tr, n_te):
        def _one(n):
            wd = rng.normal(10.0, 5.0, n)
            eps = rng.normal(0, 1.0, n)
            m = rng.random(n) < 0.01
            eps[m] = rng.normal(0, 40.0, m.sum())
            return wd, np.sign(wd) * np.log1p(np.abs(wd)) + eps
        return (*_one(n_tr), *_one(n_te))

    rows.append(run_null_attack("3b_log1p_1pct_outliers", gen_log_outliers, reps=100, n_train=2000, seed=232))

    # 4. Heteroskedasticity & Train Clustering vs homoskedastic i.i.d. OLS SE
    def gen_hetero(rng, n_tr, n_te):
        def _one(n):
            wd = rng.normal(10.0, 5.0, n)
            sig = np.where(np.abs(wd - 10.0) > 7.5, 8.0, 1.0)
            return wd, 0.5 * wd + rng.normal(0.0, sig)
        return (*_one(n_tr), *_one(n_te))

    rows.append(run_null_attack("4a_tail_heteroskedasticity", gen_hetero, reps=200, n_train=2000, seed=302))

    def gen_clustered_tr(rng, n_tr, n_te, cs=20, rho=0.7):
        n_cl = n_tr // cs
        wd_tr = (10.0 + 5.0 * (rng.normal(0, np.sqrt(rho), n_cl)[:, None] + rng.normal(0, np.sqrt(1 - rho), (n_cl, cs)))).ravel()
        sc_tr = 0.5 * wd_tr + (rng.normal(0, np.sqrt(rho), n_cl)[:, None] + rng.normal(0, np.sqrt(1 - rho), (n_cl, cs))).ravel()
        wd_te = rng.normal(10.0, 5.0, n_te)
        sc_te = 0.5 * wd_te + rng.normal(0.0, 1.0, n_te)
        return wd_tr, sc_tr, wd_te, sc_te

    rows.append(run_null_attack("4b_clustered_train_iid_test", gen_clustered_tr, reps=200, n_train=2000, seed=303))

    # 5. NONLIN_ALPHA=0.001 power gap at n_train=2000
    def gen_log_n4(rng, n_tr, n_te):
        w1 = rng.normal(10.0, 5.0, n_tr); s1 = np.sign(w1) * np.log1p(np.abs(w1)) + 4.0 * rng.normal(0, 1, n_tr)
        w2 = rng.normal(10.0, 5.0, n_te); s2 = np.sign(w2) * np.log1p(np.abs(w2)) + 4.0 * rng.normal(0, 1, n_te)
        return w1, s1, w2, s2

    rows.append(run_null_attack("5_log1p_noise4_alpha001_gap", gen_log_n4, reps=100, n_train=2000, seed=224))

    # 6. Zero-mean skewed eval_C bypass (eval_bias_z == 0.0)
    def gen_skewed_eval(rng, n_tr, n_te):
        w1 = rng.normal(0.0, 1.0, n_tr); s1 = 0.5 * w1 + rng.normal(0, 1, n_tr)
        w2 = np.concatenate([np.full(int(0.9 * n_te), 10.0), np.full(n_te - int(0.9 * n_te), -90.0)])
        s2 = 0.5 * w2 + rng.normal(0, 1, n_te)
        return w1, s1, w2, s2

    rows.append(run_null_attack("6_zero_mean_skewed_eval_C", gen_skewed_eval, reps=200, n_train=1000, seed=501))

    # 7. Ridge shrinkage bias bypass
    def gen_lin(rng, n_tr, n_te):
        w1 = rng.normal(10.0, 5.0, n_tr); s1 = 0.5 * w1 + rng.normal(0, 1, n_tr)
        w2 = rng.normal(10.0, 5.0, n_te); s2 = 0.5 * w2 + rng.normal(0, 1, n_te)
        return w1, s1, w2, s2

    rows.append(run_null_attack("7_ridge_alpha_1500_bias", gen_lin, reps=100, n_train=2000, seed=710, init_kw={"ridge_alpha": 1500.0}))

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    # 8. Rank-1 constant non-zero confounder bug (real edge erased)
    rng = np.random.default_rng(601)
    tr_c = pd.DataFrame({"words_diff": np.full(2000, 10.0), "score": 0.4 + rng.normal(0, 1, 2000)})
    te_c = pd.DataFrame({"words_diff": np.full(2000, 10.0), "score": 0.4 + rng.normal(0, 1, 2000)})
    san_c = v270.TextLengthSanitizerV270(("words_diff",)).fit(tr_c, feature_cols=("score",))
    res_c = san_c.transform(te_c)["score"].to_numpy()
    print(f"\n[Code Bug 8] Constant words_diff=10.0: certifiable={san_c.params_['score'].certifiable}, "
          f"raw_share={np.mean(te_c['score']>0):.4f} -> san_share={np.mean(res_c>0):.4f}")

    # 9. Boolean score silently accepted in transform()
    tr_num = pd.DataFrame({"words_diff": rng.normal(0, 5, 2000), "score": rng.normal(0, 1, 2000)})
    san_b = v270.TextLengthSanitizerV270(("words_diff",)).fit(tr_num, feature_cols=("score",))
    te_bool = pd.DataFrame({"words_diff": rng.normal(0, 5, 100), "score": rng.random(100) > 0.5})
    out_b = san_b.transform(te_bool)
    print(f"[Code Bug 9] Boolean score in transform(): accepted silently (dtype={out_b['score'].dtype})")


if __name__ == "__main__":
    main()
