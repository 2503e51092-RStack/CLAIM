#!/usr/bin/env python3
"""
Confirmatory Part A simulation suite for PREREGISTRATION_V2.md (FROZEN).
Seed: 20261223 | reps: 20,000 | B: 400 (Romano-Wolf multiplier bootstrap).

Runs all 7 pre-registered regimes and writes CSV tables to work/v2_confirmatory/:
  1. r1_clean_null.csv & r1_clean_mixed.csv (m in {24, 96, 384}, N in {100, 250, 500, 1000})
  2. r2_correlated_rw.csv (m=24, N in {100, 250, 500}, rho_hyp in {0.0, 0.5, 0.7}, incl. RW)
  3. r3_length_confound.csv (pure length artifact + partial overlap, raw vs train-fitted residualized)
  4. r4_tic_leakage.csv (tic_share in {0.05, 0.15, 0.30})
  5. r5_ood_shift.csv (negative + zero + positive W4 shift +0.12)
  6. r6_clustering.csv (cluster_size in {5, 10}, ICC in {0.0, 0.11, 0.25, 0.50}, naive vs DEFF)
  7. r7_winners_curse.csv (top-3 of 24 selected on train, naive m=3 vs honest m=24)
  8. admissibility_summary.csv (one-sided Bonferroni MC rejection test at alpha_mc = 0.01 / C)
"""
from __future__ import annotations

import math
import pathlib
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.special import betaln
from scipy.stats import beta, binom, norm

SEED = 20261223
REPS = 20_000
B_RW = 400
P0 = 0.55
ALPHA = 0.05
MIN_N = 50
OOD_NI = 0.05
OOD_SHIFT = 0.10
OUT_DIR = pathlib.Path(r"d:\CLAIM-git\work\v2_confirmatory")

_pt_cache: Dict[tuple, np.ndarray] = {}
_le_cache: Dict[tuple, np.ndarray] = {}


def ptable(n: int, p0: float = P0) -> np.ndarray:
    key = (n, round(p0, 8))
    if key not in _pt_cache:
        ks = np.arange(n + 1)
        _pt_cache[key] = np.where(ks > 0, binom.sf(ks - 1, n, p0), 1.0)
    return _pt_cache[key]


def log_e_unif_table(n: int, p0: float = P0) -> np.ndarray:
    key = (n, round(p0, 8))
    if key not in _le_cache:
        ks = np.arange(n + 1, dtype=float)
        log_num = betaln(ks + 1.0, n - ks + 1.0) + beta.logsf(p0, ks + 1.0, n - ks + 1.0)
        log_den = math.log(1.0 - p0) + ks * math.log(p0) + (n - ks) * math.log(1.0 - p0)
        _le_cache[key] = log_num - log_den
    return _le_cache[key]


def holm_reject(pvals: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    reps, m = pvals.shape
    order = np.argsort(pvals, axis=1)
    sp = np.take_along_axis(pvals, order, axis=1)
    thr = alpha / (m - np.arange(m))
    fail = sp > thr
    first_fail = np.where(fail.any(axis=1), fail.argmax(axis=1), m)
    rs = np.arange(m)[None, :] < first_fail[:, None]
    out = np.zeros_like(rs)
    np.put_along_axis(out, order, rs, axis=1)
    return out


def bh_reject(pvals: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    reps, m = pvals.shape
    order = np.argsort(pvals, axis=1)
    sp = np.take_along_axis(pvals, order, axis=1)
    thr = alpha * (np.arange(1, m + 1) / m)
    ok = sp <= thr
    # largest k with p_(k) <= k*alpha/m
    max_k = np.where(ok.any(axis=1), m - 1 - ok[:, ::-1].argmax(axis=1), -1)
    rs = np.arange(m)[None, :] <= max_k[:, None]
    out = np.zeros_like(rs)
    np.put_along_axis(out, order, rs, axis=1)
    return out


def e_holm_reject(log_e: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    reps, m = log_e.shape
    order = np.argsort(-log_e, axis=1)
    sle = np.take_along_axis(log_e, order, axis=1)
    thr = np.log((m - np.arange(m)) / alpha)
    fail = sle < thr
    first_fail = np.where(fail.any(axis=1), fail.argmax(axis=1), m)
    rs = np.arange(m)[None, :] < first_fail[:, None]
    out = np.zeros_like(rs)
    np.put_along_axis(out, order, rs, axis=1)
    return out


def eval_exact_rules(kc: np.ndarray, kt: np.ndarray, N: int, m: int) -> Dict[str, np.ndarray]:
    pt_n = ptable(N, P0)
    pt_2n = ptable(2 * N, P0)
    pt_2n_50 = ptable(2 * N, 0.50)
    le_2n = log_e_unif_table(2 * N, P0)

    pc, pt = pt_n[kc], pt_n[kt]
    kp = kc + kt
    pp = pt_2n[kp]
    pp50 = pt_2n_50[kp]
    le = le_2n[kp]
    ok = N >= MIN_N
    sq_a = math.sqrt(ALPHA / m)

    out = {
        "claim_v262": ok & (pc <= ALPHA / m) & (pt <= ALPHA / m),
        "claim_sqrt_split": ok & (pc <= sq_a) & (pt <= sq_a),
        "pooled_bonf": ok & (pp <= ALPHA / m),
        "holm_pooled": ok & holm_reject(pp, ALPHA),
        "pooled_guard": ok & (pp <= ALPHA / m) & (kc / N >= P0) & (kt / N >= P0),
        "e_unif_bonf": ok & (le >= math.log(m / ALPHA)),
        "e_unif_holm": ok & e_holm_reject(le, ALPHA),
        "uncorr_050": pp50 <= ALPHA,
        "uncorr_055": pp <= ALPHA,
        "bh_pooled": ok & bh_reject(pp, ALPHA),
    }
    for nm, lvl in (("adaptive_split", ALPHA / m), ("screen_10", 0.10), ("screen_25", 0.25)):
        S = ok & (pc <= lvl)
        sz = np.maximum(S.sum(axis=1, keepdims=True), 1)
        out[nm] = S & (pt <= ALPHA / sz)
    return out


def summarize(res: Dict[str, np.ndarray], sig_mask: np.ndarray | None, meta: dict) -> List[dict]:
    reps = next(iter(res.values())).shape[0]
    null_mask = ~sig_mask if sig_mask is not None else np.ones(next(iter(res.values())).shape[1], dtype=bool)
    rows = []
    for method, rej in res.items():
        any_null = rej[:, null_mask].any(axis=1)
        k_fwer = int(any_null.sum())
        fwer = k_fwer / reps
        se = math.sqrt(max(fwer * (1.0 - fwer), 1e-12) / reps)
        pwr = float(rej[:, sig_mask].mean()) if (sig_mask is not None and sig_mask.any()) else np.nan
        # Mean FDP
        tot = rej.sum(axis=1)
        fp = rej[:, null_mask].sum(axis=1)
        fdp = float(np.where(tot > 0, fp / np.maximum(tot, 1), 0.0).mean())
        rows.append({**meta, "method": method, "reps": reps, "k_fwer": k_fwer, "FWER": fwer, "FWER_se": se, "power": pwr, "mean_FDP": fdp})
    return rows


def regime1_clean(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("[R1] Clean i.i.d. boundary grid ...")
    null_rows: List[dict] = []
    for m in (24, 96, 384):
        for N in (100, 250, 500, 1000):
            for p0_t in (0.50, 0.53, 0.54, 0.55):
                kc = rng.binomial(N, p0_t, (REPS, m))
                kt = rng.binomial(N, p0_t, (REPS, m))
                res = eval_exact_rules(kc, kt, N, m)
                null_rows.extend(summarize(res, None, dict(regime="R1_null", m=m, N=N, p_true=p0_t, n_sig=0)))

    mix_rows: List[dict] = []
    for m in (24, 96, 384):
        n_sig = 4
        sig_mask = np.arange(m) < n_sig
        for N in (100, 250, 500, 1000):
            for p_sig in (0.58, 0.60, 0.62, 0.65, 0.70):
                probs = np.array([p_sig] * n_sig + [P0] * (m - n_sig))
                kc = rng.binomial(N, probs, (REPS, m))
                kt = rng.binomial(N, probs, (REPS, m))
                res = eval_exact_rules(kc, kt, N, m)
                mix_rows.extend(summarize(res, sig_mask, dict(regime="R1_mixed", m=m, N=N, p_true=p_sig, n_sig=n_sig)))
    return pd.DataFrame(null_rows), pd.DataFrame(mix_rows)


def rw_batch_stepdown(t_obs: np.ndarray, R: np.ndarray, rng: np.random.Generator, B: int = B_RW, alpha: float = ALPHA) -> np.ndarray:
    """
    Batched Romano-Wolf Max-T stepdown over C replicates with shape:
      t_obs: (C, m), R: (C, m, m) empirical correlation matrices.
    Matches single-replicate logic identically using batched eigh.
    """
    C, m = t_obs.shape
    eigvals, eigvecs = np.linalg.eigh(R)
    eigvals = np.maximum(eigvals, 0.0)
    # sqrt_R: (C, m, m)
    sqrt_R = eigvecs * np.sqrt(eigvals)[:, None, :]
    Z = rng.standard_normal((C, B, m))
    T_star = np.einsum("cbk,cmk->cbm", Z, sqrt_R)  # (C, B, m)

    order = np.argsort(-t_obs, axis=1)  # (C, m)
    t_ord = np.take_along_axis(t_obs, order, axis=1)  # (C, m)
    # Reorder T_star columns per replicate
    idx = order[:, None, :]
    T_ord = np.take_along_axis(T_star, np.broadcast_to(idx, T_star.shape), axis=2)
    suf_max = np.maximum.accumulate(T_ord[:, :, ::-1], axis=2)[:, :, ::-1]  # (C, B, m)
    p_steps = (1.0 + (suf_max >= t_ord[:, None, :]).sum(axis=1)) / (B + 1.0)  # (C, m)
    fail = p_steps > alpha
    first_fail = np.where(fail.any(axis=1), fail.argmax(axis=1), m)
    rej_ord = np.arange(m)[None, :] < first_fail[:, None]
    rej = np.zeros_like(rej_ord)
    np.put_along_axis(rej, order, rej_ord, axis=1)
    return rej


def rw_screen_single_vec(t_obs: np.ndarray, R: np.ndarray, S_mask: np.ndarray, rng: np.random.Generator, B: int = B_RW, alpha: float = ALPHA) -> np.ndarray:
    """Romano-Wolf on per-replicate survivor mask S_mask (C, m) using test-split R."""
    C, m = t_obs.shape
    out = np.zeros((C, m), dtype=bool)
    z_crit = float(norm.ppf(1.0 - alpha))
    for i in range(C):
        s = S_mask[i]
        k = int(s.sum())
        if k == 0:
            continue
        if k == 1:
            idx = int(np.argmax(s))
            if t_obs[i, idx] >= z_crit:
                out[i, idx] = True
            continue
        ti = t_obs[i, s]
        Ri = R[i][np.ix_(s, s)]
        ev, evec = np.linalg.eigh(Ri)
        ev = np.maximum(ev, 0.0)
        sr = evec * np.sqrt(ev)[None, :]
        Ts = rng.standard_normal((B, k)) @ sr.T
        ord_ = np.argsort(-ti)
        T_ord = Ts[:, ord_]
        sm = np.maximum.accumulate(T_ord[:, ::-1], axis=1)[:, ::-1]
        rej_s = np.zeros(k, dtype=bool)
        for r in range(k):
            if (1.0 + np.sum(sm[:, r] >= ti[ord_[r]])) / (B + 1.0) <= alpha:
                rej_s[ord_[r]] = True
            else:
                break
        out[i, s] = rej_s
    return out


def corr_from_binary_batch(W: np.ndarray) -> np.ndarray:
    """W: (C, n, m) float32/64 -> R: (C, m, m) empirical corr matrices."""
    mean = W.mean(axis=1, keepdims=True)
    Xc = W - mean
    n = W.shape[1]
    cov = np.einsum("cni,cnj->cij", Xc, Xc) / n
    var = np.diagonal(cov, axis1=1, axis2=2)
    sd = np.sqrt(np.maximum(var, 0.0))
    safe_sd = np.where(sd > 1e-12, sd, 1.0)
    denom = safe_sd[:, :, None] * safe_sd[:, None, :]
    valid = (sd > 1e-12)[:, :, None] & (sd > 1e-12)[:, None, :]
    R = np.where(valid, cov / denom, 0.0)
    idx = np.arange(W.shape[2])
    R[:, idx, idx] = 1.0
    return R


def regime2_correlated_rw(rng: np.random.Generator) -> pd.DataFrame:
    print("[R2] Correlated hypotheses + batched Romano-Wolf (reps=20000, B=400) ...")
    m = 24
    chunk = 500
    rows: List[dict] = []
    configs = []
    for rho in (0.0, 0.5, 0.7):
        for N in (100, 250, 500):
            configs.append((rho, N, 0, P0))
            for p_sig in (0.60, 0.65):
                configs.append((rho, N, 4, p_sig))

    for rho, N, n_sig, p_sig in configs:
        probs = np.array([p_sig] * n_sig + [P0] * (m - n_sig))
        thresh = norm.ppf(probs)
        sig_mask = np.arange(m) < n_sig if n_sig > 0 else None
        pt_n = ptable(N, P0)

        se_p = math.sqrt(P0 * (1.0 - P0) / (2 * N))
        se_t = math.sqrt(P0 * (1.0 - P0) / N)

        kc_all = np.empty((REPS, m), dtype=int)
        kt_all = np.empty((REPS, m), dtype=int)
        rw_p_all = np.zeros((REPS, m), dtype=bool)
        rw_s_all = np.zeros((REPS, m), dtype=bool)

        for start in range(0, REPS, chunk):
            c = min(chunk, REPS - start)
            if rho <= 0.0:
                Wc = (rng.standard_normal((c, N, m)) < thresh[None, None, :]).astype(np.float32)
                Wt = (rng.standard_normal((c, N, m)) < thresh[None, None, :]).astype(np.float32)
            else:
                sr, s1r = math.sqrt(rho), math.sqrt(1.0 - rho)
                zc = sr * rng.standard_normal((c, N, 1)) + s1r * rng.standard_normal((c, N, m))
                zt = sr * rng.standard_normal((c, N, 1)) + s1r * rng.standard_normal((c, N, m))
                Wc = (zc < thresh[None, None, :]).astype(np.float32)
                Wt = (zt < thresh[None, None, :]).astype(np.float32)

            kc = Wc.sum(axis=1).astype(int)
            kt = Wt.sum(axis=1).astype(int)
            kc_all[start:start + c] = kc
            kt_all[start:start + c] = kt

            Wp = np.concatenate([Wc, Wt], axis=1)
            Rp = corr_from_binary_batch(Wp).astype(np.float64)
            tp = ((kc + kt) / (2 * N) - P0) / se_p
            rw_p_all[start:start + c] = rw_batch_stepdown(tp, Rp, rng, B=B_RW, alpha=ALPHA)

            S = pt_n[kc] <= 0.10
            if S.any():
                Rt = corr_from_binary_batch(Wt).astype(np.float64)
                tt = (kt / N - P0) / se_t
                rw_s_all[start:start + c] = rw_screen_single_vec(tt, Rt, S, rng, B=B_RW, alpha=ALPHA)

        res = eval_exact_rules(kc_all, kt_all, N, m)
        res["rw_pooled"] = rw_p_all
        res["rw_screen"] = rw_s_all
        rows.extend(summarize(res, sig_mask, dict(regime="R2_corr", m=m, N=N, rho_hyp=rho, n_sig=n_sig, p_true=p_sig)))
        print(f"  done rho={rho} N={N} n_sig={n_sig} p_sig={p_sig}")
    return pd.DataFrame(rows)


def regime3_length_confound(rng: np.random.Generator) -> pd.DataFrame:
    """Train-fitted linear length residualization (matching claim_core.TextLengthSanitizer logic)."""
    print("[R3] Length confounding (pure artifact + partial overlap) ...")
    N, m = 250, 24
    rows = []
    # Single hypothesis per replicate family check + family-wise m=24 (1 target + 23 nulls? Keep all m=24 same type to mirror D1)
    for scen, beta_l, beta_y in [
        ("pure_length_artifact", 0.65, 0.0),
        ("real_signal_plus_length", 0.50, 0.65),
        ("real_signal_orthogonal", 0.0, 0.65),
    ]:
        # Vectorized linear slope fit on train (N_tr=200) per replicate
        N_tr = 200
        # Generate (REPS, N_tr), (REPS, N), (REPS, N) length diffs & signal
        L_tr = rng.standard_normal((REPS, N_tr))
        L_c = rng.standard_normal((REPS, N))
        L_t = rng.standard_normal((REPS, N))
        y_tr = rng.integers(0, 2, (REPS, N_tr)) * 2 - 1  # {-1, +1}
        y_c = rng.integers(0, 2, (REPS, N)) * 2 - 1
        y_t = rng.integers(0, 2, (REPS, N)) * 2 - 1

        # Signed length confound: L aligns with y by beta_l
        wd_tr = L_tr + beta_l * y_tr
        wd_c = L_c + beta_l * y_c
        wd_t = L_t + beta_l * y_t

        def make_scores(y, wd, eps):
            # Continuous score oriented so score > 0 predicts y=+1
            return beta_y * y + 0.8 * wd + eps

        s_tr = make_scores(y_tr, wd_tr, rng.standard_normal((REPS, N_tr)))
        s_c = make_scores(y_c, wd_c, rng.standard_normal((REPS, N)))
        s_t = make_scores(y_t, wd_t, rng.standard_normal((REPS, N)))

        # Fit ridge linear slope of s_tr on centered wd_tr (alpha=1.0, matching claim_core)
        wd_tr_mean = wd_tr.mean(axis=1, keepdims=True)
        zc_tr = wd_tr - wd_tr_mean
        slope = (zc_tr * (s_tr - s_tr.mean(axis=1, keepdims=True))).sum(axis=1, keepdims=True) / ((zc_tr ** 2).sum(axis=1, keepdims=True) + 1.0)
        sr_c = s_c - (wd_c - wd_tr_mean) * slope
        sr_t = s_t - (wd_t - wd_tr_mean) * slope

        # Pairwise win = (score * y > 0)
        kc_raw = ((s_c * y_c) > 0).sum(axis=1)
        kt_raw = ((s_t * y_t) > 0).sum(axis=1)
        kc_san = ((sr_c * y_c) > 0).sum(axis=1)
        kt_san = ((sr_t * y_t) > 0).sum(axis=1)

        pt_n = ptable(N, P0)
        pt_2n = ptable(2 * N, P0)
        le_2n = log_e_unif_table(2 * N, P0)
        sq_a = math.sqrt(ALPHA / m)
        for tag, kc, kt in (("raw", kc_raw, kt_raw), ("sanitized", kc_san, kt_san)):
            pc, pt = pt_n[kc], pt_n[kt]
            kp = kc + kt
            pp = pt_2n[kp]
            le = le_2n[kp]
            for nm, mask in [
                ("claim_v262", (pc <= ALPHA / m) & (pt <= ALPHA / m)),
                ("claim_sqrt_split", (pc <= sq_a) & (pt <= sq_a)),
                ("pooled_bonf", pp <= ALPHA / m),
                ("pooled_guard", (pp <= ALPHA / m) & (kc / N >= P0) & (kt / N >= P0)),
                ("e_unif_bonf", le >= math.log(m / ALPHA)),
            ]:
                rows.append(dict(
                    regime="R3_length", scenario=scen, variant=tag, method=nm,
                    mean_cal_acc=float((kc / N).mean()),
                    pass_rate=float(mask.mean()),
                    is_false=(beta_y == 0.0),
                ))
    return pd.DataFrame(rows)


def regime4_tic_leakage(rng: np.random.Generator) -> pd.DataFrame:
    print("[R4] Prompt-tic leakage (5%, 15%, 30%) ...")
    N, m = 250, 24
    pt_2n = ptable(2 * N, P0)
    le_2n = log_e_unif_table(2 * N, P0)
    sq_a = math.sqrt(ALPHA / m)
    rows = []
    for share in (0.05, 0.15, 0.30):
        n_tic = int(round(N * share))
        n_cln = N - n_tic
        pt_nc = ptable(n_cln, P0)
        pt_2nc = ptable(2 * n_cln, P0)
        le_2nc = log_e_unif_table(2 * n_cln, P0)

        kc_c = rng.binomial(n_cln, 0.50, (REPS, m))
        kt_c = rng.binomial(n_cln, 0.50, (REPS, m))
        kc_f = rng.binomial(n_tic, 0.95, (REPS, m))
        kt_f = rng.binomial(n_tic, 0.95, (REPS, m))
        kc_r, kt_r = kc_c + kc_f, kt_c + kt_f

        for tag, kc, kt, nn, pn, p2, l2 in [
            ("no_filter", kc_r, kt_r, N, ptable(N, P0), pt_2n, le_2n),
            ("tic_filter", kc_c, kt_c, n_cln, pt_nc, pt_2nc, le_2nc),
        ]:
            pc, pt = pn[kc], pn[kt]
            kp = kc + kt
            pp = p2[kp]
            le = l2[kp]
            res = {
                "claim_v262": (pc <= ALPHA / m) & (pt <= ALPHA / m),
                "claim_sqrt_split": (pc <= sq_a) & (pt <= sq_a),
                "pooled_bonf": pp <= ALPHA / m,
                "holm_pooled": holm_reject(pp, ALPHA),
                "pooled_guard": (pp <= ALPHA / m) & (kc / nn >= P0) & (kt / nn >= P0),
                "e_unif_holm": e_holm_reject(le, ALPHA),
            }
            for nm, mat in res.items():
                fwer = float(mat.any(axis=1).mean())
                rows.append(dict(regime="R4_tic", tic_share=share, variant=tag, method=nm, n_clean=nn, mean_raw_acc=float((kc_r / N).mean()), FWER=fwer))
    return pd.DataFrame(rows)


def regime5_ood_shift(rng: np.random.Generator) -> pd.DataFrame:
    print("[R5] OOD shift (negative + zero + positive W4 +0.12) ...")
    N, m = 250, 24
    pt_n = ptable(N, P0)
    pt_ood = ptable(N, P0 - OOD_NI)
    sq_a = math.sqrt(ALPHA / m)
    rows = []
    for label, p_id, p_ood in [
        ("neg_drop (0.65->0.45)", 0.65, 0.45),
        ("neg_drop (0.65->0.50)", 0.65, 0.50),
        ("borderline (0.65->0.55)", 0.65, 0.55),
        ("no_shift (0.65->0.65)", 0.65, 0.65),
        ("pos_W4 (0.65->0.77)", 0.65, 0.77),
        ("pos_W4 (0.70->0.82)", 0.70, 0.82),
    ]:
        kc = rng.binomial(N, p_id, (REPS, m))
        kt = rng.binomial(N, p_id, (REPS, m))
        ko = rng.binomial(N, p_ood, (REPS, m))
        pc, pt, po = pt_n[kc], pt_n[kt], pt_ood[ko]
        sh = np.abs(kc / N - ko / N) <= OOD_SHIFT
        in_v = (pc <= ALPHA / m) & (pt <= ALPHA / m)
        in_s = (pc <= sq_a) & (pt <= sq_a)
        ood_ok = po <= ALPHA / m
        for nm, mat in [
            ("claim_v262_2sided", in_v & ood_ok & sh),
            ("claim_v262_ni_only", in_v & ood_ok),
            ("claim_sqrt_2sided", in_s & ood_ok & sh),
            ("claim_sqrt_ni_only", in_s & ood_ok),
        ]:
            rows.append(dict(regime="R5_ood", scenario=label, p_id=p_id, p_ood=p_ood, method=nm, pass_rate=float(mat.mean())))
    return pd.DataFrame(rows)


def regime6_clustering(rng: np.random.Generator) -> pd.DataFrame:
    """Clustered binary boundary nulls (p=0.55) anchored to SHP ICC=0.1108."""
    print("[R6] Clustered / dependent pairs (ICC in {0.0, 0.11, 0.25, 0.50}) ...")
    N, m = 250, 24
    thr = float(norm.ppf(P0))
    rows = []
    for cs in (5, 10):
        n_cl = N // cs
        for icc in (0.0, 0.11, 0.25, 0.50):
            # Latent Gaussian copula within each cluster (exact latent correlation = rho_lat)
            # Match binary ICC closely via shared cluster factor + independent item noise
            # Using exact binary Beta-Binomial? Simpler & exact-marginal: Gaussian copula per cluster (calibrate latent corr numerically for binary ICC)
            sr, s1r = math.sqrt(icc), math.sqrt(1.0 - icc)
            def draw_split() -> np.ndarray:
                if icc <= 0.0:
                    return rng.binomial(N, P0, (REPS, m))
                # (REPS, n_cl, m) cluster effect + (REPS, n_cl, cs, m) item noise
                u_cl = rng.standard_normal((REPS, n_cl, 1, m))
                u_it = rng.standard_normal((REPS, n_cl, cs, m))
                return ((sr * u_cl + s1r * u_it) < thr).sum(axis=(1, 2))
            # Chunk to keep RAM low
            kc = np.empty((REPS, m), dtype=int)
            kt = np.empty((REPS, m), dtype=int)
            chunk = 1000
            for st in range(0, REPS, chunk):
                c = min(chunk, REPS - st)
                if icc <= 0.0:
                    kc[st:st + c] = rng.binomial(N, P0, (c, m))
                    kt[st:st + c] = rng.binomial(N, P0, (c, m))
                else:
                    uc = rng.standard_normal((c, n_cl, 1, m))
                    ui = rng.standard_normal((c, n_cl, cs, m))
                    kc[st:st + c] = ((sr * uc + s1r * ui) < thr).sum(axis=(1, 2))
                    uc = rng.standard_normal((c, n_cl, 1, m))
                    ui = rng.standard_normal((c, n_cl, cs, m))
                    kt[st:st + c] = ((sr * uc + s1r * ui) < thr).sum(axis=(1, 2))
            # Empirical binary ICC estimate from kc/cs (quick check)
            p_cl = rng.standard_normal((2000, n_cl, 1)) * sr + rng.standard_normal((2000, n_cl, cs)) * s1r
            b_cl = (p_cl < thr).astype(float)
            emp_cov = np.mean((b_cl[:, :, 0] - P0) * (b_cl[:, :, 1] - P0))
            bin_icc = float(emp_cov / (P0 * (1.0 - P0)))

            # 1) Unadjusted naive i.i.d. rules
            res = eval_exact_rules(kc, kt, N, m)
            keep = ["claim_v262", "claim_sqrt_split", "pooled_bonf", "holm_pooled", "pooled_guard", "e_unif_holm"]
            for nm in keep:
                fwer = float(res[nm].any(axis=1).mean())
                rows.append(dict(regime="R6_cluster", cluster_size=cs, latent_rho=icc, realized_bin_icc=bin_icc, adjustment="naive_iid", method=nm, FWER=fwer))

            # 2) DEFF-deflated exact binomial (k_eff = round(k / deff), n_eff = round(N / deff))
            deff = 1.0 + (cs - 1) * max(bin_icc, 0.0)
            n_eff = max(int(round(N / deff)), 1)
            kc_e = np.clip(np.rint(kc / deff).astype(int), 0, n_eff)
            kt_e = np.clip(np.rint(kt / deff).astype(int), 0, n_eff)
            pt_ne = ptable(n_eff, P0)
            pt_2ne = ptable(2 * n_eff, P0)
            le_2ne = log_e_unif_table(2 * n_eff, P0)
            sq_a = math.sqrt(ALPHA / m)
            res_e = {
                "claim_v262": (pt_ne[kc_e] <= ALPHA / m) & (pt_ne[kt_e] <= ALPHA / m),
                "claim_sqrt_split": (pt_ne[kc_e] <= sq_a) & (pt_ne[kt_e] <= sq_a),
                "pooled_bonf": pt_2ne[kc_e + kt_e] <= ALPHA / m,
                "holm_pooled": holm_reject(pt_2ne[kc_e + kt_e], ALPHA),
                "pooled_guard": (pt_2ne[kc_e + kt_e] <= ALPHA / m) & (kc_e / n_eff >= P0) & (kt_e / n_eff >= P0),
                "e_unif_holm": e_holm_reject(le_2ne[kc_e + kt_e], ALPHA),
            }
            for nm, mat in res_e.items():
                rows.append(dict(regime="R6_cluster", cluster_size=cs, latent_rho=icc, realized_bin_icc=bin_icc, adjustment=f"deff_n{n_eff}", method=nm, FWER=float(mat.any(axis=1).mean())))
    return pd.DataFrame(rows)


def regime7_winners_curse(rng: np.random.Generator) -> pd.DataFrame:
    print("[R7] Top-3 winner's curse (train-selected from m=24 nulls) ...")
    N_tr, N, m, top_k = 200, 250, 24, 3
    ktr = rng.binomial(N_tr, P0, (REPS, m))
    kc = rng.binomial(N, P0, (REPS, m))
    kt = rng.binomial(N, P0, (REPS, m))
    top_idx = np.argsort(-ktr, axis=1)[:, :top_k]
    kc_s = np.take_along_axis(kc, top_idx, axis=1)
    kt_s = np.take_along_axis(kt, top_idx, axis=1)
    rows = []
    for label, m_used in (("naive_m3", top_k), ("honest_m24", m)):
        pt_n = ptable(N, P0)
        pt_2n = ptable(2 * N, P0)
        le_2n = log_e_unif_table(2 * N, P0)
        pc, pt = pt_n[kc_s], pt_n[kt_s]
        pp = pt_2n[kc_s + kt_s]
        le = le_2n[kc_s + kt_s]
        sq_a = math.sqrt(ALPHA / m_used)
        # Apply m_used directly for Bonferroni/e-Bonf/Holm-style checks
        res = {
            "claim_v262": (pc <= ALPHA / m_used) & (pt <= ALPHA / m_used),
            "claim_sqrt_split": (pc <= sq_a) & (pt <= sq_a),
            "pooled_bonf": pp <= ALPHA / m_used,
            "pooled_guard": (pp <= ALPHA / m_used) & (kc_s / N >= P0) & (kt_s / N >= P0),
            "e_unif_bonf": le >= math.log(m_used / ALPHA),
        }
        for nm, mat in res.items():
            rows.append(dict(regime="R7_winners_curse", adjustment=label, method=nm, FWER=float(mat.any(axis=1).mean())))
    return pd.DataFrame(rows)


def compute_admissibility(r1_null: pd.DataFrame, r2: pd.DataFrame) -> pd.DataFrame:
    """One-sided Bonferroni-corrected exact binomial test of H0: FWER <= 0.05 across all null cells."""
    c_r1 = r1_null.copy()
    c_r1["cell"] = c_r1.apply(lambda r: f"R1_m{r.m}_N{r.N}_p{r.p_true}", axis=1)
    c_r2 = r2[r2.n_sig == 0].copy()
    c_r2["cell"] = c_r2.apply(lambda r: f"R2_rho{r.rho_hyp}_N{r.N}", axis=1)
    both = pd.concat([c_r1[["method", "cell", "k_fwer", "reps", "FWER"]], c_r2[["method", "cell", "k_fwer", "reps", "FWER"]]], ignore_index=True)

    rows = []
    for method, g in both.groupby("method"):
        C = len(g)
        alpha_mc = 0.01 / C
        pvals = np.array([binom.sf(int(k) - 1, int(r), 0.05) if k > 0 else 1.0 for k, r in zip(g["k_fwer"], g["reps"])])
        disq = int((pvals <= alpha_mc).sum())
        max_fwer = float(g["FWER"].max())
        worst_cell = str(g.loc[g["FWER"].idxmax(), "cell"])
        rows.append(dict(
            method=method,
            n_null_cells=C,
            alpha_mc=alpha_mc,
            max_FWER=max_fwer,
            worst_cell=worst_cell,
            min_mc_pval=float(pvals.min()),
            n_cells_rejected=disq,
            admissible=(disq == 0),
        ))
    return pd.DataFrame(rows).sort_values(["admissible", "max_FWER"], ascending=[False, True])


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    r1_null, r1_mix = regime1_clean(rng)
    r1_null.to_csv(OUT_DIR / "r1_clean_null.csv", index=False)
    r1_mix.to_csv(OUT_DIR / "r1_clean_mixed.csv", index=False)

    r2 = regime2_correlated_rw(rng)
    r2.to_csv(OUT_DIR / "r2_correlated_rw.csv", index=False)

    r3 = regime3_length_confound(rng)
    r3.to_csv(OUT_DIR / "r3_length_confound.csv", index=False)

    r4 = regime4_tic_leakage(rng)
    r4.to_csv(OUT_DIR / "r4_tic_leakage.csv", index=False)

    r5 = regime5_ood_shift(rng)
    r5.to_csv(OUT_DIR / "r5_ood_shift.csv", index=False)

    r6 = regime6_clustering(rng)
    r6.to_csv(OUT_DIR / "r6_clustering.csv", index=False)

    r7 = regime7_winners_curse(rng)
    r7.to_csv(OUT_DIR / "r7_winners_curse.csv", index=False)

    adm = compute_admissibility(r1_null, r2)
    adm.to_csv(OUT_DIR / "admissibility_summary.csv", index=False)

    print("\n=== ADMISSIBILITY (one-sided Bonf MC test, alpha_mc=0.01/C) ===")
    print(adm.to_string(index=False))
    print(f"\nALL DONE in {time.time() - t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
