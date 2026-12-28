#!/usr/bin/env python3
"""
EXPLORATORY / SYNTHETIC-ONLY directional pilot for PREREGISTRATION_V2.md.
Does NOT touch any real dataset or LLM holdout. Uses a distinct pilot seed (20261299).

Compares candidate certification rules head-to-head near p0 = 0.55:
  - claim_v262       : exact binom at alpha/m on cal & test (in-domain)
  - claim_sqrt_split : exact binom at sqrt(alpha/m) on cal & test (in-domain)
  - pooled_bonf      : exact binom at alpha/m on pooled 2N
  - holm_pooled      : exact binom Holm stepdown on pooled 2N
  - pooled_guard     : pooled_bonf AND cal_acc >= 0.55 AND test_acc >= 0.55
  - adaptive_split   : cal exact at alpha/m, test survivors at alpha/|S|
  - screen_10        : cal exact at 0.10, test survivors at alpha/|S|
  - rw_pooled        : Romano-Wolf Max-T stepdown on pooled 2N (Gaussian multiplier)
  - rw_screen        : cal exact at 0.10, Romano-Wolf Max-T on test survivors
  - e_unif_bonf      : uniform-mixture LR e-value over (0.55, 1), threshold m/alpha
  - e_unif_holm      : uniform-mixture LR e-value over (0.55, 1), e-Holm stepdown

Plus a W4 positive-OOD-shift check (+0.12 higher OOD win rate):
  - claim_v262_ood, claim_v262_ni, claim_sqrt_ood, claim_sqrt_ni
"""
from __future__ import annotations

import math
import time
import numpy as np
import pandas as pd
from scipy.special import betaln
from scipy.stats import beta, binom, norm

P0 = 0.55
ALPHA = 0.05
MIN_N = 50
OOD_NI = 0.05
OOD_SHIFT = 0.10


def exact_p_table(n: int, p0: float = P0) -> np.ndarray:
    ks = np.arange(n + 1)
    return np.where(ks > 0, binom.sf(ks - 1, n, p0), 1.0)


def log_e_unif_table(n: int, p0: float = P0) -> np.ndarray:
    """Exact log e-value for uniform mixture over q in (p0, 1), zero underflow."""
    ks = np.arange(n + 1, dtype=float)
    log_num = betaln(ks + 1.0, n - ks + 1.0) + beta.logsf(p0, ks + 1.0, n - ks + 1.0)
    log_den = math.log(1.0 - p0) + ks * math.log(p0) + (n - ks) * math.log(1.0 - p0)
    return log_num - log_den


def holm_reject(pvals: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Exact stepdown Holm on shape (reps, m)."""
    reps, m = pvals.shape
    order = np.argsort(pvals, axis=1)
    sorted_p = np.take_along_axis(pvals, order, axis=1)
    thresh = alpha / (m - np.arange(m))
    fail = sorted_p > thresh
    first_fail = np.where(fail.any(axis=1), fail.argmax(axis=1), m)
    rej_sorted = np.arange(m)[None, :] < first_fail[:, None]
    rej = np.zeros_like(rej_sorted)
    np.put_along_axis(rej, order, rej_sorted, axis=1)
    return rej


def e_holm_reject(log_e: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Direct e-Holm stepdown: reject descending e_(j) while e_(j) >= (m-j+1)/alpha."""
    reps, m = log_e.shape
    order = np.argsort(-log_e, axis=1)
    sorted_le = np.take_along_axis(log_e, order, axis=1)
    thresh = np.log((m - np.arange(m)) / alpha)
    fail = sorted_le < thresh
    first_fail = np.where(fail.any(axis=1), fail.argmax(axis=1), m)
    rej_sorted = np.arange(m)[None, :] < first_fail[:, None]
    rej = np.zeros_like(rej_sorted)
    np.put_along_axis(rej, order, rej_sorted, axis=1)
    return rej


def corr_matrix_from_wins(W: np.ndarray) -> np.ndarray:
    """Empirical correlation matrix of binary (n, m) matrix, safe for constant columns."""
    Xc = W - W.mean(axis=0, keepdims=True)
    sd = np.sqrt((Xc * Xc).mean(axis=0))
    cov = (Xc.T @ Xc) / max(len(W), 1)
    denom = np.outer(np.where(sd > 1e-12, sd, 1.0), np.where(sd > 1e-12, sd, 1.0))
    R = np.where(np.outer(sd > 1e-12, sd > 1e-12), cov / denom, 0.0)
    np.fill_diagonal(R, 1.0)
    return R


def rw_stepdown_single(W: np.ndarray, rng: np.random.Generator, B: int = 400, p0: float = P0, alpha: float = ALPHA) -> np.ndarray:
    """Romano-Wolf Max-T stepdown using Gaussian multiplier draws from empirical corr(W)."""
    n, m = W.shape
    if m == 0:
        return np.zeros(0, dtype=bool)
    p_hat = W.mean(axis=0)
    se0 = math.sqrt(p0 * (1.0 - p0) / n)
    t_obs = (p_hat - p0) / se0
    if m == 1:
        return np.array([t_obs[0] >= norm.ppf(1.0 - alpha)])

    R = corr_matrix_from_wins(W)
    eigvals, eigvecs = np.linalg.eigh(R)
    eigvals = np.maximum(eigvals, 0.0)
    sqrt_R = eigvecs * np.sqrt(eigvals)[None, :]
    Z = rng.standard_normal((B, m))
    T_star = Z @ sqrt_R.T  # shape (B, m), marginal N(0,1), empirical correlation R

    order = np.argsort(-t_obs)
    rej = np.zeros(m, dtype=bool)
    # Suffix max from right to left along sorted order
    T_ord = T_star[:, order]
    suf_max = np.maximum.accumulate(T_ord[:, ::-1], axis=1)[:, ::-1]
    for r in range(m):
        p_r = (1.0 + np.sum(suf_max[:, r] >= t_obs[order[r]])) / (B + 1.0)
        if p_r <= alpha:
            rej[order[r]] = True
        else:
            break
    return rej


def draw_copula_wins(rng: np.random.Generator, n: int, probs: np.ndarray, rho: float) -> np.ndarray:
    """Generate (n, m) binary wins with exact marginals probs and cross-hyp copula rho."""
    m = len(probs)
    thresh = norm.ppf(probs)
    if rho <= 0.0:
        return (rng.standard_normal((n, m)) < thresh[None, :]).astype(np.float64)
    z_shared = rng.standard_normal((n, 1))
    z_indep = rng.standard_normal((n, m))
    u = math.sqrt(rho) * z_shared + math.sqrt(1.0 - rho) * z_indep
    return (u < thresh[None, :]).astype(np.float64)


def sanity_check_evalue() -> None:
    for n in (100, 500):
        k = np.arange(n + 1)
        e_vals = np.exp(log_e_unif_table(n, P0))
        ee_55 = float(np.sum(binom.pmf(k, n, 0.55) * e_vals))
        ee_50 = float(np.sum(binom.pmf(k, n, 0.50) * e_vals))
        assert abs(ee_55 - 1.0) < 1e-10, f"E[e] at 0.55 failed: {ee_55}"
        assert ee_50 < 1.0, f"E[e] at 0.50 >= 1: {ee_50}"
        print(f"[sanity] n={n}: E_0.55[e]={ee_55:.12f}, E_0.50[e]={ee_50:.6f}")


def run_pilot_cell(N: int, m: int, n_sig: int, p_sig: float, rho: float, reps: int, rng: np.random.Generator, B: int = 300) -> list[dict]:
    probs = np.array([p_sig] * n_sig + [P0] * (m - n_sig))
    sig_mask = np.arange(m) < n_sig
    null_mask = ~sig_mask

    pt_n = exact_p_table(N, P0)
    pt_2n = exact_p_table(2 * N, P0)
    le_2n = log_e_unif_table(2 * N, P0)

    kc = np.empty((reps, m), dtype=int)
    kt = np.empty((reps, m), dtype=int)
    rw_p_rej = np.zeros((reps, m), dtype=bool)
    rw_s_rej = np.zeros((reps, m), dtype=bool)

    for r in range(reps):
        Wc = draw_copula_wins(rng, N, probs, rho)
        Wt = draw_copula_wins(rng, N, probs, rho)
        kc[r] = Wc.sum(axis=0).astype(int)
        kt[r] = Wt.sum(axis=0).astype(int)

        Wp = np.vstack([Wc, Wt])
        rw_p_rej[r] = rw_stepdown_single(Wp, rng, B=B, p0=P0, alpha=ALPHA)

        S = pt_n[kc[r]] <= 0.10
        if S.any():
            sub_rej = rw_stepdown_single(Wt[:, S], rng, B=B, p0=P0, alpha=ALPHA)
            rw_s_rej[r, S] = sub_rej

    pc = pt_n[kc]
    pt = pt_n[kt]
    kp = kc + kt
    pp = pt_2n[kp]
    le = le_2n[kp]

    results = {}
    results["claim_v262"] = (pc <= ALPHA / m) & (pt <= ALPHA / m)
    sq_a = math.sqrt(ALPHA / m)
    results["claim_sqrt_split"] = (pc <= sq_a) & (pt <= sq_a)
    results["pooled_bonf"] = pp <= ALPHA / m
    results["holm_pooled"] = holm_reject(pp, ALPHA)
    results["pooled_guard"] = (pp <= ALPHA / m) & (kc / N >= P0) & (kt / N >= P0)

    for nm, lvl in (("adaptive_split", ALPHA / m), ("screen_10", 0.10)):
        S = pc <= lvl
        sz = np.maximum(S.sum(axis=1, keepdims=True), 1)
        results[nm] = S & (pt <= ALPHA / sz)

    results["rw_pooled"] = rw_p_rej
    results["rw_screen"] = rw_s_rej
    results["e_unif_bonf"] = le >= math.log(m / ALPHA)
    results["e_unif_holm"] = e_holm_reject(le, ALPHA)

    rows = []
    for method, rej in results.items():
        fwer = float(rej[:, null_mask].any(axis=1).mean())
        se = math.sqrt(max(fwer * (1.0 - fwer), 1e-12) / reps)
        pwr = float(rej[:, sig_mask].mean()) if n_sig > 0 else np.nan
        rows.append(dict(N=N, m=m, n_sig=n_sig, p_sig=p_sig, rho=rho, reps=reps, method=method, FWER=fwer, FWER_se=se, power=pwr))
    return rows


def run_w4_ood_check(N: int = 250, m: int = 24, reps: int = 5000, rng: np.random.Generator | None = None) -> pd.DataFrame:
    rng = rng or np.random.default_rng(20261298)
    pt_n = exact_p_table(N, P0)
    pt_ood = exact_p_table(N, P0 - OOD_NI)
    rows = []
    for label, p_id, p_ood in [
        ("null_drop (0.65->0.50)", 0.65, 0.50),
        ("no_shift (0.65->0.65)", 0.65, 0.65),
        ("pos_shift_W4 (0.65->0.77)", 0.65, 0.77),
        ("pos_shift_W4 (0.70->0.82)", 0.70, 0.82),
    ]:
        kc = rng.binomial(N, p_id, (reps, m))
        kt = rng.binomial(N, p_id, (reps, m))
        ko = rng.binomial(N, p_ood, (reps, m))
        pc, pt, po = pt_n[kc], pt_n[kt], pt_ood[ko]
        shift = np.abs(kc / N - ko / N) <= OOD_SHIFT
        sq_a = math.sqrt(ALPHA / m)

        in_v = (pc <= ALPHA / m) & (pt <= ALPHA / m)
        in_s = (pc <= sq_a) & (pt <= sq_a)
        ood_ok = po <= ALPHA / m

        for name, mat in [
            ("claim_v262_2sided", in_v & ood_ok & shift),
            ("claim_v262_ni_only", in_v & ood_ok),
            ("claim_sqrt_2sided", in_s & ood_ok & shift),
            ("claim_sqrt_ni_only", in_s & ood_ok),
        ]:
            rows.append(dict(scenario=label, method=name, pass_rate=float(mat.mean())))
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    sanity_check_evalue()
    rng = np.random.default_rng(20261299)
    all_rows: list[dict] = []

    # 1. Pure boundary null (m=24, all at 0.55) across N and rho_hyp
    for rho in (0.0, 0.7):
        for N in (100, 250, 500):
            all_rows.extend(run_pilot_cell(N=N, m=24, n_sig=0, p_sig=0.55, rho=rho, reps=1500, rng=rng, B=300))

    # 2. Mixed boundary power (4 signals, 20 boundary nulls at 0.55)
    for rho in (0.0, 0.7):
        for N, p_sig in ((100, 0.65), (250, 0.60), (250, 0.65), (500, 0.60)):
            all_rows.extend(run_pilot_cell(N=N, m=24, n_sig=4, p_sig=p_sig, rho=rho, reps=1500, rng=rng, B=300))

    df = pd.DataFrame(all_rows)
    out_csv = r"d:\CLAIM-git\sims\v2_pilot_results.csv"
    df.to_csv(out_csv, index=False)

    print("\n=== PURE BOUNDARY NULL FWER (m=24, all p=0.55, reps=1500) ===")
    pnull = df[df.n_sig == 0].pivot_table(index="method", columns=["rho", "N"], values="FWER")
    print(pnull.round(4).to_string())

    print("\n=== MIXED BOUNDARY POWER (4 signals, 20 nulls at 0.55, reps=1500) ===")
    pmix = df[df.n_sig == 4]
    print("--- POWER per signal ---")
    print(pmix.pivot_table(index="method", columns=["rho", "N", "p_sig"], values="power").round(4).to_string())
    print("--- FWER over 20 nulls ---")
    print(pmix.pivot_table(index="method", columns=["rho", "N", "p_sig"], values="FWER").round(4).to_string())

    print("\n=== W4 OOD POSITIVE SHIFT CHECK (N=250, m=24, reps=5000) ===")
    w4 = run_w4_ood_check()
    w4.to_csv(r"d:\CLAIM-git\sims\v2_pilot_w4.csv", index=False)
    print(w4.pivot_table(index="method", columns="scenario", values="pass_rate").round(4).to_string())

    print(f"\nDone in {time.time() - t0:.1f}s -> {out_csv}")


if __name__ == "__main__":
    main()
