"""
CLAIM-C gate v2 (PATCH PROPOSAL for sims/claim_c_randomized_proto.py, base commit 98e469c).
Reuses the prototype's estimators unchanged; changes ONLY the pre-conditions and defaults:

 1. REMOVED the permutation 'placebo' pre-condition: permuting T severs any link between T and Y, so it passes by construction
    and cannot detect confounding (measured detection rate: 0%).
 2. ADDED mode="randomized"|"observational".
 3. randomized: ADDED covariate-balance check (assignment must be unpredictable from pre-treatment X; F-test, p < balance_p).
    This catches broken randomization on OBSERVED covariates. It does NOT detect hidden confounding.
 4. observational: REQUIRES (a) a negative-control outcome Y_nc (affected by the suspected confounders, not by T) and
    (b) an explicit pre-registered gamma >= 1; otherwise the gate refuses (ABSTAIN). The NC check is a covariate-adjusted
    OLS test of T on Y_nc (|z| > falsify_z_crit -> ABSTAIN).
 5. ADDED tipping_gamma to the output: the gamma at which the heuristic penalty first erases the margin. gamma remains a
    HEURISTIC stress test (not a Rosenbaum/MSM bound); the output flags it.
"""
import numpy as np
from scipy import stats
from sims.claim_c_randomized_proto import (
    aipw_scores,
    empirical_bernstein_lcb,
    density_ratio_weights,
    sensitivity_worst_case_lcb,
)

def _ols_coef_z(y, T, X, col=1):
    Z = np.column_stack([np.ones(len(y)), T, X])
    b, *_ = np.linalg.lstsq(Z, y, rcond=None)
    df_resid = len(y) - np.linalg.matrix_rank(Z)
    if df_resid <= 0:
        return float(b[col]), float("nan")
    residuals = y - Z @ b
    s2 = float(residuals @ residuals / df_resid)
    cov = s2 * np.linalg.pinv(Z.T @ Z)
    return float(b[col]), float(np.sqrt(max(cov[col, col], 0.0)))

def balance_check(T, X, p_thresh):
    """F-test: do pre-treatment covariates predict assignment? (randomization should make this ~uniform p)."""
    T = np.asarray(T)
    X = np.asarray(X)
    if T.ndim != 1 or X.ndim != 2 or len(T) != len(X):
        raise ValueError("T must be 1D and aligned with 2D X")
    n, k = X.shape
    df_resid = n - k - 1
    if k == 0 or df_resid <= 0:
        raise ValueError("balance check requires covariates and positive residual degrees of freedom")
    Z = np.column_stack([np.ones(n), X])
    b, *_ = np.linalg.lstsq(Z, T.astype(float), rcond=None)
    rss1 = float(np.sum((T - Z @ b) ** 2))
    rss0 = float(np.sum((T - T.mean()) ** 2))
    if rss1 <= 0:
        p = 0.0
    else:
        F = max(0.0, (rss0 - rss1) / k) / (rss1 / df_resid)
        p = float(stats.f.sf(F, k, df_resid))
    return p >= p_thresh, p

def nc_check(T, Y_nc, X, z_crit):
    est, se = _ols_coef_z(Y_nc, T, X)
    if not np.isfinite(se):
        z = float("inf")
    else:
        z = abs(est) / se if se > 0 else (0.0 if est == 0 else float("inf"))
    return z <= z_crit, est, z

def tipping_gamma(lcb, phi_std, tau):
    r = (lcb - tau)/phi_std if phi_std > 0 else np.inf
    if r <= 0: return 1.0
    return float("inf") if r >= 1 else float((1+r)/(1-r))

def run_claim_c_gate_v2(X_cal, T_cal, Y_cal, X_test, T_test, Y_test, X_ood, T_ood, Y_ood,
                        mode="randomized", tau=0.05, alpha=0.05, min_ess_ratio=0.3, gamma=None,
                        Y_nc=None, falsify_z_crit=2.58, balance_p=0.001, alpha_ood=0.05):
    if mode not in ("randomized", "observational"):
        raise ValueError(mode)
    if gamma is not None and (not np.isfinite(float(gamma)) or float(gamma) < 1.0):
        raise ValueError("gamma must be finite and >= 1")
    det = {"mode": mode}
    if mode == "observational":
        if Y_nc is None:
            return {"decision": "ABSTAIN (observational mode requires a negative-control outcome)", **det}
        if gamma is None:
            return {"decision": "ABSTAIN (observational mode requires a pre-registered gamma)", **det}
    g = 1.0 if gamma is None else float(gamma)
    if mode == "randomized":
        ok, p = balance_check(T_test, X_test, balance_p); det["balance_p"] = p
        if not ok: return {"decision": "ABSTAIN (assignment predictable from covariates)", **det}
    if Y_nc is not None:
        ok, est, z = nc_check(T_test, Y_nc, X_test, falsify_z_crit); det.update(nc_est=est, nc_z=z)
        if not ok: return {"decision": "ABSTAIN (negative-control check failed)", **det}

    phi = aipw_scores(X_cal, T_cal, Y_cal, X_test, T_test, Y_test)
    clip_rate = float(np.mean((phi < -1) | (phi > 1))); pc = np.clip(phi, -1, 1)
    lcb = empirical_bernstein_lcb(pc, alpha=alpha, low=-1.0, high=1.0)
    sd = float(np.std(pc, ddof=1)); lcb_g, _ = sensitivity_worst_case_lcb(lcb, sd, gamma=g)
    w, ess = density_ratio_weights(X_test, X_ood)
    lcb_tr = float(empirical_bernstein_lcb(np.clip(w*phi, -1, 1), alpha=alpha_ood, low=-1.0, high=1.0))
    phi_o = aipw_scores(X_cal, T_cal, Y_cal, X_ood, T_ood, Y_ood)
    lcb_o = float(empirical_bernstein_lcb(np.clip(phi_o, -1, 1), alpha=alpha_ood, low=-1.0, high=1.0))
    if ess < min_ess_ratio: d = "ABSTAIN (poor transport overlap)"
    elif lcb_g > tau and lcb_tr > 0 and lcb_o > 0: d = "GO"
    elif lcb > tau and lcb_g <= tau: d = "ABSTAIN (sensitive to hidden confounding)"
    elif lcb <= tau and float(np.mean(phi)) > tau: d = "ABSTAIN (underpowered)"
    else: d = "NO-GO"
    return {"decision": d, "ate_test": float(np.mean(phi)), "lcb_test": float(lcb), "lcb_gamma": float(lcb_g), "gamma": g,
            "gamma_is_heuristic": True, "tipping_gamma": tipping_gamma(lcb, sd, tau), "clip_rate_test": clip_rate,
            "lcb_transported": lcb_tr, "ess_ratio": ess, "lcb_ood": lcb_o, **det}
