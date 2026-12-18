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
from sklearn.linear_model import LogisticRegression, Ridge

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

def marginal_sensitivity_lower_scores(T, Y, e_hat, mu1_hat, mu0_hat, gamma, e_clip=0.05):
    """Return a pointwise MSM lower score and a fixed range for bounded-mean inference.

    The pointwise minimization relaxes the MSM mean-calibration constraint, making
    the estimate a conservative outer bound. The range assumes e_hat is clipped
    to [e_clip, 1-e_clip] and outcomes and outcome predictions lie in [0, 1].
    """
    arrays = [np.asarray(value, dtype=float) for value in (T, Y, e_hat, mu1_hat, mu0_hat)]
    if any(array.ndim != 1 for array in arrays) or len({array.size for array in arrays}) != 1:
        raise ValueError("MSM inputs must be aligned one-dimensional arrays")
    if arrays[0].size == 0 or not np.isfinite(np.concatenate(arrays)).all():
        raise ValueError("MSM inputs must be finite one-dimensional arrays")
    T, Y, e_hat, mu1_hat, mu0_hat = arrays
    if np.any((T != 0) & (T != 1)):
        raise ValueError("T must contain only 0 and 1")
    if np.any((Y < 0) | (Y > 1)):
        raise ValueError("Y must be bounded in [0, 1]")
    if np.any((e_hat <= 0) | (e_hat >= 1)):
        raise ValueError("e_hat must be strictly between 0 and 1")
    if np.any((e_hat < e_clip) | (e_hat > 1.0 - e_clip)):
        raise ValueError("e_hat must respect the configured propensity clipping")
    if np.any((mu1_hat < 0) | (mu1_hat > 1) | (mu0_hat < 0) | (mu0_hat > 1)):
        raise ValueError("outcome predictions must be bounded in [0, 1]")
    if not np.isfinite(gamma) or gamma < 1:
        raise ValueError("gamma must be finite and >= 1")
    if not np.isfinite(e_clip) or not 0 < e_clip < 0.5:
        raise ValueError("e_clip must be finite and between 0 and 0.5")

    odds = e_hat / (1.0 - e_hat)
    q_lo = odds / (gamma + odds)
    q_hi = gamma * odds / (1.0 + gamma * odds)
    baseline = mu1_hat - mu0_hat
    treated_residual = Y - mu1_hat
    control_residual = Y - mu0_hat
    adverse_q = np.where(treated_residual >= 0, q_hi, q_lo)
    adverse_q_control = np.where(control_residual >= 0, q_hi, q_lo)
    scores = baseline + np.where(
        T == 1,
        treated_residual / adverse_q,
        -control_residual / (1.0 - adverse_q_control),
    )

    min_assignment_prob = e_clip / (e_clip + gamma * (1.0 - e_clip))
    fixed_score_range = 2.0 * (1.0 + 1.0 / min_assignment_prob)
    return scores, float(fixed_score_range)

def _msm_scores_from_calibration(X_cal, T_cal, Y_cal, X_eval, T_eval, Y_eval, gamma):
    propensity = LogisticRegression().fit(X_cal, T_cal)
    e_hat = np.clip(propensity.predict_proba(X_eval)[:, 1], 0.05, 0.95)
    mu1 = Ridge(alpha=1.0).fit(X_cal[T_cal == 1], Y_cal[T_cal == 1])
    mu0 = Ridge(alpha=1.0).fit(X_cal[T_cal == 0], Y_cal[T_cal == 0])
    mu1_hat = np.clip(mu1.predict(X_eval), 0.0, 1.0)
    mu0_hat = np.clip(mu0.predict(X_eval), 0.0, 1.0)
    return marginal_sensitivity_lower_scores(T_eval, Y_eval, e_hat, mu1_hat, mu0_hat, gamma)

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
    sd = float(np.std(pc, ddof=1))
    lcb_heuristic, _ = sensitivity_worst_case_lcb(lcb, sd, gamma=g)
    msm_scores, msm_range = _msm_scores_from_calibration(
        X_cal, T_cal, Y_cal, X_test, T_test, Y_test, gamma=g
    )
    msm_lcb = float(empirical_bernstein_lcb(msm_scores, alpha=alpha, low=0.0, high=msm_range))
    w, ess = density_ratio_weights(X_test, X_ood)
    lcb_tr = float(empirical_bernstein_lcb(np.clip(w*phi, -1, 1), alpha=alpha_ood, low=-1.0, high=1.0))
    phi_o = aipw_scores(X_cal, T_cal, Y_cal, X_ood, T_ood, Y_ood)
    lcb_o = float(empirical_bernstein_lcb(np.clip(phi_o, -1, 1), alpha=alpha_ood, low=-1.0, high=1.0))
    msm_scores_ood, msm_range_ood = _msm_scores_from_calibration(
        X_cal, T_cal, Y_cal, X_ood, T_ood, Y_ood, gamma=g
    )
    msm_lcb_ood = float(empirical_bernstein_lcb(
        msm_scores_ood, alpha=alpha_ood, low=0.0, high=msm_range_ood
    ))
    def decide(sensitivity_lcb, ood_lcb):
        if ess < min_ess_ratio: return "ABSTAIN (poor transport overlap)"
        if sensitivity_lcb > tau and lcb_tr > 0 and ood_lcb > 0: return "GO"
        if lcb > tau and sensitivity_lcb <= tau: return "ABSTAIN (sensitive to hidden confounding)"
        if lcb <= tau and float(np.mean(phi)) > tau: return "ABSTAIN (underpowered)"
        return "NO-GO"

    heuristic_decision = decide(lcb_heuristic, lcb_o)
    msm_decision = decide(msm_lcb, msm_lcb_ood)
    selected_decision = msm_decision if mode == "observational" else heuristic_decision
    selected_lcb = msm_lcb if mode == "observational" else lcb_heuristic
    return {"decision": selected_decision, "decision_heuristic": heuristic_decision, "decision_msm": msm_decision,
            "ate_test": float(np.mean(phi)), "lcb_test": float(lcb), "lcb_gamma": float(selected_lcb),
            "lcb_gamma_heuristic": float(lcb_heuristic), "lcb_gamma_msm": msm_lcb, "msm_score_range": msm_range,
            "lcb_ood_msm": msm_lcb_ood,
            "gamma": g, "sensitivity_method": "marginal_sensitivity_model_outer_bound" if mode == "observational" else "none",
            "gamma_is_heuristic": mode != "observational" and gamma is not None,
            "tipping_gamma": tipping_gamma(lcb, sd, tau), "clip_rate_test": clip_rate,
            "lcb_transported": lcb_tr, "ess_ratio": ess, "lcb_ood": lcb_o, **det}
