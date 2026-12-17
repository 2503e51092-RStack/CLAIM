import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression

def empirical_bernstein_lcb(x, alpha=0.05, low=-1.0, high=1.0):
    """One-sided finite-sample empirical-Bernstein lower confidence bound."""
    n = len(x)
    if n < 2:
        return low
    R = high - low
    mean = np.mean(x)
    var = np.var(x, ddof=1)
    log_term = np.log(2.0 / alpha)
    margin = np.sqrt((2.0 * var * log_term) / n) + (7.0 * R * log_term) / (3.0 * (n - 1))
    return mean - margin

def aipw_scores(X_fit, T_fit, Y_fit, X_eval, T_eval, Y_eval, e_clip=0.05):
    """Cross-fitted AIPW influence-function scores."""
    prop_model = LogisticRegression()
    prop_model.fit(X_fit, T_fit)
    e_hat = np.clip(prop_model.predict_proba(X_eval)[:, 1], e_clip, 1.0 - e_clip)

    mu1_model = Ridge(alpha=1.0).fit(X_fit[T_fit == 1], Y_fit[T_fit == 1])
    mu0_model = Ridge(alpha=1.0).fit(X_fit[T_fit == 0], Y_fit[T_fit == 0])
    mu1_hat = mu1_model.predict(X_eval)
    mu0_hat = mu0_model.predict(X_eval)

    return (
        (mu1_hat - mu0_hat)
        + (T_eval * (Y_eval - mu1_hat) / e_hat)
        - ((1 - T_eval) * (Y_eval - mu0_hat) / (1 - e_hat))
    )

def density_ratio_weights(X_src, X_tgt, clip_prob=0.05):
    """Estimate density ratio w(x) = p_tgt(x) / p_src(x) using a domain classifier."""
    X_dom = np.vstack([X_src, X_tgt])
    S_dom = np.concatenate([np.zeros(len(X_src)), np.ones(len(X_tgt))])
    clf = LogisticRegression().fit(X_dom, S_dom)

    p_tgt = np.clip(clf.predict_proba(X_src)[:, 1], clip_prob, 1.0 - clip_prob)
    prior_ratio = len(X_src) / len(X_tgt)
    w = (p_tgt / (1.0 - p_tgt)) * prior_ratio
    w = w / np.mean(w)

    ess_ratio = float((np.sum(w) ** 2) / (len(w) * np.sum(w ** 2)))
    return w, ess_ratio

def sensitivity_worst_case_lcb(lcb_raw, phi_std, gamma=1.0):
    """Approximate worst-case lower bound under an unmeasured confounder of strength gamma >= 1."""
    if gamma <= 1.0:
        return float(lcb_raw), 0.0
    penalty = float(((gamma - 1.0) / (gamma + 1.0)) * phi_std)
    return float(lcb_raw - penalty), penalty

def run_falsification_checks(T_test, Y_test, Y_nc=None, max_abs_diff=0.05, seed=0):
    """
    Step 6 pre-conditions:
      1. Placebo treatment check: permuted T should show ~0 effect on Y.
      2. Negative-control outcome check: T should show ~0 effect on unaffected outcome Y_nc.
    Returns (passed: bool, details: dict).
    """
    rng = np.random.default_rng(seed)
    T_placebo = rng.permutation(T_test)
    placebo_diff = float(np.mean(Y_test[T_placebo == 1]) - np.mean(Y_test[T_placebo == 0]))
    placebo_ok = abs(placebo_diff) <= max_abs_diff

    nc_diff = None
    nc_ok = True
    if Y_nc is not None:
        nc_diff = float(np.mean(Y_nc[T_test == 1]) - np.mean(Y_nc[T_test == 0]))
        nc_ok = abs(nc_diff) <= max_abs_diff

    return (placebo_ok and nc_ok), {
        "placebo_diff": placebo_diff,
        "placebo_ok": placebo_ok,
        "nc_diff": nc_diff,
        "nc_ok": nc_ok,
    }

def simulate_dgp(n, true_ate, shift=0.0, seed=0):
    """Randomized A/B test with covariates X, binary treatment T, bounded outcome Y in [0, 1]."""
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=shift, scale=1.0, size=(n, 3))
    T = rng.binomial(1, 0.5, size=n)
    latent = 0.2 * X[:, 0] - 0.1 * X[:, 1] + T * (true_ate + 0.10 * X[:, 0]) + rng.normal(0, 0.15, size=n)
    Y = np.clip(0.5 + latent, 0.0, 1.0)
    return X, T, Y

def run_claim_c_gate(
    X_cal, T_cal, Y_cal,
    X_test, T_test, Y_test,
    X_ood, T_ood, Y_ood,
    tau=0.05, alpha=0.05, min_ess_ratio=0.3, gamma=1.0,
    Y_nc=None, falsify_tol=0.05, seed=0,
):
    """Randomized CLAIM-C gate with falsification pre-conditions (Step 6), EB-LCB, transport, and Gamma sensitivity."""
    # Step 6: Falsification pre-conditions run BEFORE the main gate
    falsify_ok, falsify_details = run_falsification_checks(T_test, Y_test, Y_nc=Y_nc, max_abs_diff=falsify_tol, seed=seed)
    if not falsify_ok:
        return {
            "decision": "ABSTAIN (falsification check failed)",
            "falsification": falsify_details,
        }

    phi_test = aipw_scores(X_cal, T_cal, Y_cal, X_test, T_test, Y_test)
    phi_low, phi_high = -1.0, 1.0
    phi_clipped = np.clip(phi_test, phi_low, phi_high)
    lcb_test = empirical_bernstein_lcb(phi_clipped, alpha=alpha, low=phi_low, high=phi_high)

    # Step 5: Sensitivity to hidden confounding
    lcb_gamma, _ = sensitivity_worst_case_lcb(lcb_test, np.std(phi_clipped, ddof=1), gamma=gamma)

    # Step 4: Density-ratio transport
    w_transport, ess_ratio = density_ratio_weights(X_test, X_ood)
    ate_transported = float(np.mean(w_transport * phi_test))

    phi_ood = aipw_scores(X_cal, T_cal, Y_cal, X_ood, T_ood, Y_ood)
    ate_ood = float(np.mean(phi_ood))

    if ess_ratio < min_ess_ratio:
        decision = "ABSTAIN (poor transport overlap)"
    elif lcb_gamma > tau and ate_transported > 0.0 and ate_ood > 0.0:
        decision = "GO"
    elif lcb_test > tau and lcb_gamma <= tau:
        decision = "ABSTAIN (sensitive to hidden confounding)"
    elif lcb_test <= tau and float(np.mean(phi_test)) > tau:
        decision = "ABSTAIN (underpowered)"
    else:
        decision = "NO-GO"

    return {
        "decision": decision,
        "ate_test": float(np.mean(phi_test)),
        "lcb_test": float(lcb_test),
        "lcb_gamma": float(lcb_gamma),
        "gamma": float(gamma),
        "ate_transported": ate_transported,
        "ess_ratio": ess_ratio,
        "ate_ood": ate_ood,
        "falsification": falsify_details,
    }
