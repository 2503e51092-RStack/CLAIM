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
    """
    Heuristic sensitivity stress-test proxy for an unmeasured confounder of odds ratio gamma >= 1.
    At gamma=1.0 (no hidden confounding), penalty is 0.0.
    For gamma > 1.0, shifts the LCB downward by ((gamma - 1) / (gamma + 1)) * phi_std.
    Note: This is a heuristic stress test, not a formally derived Rosenbaum/MSM bound.
    """
    if gamma <= 1.0:
        return float(lcb_raw), 0.0
    penalty = float(((gamma - 1.0) / (gamma + 1.0)) * phi_std)
    return float(lcb_raw - penalty), penalty

def _welch_z_stat(y1, y0):
    """Return (diff, se, abs_z) for two independent arrays."""
    diff = float(np.mean(y1) - np.mean(y0))
    se = float(np.sqrt(np.var(y1, ddof=1) / len(y1) + np.var(y0, ddof=1) / len(y0)))
    abs_z = abs(diff) / se if se > 0 else 0.0
    return diff, se, abs_z

def run_falsification_checks(T_test, Y_test, Y_nc=None, z_crit=2.58, n_perms=200, seed=0):
    """
    SE-based z-test falsification pre-conditions:
      1. Placebo treatment check: mean |z| and failure rate across n_perms permutations of T.
      2. Negative-control outcome check: Welch two-sided z-test on unaffected outcome Y_nc.
    Returns (passed: bool, details: dict).
    """
    rng = np.random.default_rng(seed)
    perm_z = []
    for _ in range(n_perms):
        T_p = rng.permutation(T_test)
        _, _, az = _welch_z_stat(Y_test[T_p == 1], Y_test[T_p == 0])
        perm_z.append(az)
    perm_z = np.asarray(perm_z)
    # Fail placebo check only if the average permutation falsely triggers beyond chance
    placebo_fail_rate = float(np.mean(perm_z > z_crit))
    placebo_ok = placebo_fail_rate <= 0.10

    nc_diff, nc_se, nc_z, nc_ok = None, None, None, True
    if Y_nc is not None:
        nc_diff, nc_se, nc_z = _welch_z_stat(Y_nc[T_test == 1], Y_nc[T_test == 0])
        nc_ok = nc_z <= z_crit

    return (placebo_ok and nc_ok), {
        "placebo_fail_rate": placebo_fail_rate,
        "placebo_mean_abs_z": float(np.mean(perm_z)),
        "placebo_ok": placebo_ok,
        "nc_diff": nc_diff,
        "nc_se": nc_se,
        "nc_abs_z": nc_z,
        "nc_ok": nc_ok,
        "z_crit": float(z_crit),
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
    Y_nc=None, falsify_z_crit=2.58, n_perms=200, seed=0,
    alpha_ood=0.05,
):
    """
    Randomized CLAIM-C gate with:
      - SE-based z-test falsification pre-conditions (placebo + negative control)
      - Cross-fitted AIPW scores with clip-rate logging
      - Finite-sample empirical-Bernstein LCB
      - Heuristic Gamma sensitivity stress-test proxy
      - Density-ratio transport + ESS overlap gate + LCB-gated transport & OOD checks
    """
    # Step 6: Falsification pre-conditions run BEFORE the main gate
    falsify_ok, falsify_details = run_falsification_checks(
        T_test, Y_test, Y_nc=Y_nc, z_crit=falsify_z_crit, n_perms=n_perms, seed=seed
    )
    if not falsify_ok:
        return {
            "decision": "ABSTAIN (falsification check failed)",
            "falsification": falsify_details,
        }

    phi_test = aipw_scores(X_cal, T_cal, Y_cal, X_test, T_test, Y_test)
    phi_low, phi_high = -1.0, 1.0
    clip_rate_test = float(np.mean((phi_test < phi_low) | (phi_test > phi_high)))
    phi_clipped = np.clip(phi_test, phi_low, phi_high)
    lcb_test = empirical_bernstein_lcb(phi_clipped, alpha=alpha, low=phi_low, high=phi_high)

    # Step 5: Heuristic sensitivity stress-test at pre-registered Gamma
    lcb_gamma, _ = sensitivity_worst_case_lcb(lcb_test, np.std(phi_clipped, ddof=1), gamma=gamma)

    # Step 4: Density-ratio transport with LCB check
    w_transport, ess_ratio = density_ratio_weights(X_test, X_ood)
    phi_w = np.clip(w_transport * phi_test, phi_low, phi_high)
    ate_transported = float(np.mean(w_transport * phi_test))
    lcb_transported = float(empirical_bernstein_lcb(phi_w, alpha=alpha_ood, low=phi_low, high=phi_high))

    # OOD check with LCB
    phi_ood = aipw_scores(X_cal, T_cal, Y_cal, X_ood, T_ood, Y_ood)
    ate_ood = float(np.mean(phi_ood))
    lcb_ood = float(empirical_bernstein_lcb(np.clip(phi_ood, phi_low, phi_high), alpha=alpha_ood, low=phi_low, high=phi_high))

    # Gate decision
    if ess_ratio < min_ess_ratio:
        decision = "ABSTAIN (poor transport overlap)"
    elif lcb_gamma > tau and lcb_transported > 0.0 and lcb_ood > 0.0:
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
        "clip_rate_test": clip_rate_test,
        "ate_transported": ate_transported,
        "lcb_transported": lcb_transported,
        "ess_ratio": ess_ratio,
        "ate_ood": ate_ood,
        "lcb_ood": lcb_ood,
        "falsification": falsify_details,
    }
