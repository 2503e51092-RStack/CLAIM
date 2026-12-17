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

def simulate_dgp(n, true_ate, shift=0.0, seed=0):
    """Randomized A/B test with covariates X, binary treatment T, bounded outcome Y in [0, 1]."""
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=shift, scale=1.0, size=(n, 3))
    T = rng.binomial(1, 0.5, size=n)
    latent = 0.2 * X[:, 0] - 0.1 * X[:, 1] + T * (true_ate + 0.10 * X[:, 0]) + rng.normal(0, 0.15, size=n)
    Y = np.clip(0.5 + latent, 0.0, 1.0)
    return X, T, Y

def run_claim_c_gate(X_cal, T_cal, Y_cal, X_test, T_test, Y_test, X_ood, T_ood, Y_ood, tau=0.05, alpha=0.05):
    """Randomized CLAIM-C gate with AIPW, empirical-Bernstein LCB ([-1, 1]), and OOD check."""
    phi_test = aipw_scores(X_cal, T_cal, Y_cal, X_test, T_test, Y_test)
    phi_low, phi_high = -1.0, 1.0
    lcb_test = empirical_bernstein_lcb(
        np.clip(phi_test, phi_low, phi_high),
        alpha=alpha,
        low=phi_low,
        high=phi_high,
    )

    phi_ood = aipw_scores(X_cal, T_cal, Y_cal, X_ood, T_ood, Y_ood)
    ate_ood = float(np.mean(phi_ood))

    if lcb_test > tau and ate_ood > 0.0:
        decision = "GO"
    elif lcb_test <= tau and float(np.mean(phi_test)) > tau:
        decision = "ABSTAIN (underpowered)"
    else:
        decision = "NO-GO"

    return {
        "decision": decision,
        "ate_test": float(np.mean(phi_test)),
        "lcb_test": float(lcb_test),
        "ate_ood": ate_ood,
    }
