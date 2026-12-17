
import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression

def empirical_bernstein_lcb(x, alpha=0.05, low=-1.0, high=1.0):
    """
    One-sided finite-sample empirical-Bernstein lower confidence bound
    for bounded random variables in [low, high].
    """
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
    """
    Fit nuisance models on calibration/fit split (cross-fitting),
    then compute AIPW influence-function scores on the locked evaluation split.
    """
    # 1. Propensity score model P(T=1 | X)
    prop_model = LogisticRegression()
    prop_model.fit(X_fit, T_fit)
    e_hat = np.clip(prop_model.predict_proba(X_eval)[:, 1], e_clip, 1.0 - e_clip)

    # 2. Outcome regression models E[Y | T=t, X]
    mu1_model = Ridge(alpha=1.0).fit(X_fit[T_fit == 1], Y_fit[T_fit == 1])
    mu0_model = Ridge(alpha=1.0).fit(X_fit[T_fit == 0], Y_fit[T_fit == 0])
    mu1_hat = mu1_model.predict(X_eval)
    mu0_hat = mu0_model.predict(X_eval)

    # 3. Doubly-robust influence-function score (phi_i)
    phi = (
        (mu1_hat - mu0_hat)
        + (T_eval * (Y_eval - mu1_hat) / e_hat)
        - ((1 - T_eval) * (Y_eval - mu0_hat) / (1 - e_hat))
    )
    return phi

def simulate_dgp(n, true_ate, shift=0.0, seed=0):
    """Generate a randomized A/B test with covariates X, binary treatment T, bounded outcome Y in [0, 1]."""
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=shift, scale=1.0, size=(n, 3))
    # Randomized assignment (50/50)
    T = rng.binomial(1, 0.5, size=n)
    # Continuous bounded signal + treatment effect (heterogeneous with X[:, 0])
    latent = 0.2 * X[:, 0] - 0.1 * X[:, 1] + T * (true_ate + 0.10 * X[:, 0]) + rng.normal(0, 0.15, size=n)
    Y = np.clip(0.5 + latent, 0.0, 1.0)
    return X, T, Y

def run_claim_c_gate(X_cal, T_cal, Y_cal, X_test, T_test, Y_test, X_ood, T_ood, Y_ood, tau=0.05, alpha=0.05):
    """
    Randomized CLAIM-C gate:
      1. Cross-fit nuisance models on cal split -> AIPW scores on test split
      2. Finite-sample empirical-Bernstein LCB vs minimum worthwhile effect tau
      3. OOD non-inferiority check (must also stay positive / non-inferior)
    """
    # Step 1: Test split causal effect & LCB
    phi_test = aipw_scores(X_cal, T_cal, Y_cal, X_test, T_test, Y_test)
    # Conservative clipping bounds for influence function scores
    phi_low, phi_high = -2.0, 2.0
    phi_test_clipped = np.clip(phi_test, phi_low, phi_high)
    lcb_test = empirical_bernstein_lcb(phi_test_clipped, alpha=alpha, low=phi_low, high=phi_high)

    # Step 2: OOD / transport sanity check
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

if __name__ == "__main__":
    # Example: true ATE = 0.12, minimum worthwhile effect tau = 0.05
    X_cal, T_cal, Y_cal = simulate_dgp(n=400, true_ate=0.12, shift=0.0, seed=1)
    X_test, T_test, Y_test = simulate_dgp(n=400, true_ate=0.12, shift=0.0, seed=2)
    X_ood, T_ood, Y_ood = simulate_dgp(n=200, true_ate=0.12, shift=0.5, seed=3)

    res = run_claim_c_gate(X_cal, T_cal, Y_cal, X_test, T_test, Y_test, X_ood, T_ood, Y_ood, tau=0.05, alpha=0.05)
    print(res)
