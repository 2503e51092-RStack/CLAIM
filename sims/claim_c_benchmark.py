import numpy as np
from scipy.stats import norm
from claim_c_randomized_proto import simulate_dgp, run_claim_c_gate


def diff_in_means_decision(T, Y, tau=0.05, alpha=0.05):
    """One-sided Welch z-test for E[Y|T=1] - E[Y|T=0] > tau."""
    y1, y0 = Y[T == 1], Y[T == 0]
    if len(y1) < 2 or len(y0) < 2:
        return "NO-GO"
    diff = float(np.mean(y1) - np.mean(y0))
    se = float(np.sqrt(np.var(y1, ddof=1) / len(y1) + np.var(y0, ddof=1) / len(y0)))
    if se == 0.0:
        return "GO" if diff > tau else "NO-GO"
    lcb = diff - norm.ppf(1.0 - alpha) * se
    return "GO" if lcb > tau else "NO-GO"


def run_regime(name, n_cal, n_test, n_ood, true_ate, ood_shift, tau=0.05, m=10, alpha=0.05, n_trials=200):
    """Run Monte Carlo trials for a single regime and summarize GO / ABSTAIN / NO-GO rates."""
    alpha_bonf = alpha / m
    counts = {
        "naive_dim": {"GO": 0, "ABSTAIN": 0, "NO-GO": 0},
        "bonf_dim": {"GO": 0, "ABSTAIN": 0, "NO-GO": 0},
        "claim_c": {"GO": 0, "ABSTAIN": 0, "NO-GO": 0},
    }
    ate_errors = []

    for trial in range(n_trials):
        base_seed = trial * 100
        X_cal, T_cal, Y_cal = simulate_dgp(n_cal, true_ate=true_ate, shift=0.0, seed=base_seed + 1)
        X_test, T_test, Y_test = simulate_dgp(n_test, true_ate=true_ate, shift=0.0, seed=base_seed + 2)
        X_ood, T_ood, Y_ood = simulate_dgp(n_ood, true_ate=true_ate, shift=ood_shift, seed=base_seed + 3)

        # 1. Naive Diff-in-Means
        d_naive = diff_in_means_decision(T_test, Y_test, tau=tau, alpha=alpha)
        counts["naive_dim"][d_naive] += 1

        # 2. Bonferroni Diff-in-Means
        d_bonf = diff_in_means_decision(T_test, Y_test, tau=tau, alpha=alpha_bonf)
        counts["bonf_dim"][d_bonf] += 1

        # 3. CLAIM-C randomized prototype (with Bonferroni alpha)
        res = run_claim_c_gate(
            X_cal, T_cal, Y_cal,
            X_test, T_test, Y_test,
            X_ood, T_ood, Y_ood,
            tau=tau, alpha=alpha_bonf,
        )
        raw_d = res["decision"]
        if raw_d.startswith("ABSTAIN"):
            d_claim = "ABSTAIN"
        else:
            d_claim = raw_d
        counts["claim_c"][d_claim] += 1
        ate_errors.append(res["ate_test"] - true_ate)

    print(f"\n=== Regime: {name} (true_ate={true_ate}, tau={tau}, n_test={n_test}, ood_shift={ood_shift}, m={m}) ===")
    print(f"  Mean AIPW ATE bias: {np.mean(ate_errors):+.4f} | RMSE: {np.sqrt(np.mean(np.square(ate_errors))):.4f}")
    print(f"  {'Method':<14} {'GO':>8} {'ABSTAIN':>10} {'NO-GO':>8}")
    for method in ["naive_dim", "bonf_dim", "claim_c"]:
        c = counts[method]
        print(
            f"  {method:<14} "
            f"{c['GO']/n_trials:>7.1%} "
            f"{c['ABSTAIN']/n_trials:>9.1%} "
            f"{c['NO-GO']/n_trials:>7.1%}"
        )


def main():
    regimes = [
        dict(name="Clean Strong",   n_cal=400, n_test=400, n_ood=200, true_ate=0.12, ood_shift=0.0),
        dict(name="Clean Null",     n_cal=400, n_test=400, n_ood=200, true_ate=0.02, ood_shift=0.0),
        dict(name="Underpowered",   n_cal=100, n_test=80,  n_ood=80,  true_ate=0.12, ood_shift=0.0),
        dict(name="OOD Shifted",    n_cal=400, n_test=400, n_ood=200, true_ate=0.12, ood_shift=0.8),
    ]
    for cfg in regimes:
        run_regime(**cfg, tau=0.05, m=10, alpha=0.05, n_trials=200)


if __name__ == "__main__":
    main()
