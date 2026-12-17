from claim_c_benchmark import run_regime

def main():
    for n in [400, 800, 1200, 2000]:
        run_regime(
            name=f"Clean Strong (n={n})",
            n_cal=n, n_test=n, n_ood=max(200, n // 2),
            true_ate=0.12, ood_shift=0.0,
            tau=0.05, m=10, alpha=0.05, n_trials=100,
        )
    run_regime(
        name="Clean Null (n=2000)",
        n_cal=2000, n_test=2000, n_ood=1000,
        true_ate=0.02, ood_shift=0.0,
        tau=0.05, m=10, alpha=0.05, n_trials=100,
    )

if __name__ == "__main__":
    main()
