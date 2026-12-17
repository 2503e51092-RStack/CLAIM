import numpy as np
from claim_c_randomized_proto import aipw_scores, empirical_bernstein_lcb, simulate_dgp

def subgroup_cate_gate(phi_test, masks, tau=0.05, alpha=0.05, low=-1.0, high=1.0):
    """
    Pre-registered subgroup CATE gate with Bonferroni correction across subgroups.
    masks: dict of {subgroup_name: boolean numpy array}
    """
    k = len(masks)
    alpha_bonf = alpha / k
    results = {}
    for name, mask in masks.items():
        phi_sub = np.clip(phi_test[mask], low, high)
        lcb = empirical_bernstein_lcb(phi_sub, alpha=alpha_bonf, low=low, high=high)
        ate = float(np.mean(phi_sub)) if len(phi_sub) > 0 else 0.0
        if lcb > tau:
            decision = "GO"
        elif ate > tau:
            decision = "ABSTAIN (underpowered)"
        else:
            decision = "NO-GO"
        results[name] = {"n": int(len(phi_sub)), "ate": ate, "lcb": float(lcb), "decision": decision}
    return results

def sequential_early_stopping(phi_stream, tau=0.05, alpha=0.05, check_points=None, low=-1.0, high=1.0):
    """
    Anytime-valid empirical-Bernstein confidence sequence for valid early stopping.
    Allocates alpha_i = alpha / (len(check_points)) across pre-registered interim looks
    (simple group-sequential Bonferroni spending).
    """
    phi_clipped = np.clip(phi_stream, low, high)
    if check_points is None:
        check_points = [200, 400, 800, 1200, len(phi_clipped)]
    alpha_per_look = alpha / len(check_points)

    history = []
    stopped_at = None
    final_decision = "ABSTAIN (underpowered at max N)"
    for t in check_points:
        t = min(t, len(phi_clipped))
        sub = phi_clipped[:t]
        lcb = empirical_bernstein_lcb(sub, alpha=alpha_per_look, low=low, high=high)
        ate = float(np.mean(sub))
        row = {"n": int(t), "ate": ate, "lcb": float(lcb)}
        history.append(row)
        if stopped_at is None and lcb > tau:
            stopped_at = int(t)
            final_decision = f"GO (early stop at n={t})"
    return {"final_decision": final_decision, "stopped_at": stopped_at, "history": history}

def main():
    X_cal, T_cal, Y_cal = simulate_dgp(2000, true_ate=0.12, shift=0.0, seed=1)
    X_test, T_test, Y_test = simulate_dgp(2000, true_ate=0.12, shift=0.0, seed=2)
    phi_test = aipw_scores(X_cal, T_cal, Y_cal, X_test, T_test, Y_test)

    print("=== Subgroup CATE Gate (X[:, 0] > 0 has +0.10 extra lift in DGP) ===")
    masks = {
        "High_X0 (X0 > 0)": X_test[:, 0] > 0.0,
        "Low_X0 (X0 <= 0)": X_test[:, 0] <= 0.0,
    }
    for name, res in subgroup_cate_gate(phi_test, masks, tau=0.05, alpha=0.05).items():
        print(f"  {name}: n={res['n']} | ate={res['ate']:.4f} | lcb={res['lcb']:.4f} | {res['decision']}")

    print("\n=== Sequential Early Stopping (alpha=0.05 across 5 looks) ===")
    seq = sequential_early_stopping(phi_test, tau=0.05, alpha=0.05, check_points=[200, 400, 800, 1200, 2000])
    print(f"  Final: {seq['final_decision']}")
    for row in seq["history"]:
        print(f"    n={row['n']:4d} | ate={row['ate']:.4f} | lcb={row['lcb']:.4f}")

if __name__ == "__main__":
    main()
