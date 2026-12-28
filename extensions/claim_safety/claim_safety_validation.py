#!/usr/bin/env python3
"""Validation of claim_safety_gate (known-truth simulation) + planning tables. numpy/scipy/pandas only."""
import numpy as np, pandas as pd
from scipy.stats import norm, binom
import claim_safety_gate as S
rng = np.random.default_rng(20261228)

print("1) Cases needed to certify harm rate <= p_max (one-sided exact, alpha_eff = 0.05/m), by number of harms observed")
rows = []
for p in (0.05, 0.01, 0.005, 0.001, 0.0001):
    for m in (1, 10):
        for k in (0, 1, 3):
            rows.append(dict(p_max=p, m=m, alpha_eff=0.05/m, harms_observed=k, n_needed=S.n_required(p, 0.05/m, k)))
tab = pd.DataFrame(rows); print(tab.pivot_table(index=["p_max", "m"], columns="harms_observed", values="n_needed").to_string()); tab.to_csv("sample_size_table.csv", index=False)

print("\n2) False certification when EVERY hypothesis sits exactly at the tolerance (p = p_max): family-wise rate, target <= 0.05")
res = []
for p_max, n in ((0.01, 600), (0.001, 6000), (0.05, 120)):
    for m in (1, 5, 10):
        reps = 20000; k = rng.binomial(n, p_max, (reps, m))
        # UCB<=p_max  <=>  k <= kcrit ; compute kcrit once for speed
        a = 0.05 / m; kc = max([kk for kk in range(0, n + 1) if S.ucb(kk, n, a) <= p_max], default=-1)
        res.append(dict(p_max=p_max, n=n, m=m, family_false_cert=float(np.mean((k <= kc).any(1))), per_hyp_alpha=a))
print(pd.DataFrame(res).to_string(index=False)); pd.DataFrame(res).to_csv("false_cert_boundary.csv", index=False)

print("\n3) Power: P(certify) when the true harm rate is lower than p_max, for n = multiples of the zero-event requirement (m=10, p_max=1%)")
p_max, m = 0.01, 10; n0 = S.n_required(p_max, 0.05/m, 0); pw = []
for true_p in (0.005, 0.003, 0.002, 0.001):
    for mult in (1, 2, 3, 5):
        n = n0 * mult; a = 0.05/m; kc = max([kk for kk in range(0, n + 1) if S.ucb(kk, n, a) <= p_max], default=-1)
        pw.append(dict(true_rate=true_p, n=n, mult_of_zero_event_n=mult, power=float(binom.cdf(kc, n, true_p))))
print(pd.DataFrame(pw).pivot_table(index="true_rate", columns="n", values="power").round(3).to_string()); pd.DataFrame(pw).to_csv("power_table.csv", index=False)

print("\n4) Why exact bounds: coverage of the one-sided upper bound at rare rates (nominal 95%)")
cov = []
for p, n in ((0.005, 200), (0.005, 1000), (0.001, 1000), (0.02, 200)):
    k = rng.binomial(n, p, 40000)
    wald = k/n + norm.ppf(0.95)*np.sqrt(np.maximum(k/n*(1-k/n), 0)/n)
    ex = np.array([S.ucb(int(x), n, 0.05) for x in np.unique(k)]); lut = dict(zip(np.unique(k), ex))
    cov.append(dict(p=p, n=n, wald_coverage=float(np.mean(wald >= p)), exact_coverage=float(np.mean([lut[x] >= p for x in k])), wald_reports_zero_when_no_events=float(np.mean(wald[k == 0] == 0)) if (k == 0).any() else np.nan))
print(pd.DataFrame(cov).round(3).to_string(index=False)); pd.DataFrame(cov).to_csv("coverage_table.csv", index=False)
