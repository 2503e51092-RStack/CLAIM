#!/usr/bin/env python3
"""
Re-run of the causal bar against claim_c_v2.py. PRE-REGISTERED BARS (fixed before running):
 R1 randomized validity unchanged: P(GO | true ATE <= tau) <= .05 in every cell (n=400,1000).
 R2 observational + valid NC + gamma=1.5: P(GO | true ATE=0) <= .05 for conf in {.5,1,2}, and falsification abstains >= .80.
 R3 observational without NC or without gamma: refuses 100% of runs.
 R4 balance check: detects broken randomization on observed X (xconf in {.5,1}) >= .80; false alarm under randomization <= .01.
 R5 (no bar, limit): observational + UNINFORMATIVE NC (independent of the hidden confounder): report false-GO rate.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from sims.claim_c_v2 import run_claim_c_gate_v2
TAU = 0.05

def _expected_clipped_normal(mean, sd):
    low, high = (0 - mean) / sd, (1 - mean) / sd
    return float(
        mean * (norm.cdf(high) - norm.cdf(low))
        + sd * (norm.pdf(low) - norm.pdf(high))
        + norm.sf(high)
    )

def truth(shift, ate, het, kappa):
    """Return the exact population ATE for this clipped-normal DGP."""
    base_mean = 0.5 + 0.1 * shift
    base_var = 0.0725 + kappa**2
    y0_mean = base_mean
    y0_sd = np.sqrt(base_var)
    y1_mean = base_mean + ate + het * shift
    y1_sd = np.sqrt(base_var + het**2 + 0.4 * het)
    return _expected_clipped_normal(y1_mean, y1_sd) - _expected_clipped_normal(y0_mean, y0_sd)

def gen2(n, rng, shift=0.0, ate=0.1, het=0.1, conf=0.0, kappa=0.0, xconf=0.0, nc_informative=True):
    X = rng.normal(shift, 1, (n, 3)); U = rng.normal(size=n); eps = rng.normal(0, .15, n)
    base = .2*X[:, 0] - .1*X[:, 1] + kappa*U + eps
    Y0 = np.clip(.5+base, 0, 1); Y1 = np.clip(.5+base+ate+het*X[:, 0], 0, 1)
    T = rng.binomial(1, 1/(1+np.exp(-(conf*U + xconf*X[:, 0]))) if (conf > 0 or xconf > 0) else np.full(n, .5))
    Y = np.where(T == 1, Y1, Y0)
    Ync = np.clip(.5 + (kappa*U if nc_informative else 0) + .1*X[:, 1] + rng.normal(0, .15, n), 0, 1)
    return X, T, Y, Ync

def run(rng, n, n_ood, lab, mkt, **kw):
    Xc, Tc, Yc, _ = gen2(n, rng, **lab); Xt, Tt, Yt, Nt = gen2(n, rng, **lab); Xo, To, Yo, _ = gen2(n_ood, rng, **mkt)
    return run_claim_c_gate_v2(Xc, Tc, Yc, Xt, Tt, Yt, Xo, To, Yo, tau=TAU, Y_nc=(Nt if kw.pop("use_nc", False) else None), **kw)

def cat(d): return "ABSTAIN" if d.startswith("ABSTAIN") else d

def main(trials=200, seed=20261220, output_path=None):
    if trials < 2:
        raise ValueError("trials must be at least 2")
    rng = np.random.default_rng(seed); rows = []
    for n, ate in itertools.product([400, 1000], [0.0, 0.05, 0.10, 0.15, 0.20]):
        cfg = dict(ate=ate); tru = truth(0.0, ate, .10, 0.0); go = ab = 0; bp = []
        for _ in range(trials):
            r = run(rng, n, n//2, cfg, cfg, mode="randomized"); go += cat(r["decision"]) == "GO"; ab += r["decision"].startswith("ABSTAIN"); bp.append(r.get("balance_p", np.nan))
        rows.append(dict(exp="R1_randomized", n=n, true_ate=round(tru, 4), GO=go/trials, ABSTAIN=ab/trials, balance_fail_rate=np.mean(np.array(bp) < .001)))
        print(rows[-1], flush=True)
    for conf in [0.0, 0.5, 1.0, 2.0]:
        for ate in ([0.0] if conf > 0 else [0.0, 0.15]):
            cfg = dict(ate=ate, het=0.0, conf=conf, kappa=1.0 if conf > 0 else 0.0); tru = truth(0, ate, 0.0, cfg["kappa"] if conf > 0 else 0.0)
            go_heuristic = go_msm = fz = 0; tg = []; N = trials//2
            for _ in range(N):
                r = run(rng, 600, 300, cfg, cfg, mode="observational", gamma=1.5, use_nc=True)
                go_heuristic += cat(r.get("decision_heuristic", r["decision"])) == "GO"
                go_msm += cat(r.get("decision_msm", r["decision"])) == "GO"
                fz += "negative-control" in r["decision"]; tg.append(r.get("tipping_gamma", np.nan))
            median_tipping_gamma = float(np.nanmedian(tg)) if np.isfinite(tg).any() else np.nan
            rows.append(dict(exp="R2_obs_validNC_g1.5", conf=conf, true_ate=round(tru, 4),
                             GO_heuristic=go_heuristic/N, GO_msm=go_msm/N,
                             falsify_abstain=fz/N, median_tipping_gamma=median_tipping_gamma))
            print(rows[-1], flush=True)
    ref = 0; N = 50
    for _ in range(N):
        cfg = dict(ate=0.0, het=0.0, conf=1.0, kappa=1.0)
        a = run(rng, 600, 300, cfg, cfg, mode="observational", gamma=1.5, use_nc=False)["decision"].startswith("ABSTAIN (observational")
        b = run(rng, 600, 300, cfg, cfg, mode="observational", gamma=None, use_nc=True)["decision"].startswith("ABSTAIN (observational")
        ref += a and b
    rows.append(dict(exp="R3_refusal", refusal_rate=ref/N)); print(rows[-1], flush=True)
    for xconf in [0.0, 0.5, 1.0]:
        cfg = dict(ate=0.1, xconf=xconf); N = trials; det = 0
        for _ in range(N): det += run(rng, 400, 200, cfg, cfg, mode="randomized")["decision"].startswith("ABSTAIN (assignment")
        rows.append(dict(exp="R4_balance", xconf=xconf, detect_rate=det/N)); print(rows[-1], flush=True)
    for conf in [0.5, 1.0, 2.0]:
        cfg = dict(ate=0.0, het=0.0, conf=conf, kappa=1.0, nc_informative=False)
        go_heuristic = go_msm = 0; N = trials//2
        for _ in range(N):
            r = run(rng, 600, 300, cfg, cfg, mode="observational", gamma=1.5, use_nc=True)
            go_heuristic += cat(r.get("decision_heuristic", r["decision"])) == "GO"
            go_msm += cat(r.get("decision_msm", r["decision"])) == "GO"
        rows.append(dict(exp="R5_uninformative_NC_g1.5", conf=conf,
                         false_GO_heuristic=go_heuristic/N, false_GO_msm=go_msm/N))
        print(rows[-1], flush=True)
    if output_path is None:
        output_path = Path(__file__).with_name("causal_bar_v2_results.csv")
    pd.DataFrame(rows).to_csv(output_path, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    main(trials=args.trials, seed=args.seed, output_path=args.output)
