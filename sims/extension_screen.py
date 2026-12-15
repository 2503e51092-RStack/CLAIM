#!/usr/bin/env python3
"""Post-hoc two-stage designs (paper Section 4.8): current CLAIM, adaptive confirm, screen-and-confirm at p<=s, pooled Bonferroni + split guard.
World: m = 14 hypotheses, 2 true signals at p_sig, 12 nulls at the threshold. No OOD split, no leakage flags.
  python sims/extension_screen.py [--reps 40000] [--seed 20261203] [--out work/sims/tables/E_two_stage.csv]"""
import argparse, os, sys
import numpy as np, pandas as pd
from scipy.stats import binom
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
import claim_core as C

def ptable(n, thr): ks = np.arange(n + 1); return np.where(ks > 0, binom.sf(ks - 1, n, thr), 1.0)

def run(N, p_sig, reps, rng, m=14, n_sig=2, alpha=C.ALPHA, thr=C.THR):
    p = np.array([p_sig] * n_sig + [thr] * (m - n_sig)); sig = np.arange(m) < n_sig
    kc, kt = rng.binomial(N, p, (reps, m)), rng.binomial(N, p, (reps, m))
    pc, pt = ptable(N, thr)[kc], ptable(N, thr)[kt]; ok = N >= C.MIN_CLEAN_N
    out = {}
    def record(name, claim):
        out[name] = (float(claim[:, ~sig].any(1).mean()), float(claim[:, sig].mean()))
    record("current", ok & (pc <= alpha / m) & (pt <= alpha / m))
    for name, level in (("adaptive", alpha / m), ("screen_0.10", 0.10), ("screen_0.25", 0.25)):
        S = ok & (pc <= level); size = np.maximum(S.sum(1, keepdims=True), 1)
        record(name, S & (pt <= alpha / size))
    kp = kc + kt; pp = ptable(2 * N, thr)[kp]
    record("pooled_guard", ok & (pp <= alpha / m) & (kc / N >= thr) & (kt / N >= thr))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=40000); ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--out", default=None); a = ap.parse_args(); rng = np.random.default_rng(a.seed); rows = []
    for N in (100, 250):
        for ps in (0.65, 0.70):
            for name, (fwer, power) in run(N, ps, a.reps, rng).items(): rows.append(dict(N=N, p_sig=ps, method=name, FWER=round(fwer, 4), power=round(power, 4)))
    df = pd.DataFrame(rows); print(df.pivot_table(index=["N", "p_sig"], columns="method", values=["FWER", "power"]).round(4).to_string())
    if a.out: os.makedirs(os.path.dirname(a.out), exist_ok=True); df.to_csv(a.out, index=False)
