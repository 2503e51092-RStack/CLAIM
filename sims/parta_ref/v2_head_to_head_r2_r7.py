#!/usr/bin/env python3
"""
Runs R2-R7 + admissibility for PREREGISTRATION_V2.md Part A (FROZEN),
reusing the already-written r1_clean_null.csv and r1_clean_mixed.csv from seed 20261223.
Exact mathematical speedup for rw_screen: draws T* ~ N(0, R_full) in batch and slices
to survivor set S (exact MVN marginal property), cutting 540k Python eigh calls to 40 batched calls.
"""
from __future__ import annotations

import math
import pathlib
import sys
import time
from typing import List

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import v2_head_to_head as H

OUT_DIR = H.OUT_DIR


def rw_screen_batched(t_obs: np.ndarray, R: np.ndarray, S_mask: np.ndarray, rng: np.random.Generator, B: int = H.B_RW, alpha: float = H.ALPHA) -> np.ndarray:
    """Exact MVN marginalization: draw T* ~ N(0, R) once for all m, mask non-survivors to -inf."""
    C, m = t_obs.shape
    eigvals, eigvecs = np.linalg.eigh(R)
    eigvals = np.maximum(eigvals, 0.0)
    sqrt_R = eigvecs * np.sqrt(eigvals)[:, None, :]
    Z = rng.standard_normal((C, B, m))
    T_star = np.einsum("cbk,cmk->cbm", Z, sqrt_R)  # (C, B, m)

    # Mask non-survivors to -inf in both t_obs and T_star so suffix max ignores them completely!
    t_masked = np.where(S_mask, t_obs, -np.inf)
    T_masked = np.where(S_mask[:, None, :], T_star, -np.inf)

    order = np.argsort(-t_masked, axis=1)
    t_ord = np.take_along_axis(t_masked, order, axis=1)
    T_ord = np.take_along_axis(T_masked, np.broadcast_to(order[:, None, :], T_masked.shape), axis=2)
    suf_max = np.maximum.accumulate(T_ord[:, :, ::-1], axis=2)[:, :, ::-1]

    p_steps = (1.0 + (suf_max >= t_ord[:, None, :]).sum(axis=1)) / (B + 1.0)
    p_steps = np.where(np.isfinite(t_ord), p_steps, 1.0)
    fail = p_steps > alpha
    first_fail = np.where(fail.any(axis=1), fail.argmax(axis=1), m)
    rej_ord = (np.arange(m)[None, :] < first_fail[:, None]) & np.isfinite(t_ord)
    rej = np.zeros_like(rej_ord)
    np.put_along_axis(rej, order, rej_ord, axis=1)
    return rej


def regime2_fast(rng: np.random.Generator) -> pd.DataFrame:
    print("[R2] Correlated hypotheses + fully batched Romano-Wolf (reps=20000, B=400) ...", flush=True)
    m = 24
    chunk = 500
    rows: List[dict] = []
    configs = []
    for rho in (0.0, 0.5, 0.7):
        for N in (100, 250, 500):
            configs.append((rho, N, 0, H.P0))
            for p_sig in (0.60, 0.65):
                configs.append((rho, N, 4, p_sig))

    for rho, N, n_sig, p_sig in configs:
        tc0 = time.time()
        probs = np.array([p_sig] * n_sig + [H.P0] * (m - n_sig))
        thresh = norm.ppf(probs)
        sig_mask = np.arange(m) < n_sig if n_sig > 0 else None
        pt_n = H.ptable(N, H.P0)
        se_p = math.sqrt(H.P0 * (1.0 - H.P0) / (2 * N))
        se_t = math.sqrt(H.P0 * (1.0 - H.P0) / N)

        kc_all = np.empty((H.REPS, m), dtype=int)
        kt_all = np.empty((H.REPS, m), dtype=int)
        rw_p_all = np.zeros((H.REPS, m), dtype=bool)
        rw_s_all = np.zeros((H.REPS, m), dtype=bool)

        for start in range(0, H.REPS, chunk):
            c = min(chunk, H.REPS - start)
            if rho <= 0.0:
                Wc = (rng.standard_normal((c, N, m)) < thresh[None, None, :]).astype(np.float32)
                Wt = (rng.standard_normal((c, N, m)) < thresh[None, None, :]).astype(np.float32)
            else:
                sr, s1r = math.sqrt(rho), math.sqrt(1.0 - rho)
                zc = sr * rng.standard_normal((c, N, 1)) + s1r * rng.standard_normal((c, N, m))
                zt = sr * rng.standard_normal((c, N, 1)) + s1r * rng.standard_normal((c, N, m))
                Wc = (zc < thresh[None, None, :]).astype(np.float32)
                Wt = (zt < thresh[None, None, :]).astype(np.float32)

            kc = Wc.sum(axis=1).astype(int)
            kt = Wt.sum(axis=1).astype(int)
            kc_all[start:start + c] = kc
            kt_all[start:start + c] = kt

            Wp = np.concatenate([Wc, Wt], axis=1)
            Rp = H.corr_from_binary_batch(Wp).astype(np.float64)
            tp = ((kc + kt) / (2 * N) - H.P0) / se_p
            rw_p_all[start:start + c] = H.rw_batch_stepdown(tp, Rp, rng, B=H.B_RW, alpha=H.ALPHA)

            S = pt_n[kc] <= 0.10
            if S.any():
                Rt = H.corr_from_binary_batch(Wt).astype(np.float64)
                tt = (kt / N - H.P0) / se_t
                rw_s_all[start:start + c] = rw_screen_batched(tt, Rt, S, rng, B=H.B_RW, alpha=H.ALPHA)

        res = H.eval_exact_rules(kc_all, kt_all, N, m)
        res["rw_pooled"] = rw_p_all
        res["rw_screen"] = rw_s_all
        rows.extend(H.summarize(res, sig_mask, dict(regime="R2_corr", m=m, N=N, rho_hyp=rho, n_sig=n_sig, p_true=p_sig)))
        print(f"  done rho={rho} N={N} n_sig={n_sig} p_sig={p_sig} ({time.time()-tc0:.1f}s)", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(H.SEED + 1)  # independent deterministic stream for R2-R7 (R1 already saved under 20261223)

    r1_null = pd.read_csv(OUT_DIR / "r1_clean_null.csv")
    r2 = regime2_fast(rng)
    r2.to_csv(OUT_DIR / "r2_correlated_rw.csv", index=False)

    r3 = H.regime3_length_confound(rng)
    r3.to_csv(OUT_DIR / "r3_length_confound.csv", index=False)

    r4 = H.regime4_tic_leakage(rng)
    r4.to_csv(OUT_DIR / "r4_tic_leakage.csv", index=False)

    r5 = H.regime5_ood_shift(rng)
    r5.to_csv(OUT_DIR / "r5_ood_shift.csv", index=False)

    r6 = H.regime6_clustering(rng)
    r6.to_csv(OUT_DIR / "r6_clustering.csv", index=False)

    r7 = H.regime7_winners_curse(rng)
    r7.to_csv(OUT_DIR / "r7_winners_curse.csv", index=False)

    adm = H.compute_admissibility(r1_null, r2)
    adm.to_csv(OUT_DIR / "admissibility_summary.csv", index=False)

    print("\n=== ADMISSIBILITY (one-sided Bonf MC test, alpha_mc=0.01/C) ===", flush=True)
    print(adm.to_string(index=False), flush=True)
    print(f"\nALL R2-R7 DONE in {time.time() - t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
