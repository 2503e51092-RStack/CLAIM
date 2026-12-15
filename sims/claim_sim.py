#!/usr/bin/env python3
"""
claim_sim.py -- simulation harness for validating CLAIM (experiments A-D).

  check : the fast vectorised decision rule == the REAL evaluate_hypotheses
          (random configs incl. leakage, selection bias, OOD, tiny n)
  A     : family-wise false-claim rate by stage (cal / in-domain / cross-domain)
  B     : power and minimum detectable win rate
  C     : CLAIM vs baseline tests on identical data
  D     : gate ablations (length, leakage, selection bias, re-split fishing, OOD)
  F     : clustered (dependent) pairs; naive vs ICC-corrected\n  G     : ties (drop / coin-flip / loss)\n  H     : judge noise, systematic judge bias, gold-subset audit\n  I     : sensitivity to threshold, alpha, OOD shift limit, selection-gap limit\n  E     : design proposal -- confirm cal survivors on test at alpha/|S| (not alpha/m)

The real CLAIM code (first code cell of CLAIM.ipynb) is exec'd, so the
TextLengthSanitizer, TextPromptShortcutDetector, ValidationLedger and
evaluate_hypotheses used here are the ones you wrote. Large grids use a
table-lookup copy of the same decision rule (validated by `check`).

Usage:  python claim_sim.py --exp check A B C D [--reps 20000] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

K = SimpleNamespace()      # constants from CLAIM
CORE: dict = {}            # exec'd CLAIM namespace


def load_claim(path: str) -> None:
    if path.endswith(".ipynb"):
        nb = json.load(open(path))
        src = [''.join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"][0]
    else:
        src = open(path).read()
    ns: dict = {}
    exec(src, ns)
    CORE.update(ns)
    K.THR, K.ALPHA, K.MIN_N = ns["THR"], ns["ALPHA"], ns["MIN_CLEAN_N"]
    K.MAX_GAP, K.OOD_SHIFT, K.OOD_NI = ns["MAX_DIFFICULTY_GAP"], ns["OOD_MAX_SHIFT"], ns["OOD_NI_MARGIN"]


# ------------------------------------------------------------------------------
# Fast decision rule (identical logic to evaluate_hypotheses, with gate switches)
# ------------------------------------------------------------------------------
_cache: dict = {}


def _table(n: int, p0: float, a: float) -> np.ndarray:
    key = (n, round(p0, 8), round(a, 12))
    if key not in _cache:
        ks = np.arange(n + 1)
        p = np.where(ks > 0, binom.sf(ks - 1, n, p0), 1.0)
        lcb = np.where(ks > 0, beta.ppf(a, np.maximum(ks, 1), n - ks + 1), 0.0)
        _cache[key] = (lcb >= p0) & (p <= a)
    return _cache[key]


def stat_pass(k, n, p0, a, min_n):
    kb, nb = np.broadcast_arrays(np.asarray(k, int), np.asarray(n, int))
    out = np.zeros(kb.shape, bool)
    for u in np.unique(nb):
        if u < min_n:
            continue
        msk = nb == u
        out[msk] = _table(int(u), p0, a)[kb[msk]]
    return out


def _split(split, a_m, ni=0.0, thr=None, min_n=None):
    thr = K.THR if thr is None else thr
    min_n = K.MIN_N if min_n is None else min_n
    kr, nr, kc, nc = [np.asarray(x) for x in np.broadcast_arrays(*split)]
    acc_raw = kr / np.maximum(nr, 1)
    acc_c = kc / np.maximum(nc, 1)
    st = stat_pass(kc, nc, thr - ni, a_m, min_n)
    leak = (acc_raw >= thr) & (acc_c < thr) & ((acc_raw - acc_c) > K.MAX_GAP)   # v2.6.1 (R2)
    sel = ((acc_c - acc_raw) > K.MAX_GAP) | ((acc_raw < thr) & (thr <= acc_c))
    small = nc < min_n
    return st, np.where(small, False, leak), np.where(small, False, sel), acc_c   # v2.6.1 (R1)


def decide(cal, test, ood, m, *, alpha=None, thr=None, min_n=None, require_ood=True, gates=None):
    """Each split = (k_raw, n_raw, k_clean, n_clean) arrays. Returns claim, in_domain, cross."""
    alpha = K.ALPHA if alpha is None else alpha
    thr = K.THR if thr is None else thr
    g = {"leak": True, "sel": True, "ood": True}
    g.update(gates or {})
    a_m = alpha / m
    cs, cl, cse, cacc = _split(cal, a_m, 0.0, thr, min_n)
    ts, tl, tse, _ = _split(test, a_m, 0.0, thr, min_n)
    claim = cs & ~(cl & g["leak"]) & ~(cse & g["sel"])
    in_dom = claim & ts & ~(tl & g["leak"]) & ~(tse & g["sel"])
    if ood is None:
        cross = in_dom if not require_ood else np.zeros_like(in_dom)
    else:
        os_, ol, ose, oacc = _split(ood, a_m, K.OOD_NI, thr, min_n)
        ok = os_ & (np.abs(cacc - oacc) <= K.OOD_SHIFT) & ~(ol & g["leak"]) & ~(ose & g["sel"])
        blocked = ~ok if g["ood"] else np.zeros_like(ok)
        cross = in_dom & ~blocked
    return claim, in_dom, cross


def mc_se(p, n):
    return np.sqrt(np.maximum(p * (1 - p), 1e-12) / n)


# ------------------------------------------------------------------------------
# check: fast rule == real evaluate_hypotheses
# ------------------------------------------------------------------------------
def exp_check(rng, n_cfg=1500):
    ev, Ledger = CORE["evaluate_hypotheses"], CORE["ValidationLedger"]
    mism = 0
    for t in range(n_cfg):
        m = int(rng.choice([1, 2, 3, 5]))
        n_c, n_t, n_o = [int(rng.integers(30, 180)) for _ in range(3)]
        with_ood = rng.random() < 0.7
        req = bool(rng.random() < 0.7) if not with_ood else True
        hyps = [f"h{i}" for i in range(m)]

        def mk(n):
            fl = rng.random(n) < rng.uniform(0, 0.4)
            ps = rng.uniform(0.4, 0.8, m)
            pf = rng.uniform(0.3, 0.95, m)
            W = {}
            for i, h in enumerate(hyps):
                p_row = np.where(fl, pf[i], ps[i])
                W[h] = (rng.random(n) < p_row).astype(int)
            return W, fl

        Wc, fc = mk(n_c)
        Wt, ft = mk(n_t)
        kw = dict(cal_wins=Wc, test_wins=Wt, cal_ids=[f"c{i}" for i in range(n_c)],
                  test_ids=[f"t{i}" for i in range(n_t)], leakage_flag=fc, test_leakage_flag=ft,
                  ledger=Ledger(), require_ood=req)
        if with_ood:
            Wo, fo = mk(n_o)
            kw.update(ood_wins=Wo, ood_ids=[f"o{i}" for i in range(n_o)], ood_leakage_flag=fo)
        df = ev(**kw)

        def pack(W, fl):
            clean = ~fl
            return (np.array([W[h].sum() for h in hyps]), len(fl),
                    np.array([W[h][clean].sum() for h in hyps]), int(clean.sum()))

        cal, test = pack(Wc, fc), pack(Wt, ft)
        ood = pack(Wo, fo) if with_ood else None
        c, i_, x = decide(cal, test, ood, m, require_ood=req)
        real = (df["claim"].to_numpy(), df["in_domain_confirmed"].to_numpy(),
                df["cross_domain_confirmed"].to_numpy())
        if not (np.array_equal(c, real[0]) and np.array_equal(i_, real[1])):
            mism += 1
        elif with_ood and not np.array_equal(x, real[2]):
            mism += 1
    return pd.DataFrame([{"configs": n_cfg, "mismatches": mism}])


# ------------------------------------------------------------------------------
# A: error control
# ------------------------------------------------------------------------------
def exp_A(reps, rng, Ns=(50, 100, 250), ms=(1, 2, 5, 14, 50), p0s=(0.50, 0.55)):
    rows = []
    for N in Ns:
        for m in ms:
            for p0 in p0s:
                sp = [(k := rng.binomial(N, p0, (reps, m)), N, k, N) for _ in range(3)]
                cl, ind, cr = decide(sp[0], sp[1], sp[2], m)
                r = {"N": N, "m": m, "p_true": p0}
                for nm, v in (("cal", cl), ("in_domain", ind), ("cross_domain", cr)):
                    r[f"fwer_{nm}"] = v.any(1).mean()
                    r[f"per_hyp_{nm}"] = v.mean()
                r["mc_se_fwer_cal"] = mc_se(r["fwer_cal"], reps)
                size1 = float(binom.pmf(np.arange(N + 1), N, p0)[_table(N, K.THR, K.ALPHA / m)].sum())
                r["fwer_cal_analytic"] = 1 - (1 - size1) ** m
                rows.append(r)
    return pd.DataFrame(rows)


def size_curve(ns, m, p=0.55):
    a = K.ALPHA / m
    return np.array([binom.sf(np.flatnonzero(_table(int(n), K.THR, a))[0] - 1, n, p)
                     if _table(int(n), K.THR, a).any() else 0.0 for n in ns])


# ------------------------------------------------------------------------------
# B: power
# ------------------------------------------------------------------------------
def exp_B(reps, rng, Ns=(50, 75, 100, 150, 250, 500), ps=(0.58, 0.60, 0.65, 0.70, 0.75), ms=(1, 5, 14)):
    rows = []
    for N in Ns:
        for m in ms:
            for p in ps:
                for shift in (0.0, 0.05):
                    kc, kt = rng.binomial(N, p, reps), rng.binomial(N, p, reps)
                    ko = rng.binomial(N, p - shift, reps)
                    cl, ind, cr = decide((kc, N, kc, N), (kt, N, kt, N), (ko, N, ko, N), m)
                    rows.append({"N": N, "m": m, "p_true": p, "ood_shift": shift,
                                 "power_cal": cl.mean(), "power_in_domain": ind.mean(),
                                 "power_cross_domain": cr.mean()})
    return pd.DataFrame(rows)


def exp_B_mde(rng, reps=4000, Ns=(50, 100, 250, 500), ms=(1, 14)):
    grid = np.round(np.arange(0.52, 0.96, 0.005), 3)
    rows = []
    for N in Ns:
        for m in ms:
            pw = {"cal": [], "in_domain": [], "cross_domain": []}
            for p in grid:
                kc, kt, ko = (rng.binomial(N, p, reps) for _ in range(3))
                cl, ind, cr = decide((kc, N, kc, N), (kt, N, kt, N), (ko, N, ko, N), m)
                pw["cal"].append(cl.mean()); pw["in_domain"].append(ind.mean()); pw["cross_domain"].append(cr.mean())
            r = {"N": N, "m": m}
            for nm, arr in pw.items():
                arr = np.array(arr)
                hit = np.flatnonzero(arr >= 0.8)
                r[f"mde80_{nm}"] = float(grid[hit[0]]) if len(hit) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# C: baselines
# ------------------------------------------------------------------------------
def _ptab(n, p0):
    ks = np.arange(n + 1)
    return np.where(ks > 0, binom.sf(ks - 1, n, p0), 1.0)


def _boot_lb(n, q=0.05):
    ks = np.arange(n + 1)
    return binom.ppf(q, n, ks / n) / n


def _holm(p, alpha):
    m = p.shape[1]
    o = np.argsort(p, axis=1)
    ps = np.take_along_axis(p, o, 1)
    ok = np.cumprod(ps <= alpha / (m - np.arange(m)), axis=1).astype(bool)
    cnt = ok.sum(1)
    cut = np.where(cnt > 0, ps[np.arange(len(p)), np.maximum(cnt - 1, 0)], -1.0)
    return p <= cut[:, None]


def _bh(p, alpha):
    m = p.shape[1]
    ps = np.sort(p, axis=1)
    ok = ps <= (np.arange(m) + 1) * alpha / m
    idx = np.where(ok.any(1), m - 1 - np.argmax(ok[:, ::-1], axis=1), -1)
    cut = np.where(idx >= 0, ps[np.arange(len(p)), np.maximum(idx, 0)], -1.0)
    return p <= cut[:, None]


def exp_C(reps, rng, N=100):
    worlds = {
        "W1 all null (p=0.50)": [0.50] * 14,
        "W2 all sub-threshold (p=0.53)": [0.53] * 14,
        "W3 mixed: 2 signals 0.68, 6 at 0.50, 6 at 0.53": [0.68] * 2 + [0.50] * 6 + [0.53] * 6,
    }
    a = K.ALPHA
    rows = []
    for wname, ptrue in worlds.items():
        pt = np.array(ptrue)
        m = len(pt)
        is_sig = pt > K.THR
        kc, kt, ko = (rng.binomial(N, pt, (reps, m)) for _ in range(3))
        k = kc + kt
        n = 2 * N
        p55 = _ptab(n, K.THR)[k]
        p50 = _ptab(n, 0.50)[k]
        dec = {
            "sign test vs 0.50, uncorrected": p50 <= a,
            "exact vs 0.55, uncorrected": p55 <= a,
            "exact vs 0.55, Bonferroni": p55 <= a / m,
            "exact vs 0.55, Holm": _holm(p55, a),
            "exact vs 0.55, BH (FDR)": _bh(p55, a),
            "bootstrap 95% LB > 0.55, uncorrected": _boot_lb(n)[k] > K.THR,
        }
        cl, ind, cr = decide((kc, N, kc, N), (kt, N, kt, N), (ko, N, ko, N), m)
        dec["CLAIM cal gate only"] = cl
        dec["CLAIM in-domain (cal+test)"] = ind
        dec["CLAIM cross-domain (cal+test+OOD)"] = cr
        for meth, d in dec.items():
            false_claims = d[:, ~is_sig]
            row = {"world": wname, "method": meth,
                   "FWER": false_claims.any(1).mean(),
                   "false_claims_per_rep": false_claims.sum(1).mean()}
            if is_sig.any():
                row["power_per_signal"] = d[:, is_sig].mean()
                tot = d.sum(1)
                row["mean_FDP"] = np.where(tot > 0, false_claims.sum(1) / np.maximum(tot, 1), 0).mean()
            else:
                row["power_per_signal"] = np.nan
                row["mean_FDP"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# D: gate ablations
# ------------------------------------------------------------------------------
def _rate(x):
    return float(np.mean(x)), float(mc_se(np.mean(x), len(x)))


def exp_D1_length(reps, rng, N=150, n_train=500, mu=6.0, sig=10.0, rho=0.9):
    San = CORE["TextLengthSanitizer"]
    sd_d = np.sqrt(mu ** 2 + sig ** 2)
    noise = np.sqrt(1 - rho ** 2)
    rows = []
    for scen, gam in (("null feature, strong length confound", 0.0),
                      ("real signal + length confound", 0.412 * noise)):
        out = {"raw": [], "sanitized": []}
        accs = {"raw": [], "sanitized": []}
        for _ in range(reps):
            def gen(n):
                y = rng.integers(0, 2, n)
                s = 2 * y - 1
                d = s * mu + sig * rng.standard_normal(n)
                f = rho * d / sd_d + noise * rng.standard_normal(n) + gam * s
                return y, pd.DataFrame({"words_diff": d, "feat": f})
            ytr, Xtr = gen(n_train)
            yc, Xc = gen(N)
            yt, Xt = gen(N)
            san = San(("words_diff",)).fit(Xtr, feature_cols=["feat"])
            for var, fc, ft in (("raw", Xc["feat"].to_numpy(), Xt["feat"].to_numpy()),
                                ("sanitized", san.transform(Xc)["feat"].to_numpy(),
                                 san.transform(Xt)["feat"].to_numpy())):
                wc = ((fc > 0).astype(int) == yc).sum()
                wt = ((ft > 0).astype(int) == yt).sum()
                _, ind, _ = decide((wc, N, wc, N), (wt, N, wt, N), None, 1, require_ood=False)
                out[var].append(bool(ind))
                accs[var].append(wc / N)
        for var in ("raw", "sanitized"):
            r, se = _rate(out[var])
            rows.append({"failure": "D1 length confound", "scenario": scen, "variant": var,
                         "claim_rate": r, "mc_se": se, "mean_cal_acc": float(np.mean(accs[var])),
                         "claim_is_false": gam == 0.0})
    return pd.DataFrame(rows)


def exp_D2_leak(reps, rng, N=200, qs=(0.05, 0.10, 0.20, 0.30)):
    det = CORE["TextPromptShortcutDetector"]()
    rows = []
    for q in qs:
        res = {"no filter": [], "filter + leak gate": []}
        raw_acc = []
        for _ in range(reps):
            splits = []
            for _s in range(2):
                tic = rng.random(N) < q
                w = np.where(tic, rng.random(N) < 0.95, rng.random(N) < 0.50).astype(int)
                ta = np.where(tic, "a tapestry of light", "a plain sentence").tolist()
                tb = ["another plain sentence"] * N
                fl = det.flag_shortcuts(ta, tb)
                splits.append((w, fl))
            (wc, fc), (wt, ft) = splits
            raw_acc.append(wc.mean())
            cal_r = (wc.sum(), N, wc.sum(), N)
            tst_r = (wt.sum(), N, wt.sum(), N)
            _, ind, _ = decide(cal_r, tst_r, None, 1, require_ood=False)
            res["no filter"].append(bool(ind))
            cal_f = (wc.sum(), N, wc[~fc].sum(), int((~fc).sum()))
            tst_f = (wt.sum(), N, wt[~ft].sum(), int((~ft).sum()))
            _, ind, _ = decide(cal_f, tst_f, None, 1, require_ood=False)
            res["filter + leak gate"].append(bool(ind))
        for var, v in res.items():
            r, se = _rate(v)
            rows.append({"failure": "D2 prompt-tic leakage", "scenario": f"tic share {q:.2f}",
                         "variant": var, "claim_rate": r, "mc_se": se,
                         "mean_cal_acc": float(np.mean(raw_acc)), "claim_is_false": True})
    return pd.DataFrame(rows)


def exp_D3_selection(reps, rng, N=300, fracs=(0.10, 0.20, 0.30, 0.40), acc_hard=0.30, acc_easy=0.60):
    rows = []
    for f in fracs:
        pop = f * acc_hard + (1 - f) * acc_easy
        res = {"cleaning, guard OFF": [], "cleaning, guard ON": []}
        for _ in range(reps):
            sp = []
            for _s in range(2):
                hard = rng.random(N) < f
                w = np.where(hard, rng.random(N) < acc_hard, rng.random(N) < acc_easy).astype(int)
                sp.append((w.sum(), N, w[~hard].sum(), int((~hard).sum())))
            for var, g in (("cleaning, guard OFF", {"sel": False, "leak": False}),
                           ("cleaning, guard ON", {})):
                _, ind, _ = decide(sp[0], sp[1], None, 1, require_ood=False, gates=g)
                res[var].append(bool(ind))
        for var, v in res.items():
            r, se = _rate(v)
            rows.append({"failure": "D3 selection bias", "scenario": f"hard share {f:.2f} (pop acc {pop:.3f})",
                         "variant": var, "claim_rate": r, "mc_se": se, "mean_cal_acc": pop,
                         "claim_is_false": pop <= K.THR})
    return pd.DataFrame(rows)


def exp_D4_fishing(reps, rng, Rs=(1, 2, 5, 10, 25, 50, 100), pool=200, ps=(0.50, 0.55)):
    rows = []
    half = pool // 2
    for p in ps:
        w = rng.binomial(pool, p, reps)   # total wins in pool (item outcomes are fixed per rep)
        for R in Rs:
            kc = rng.hypergeometric(w[:, None], pool - w[:, None], half, (reps, R))
            kt = w[:, None] - kc
            cl, ind, _ = decide((kc, half, kc, half), (kt, half, kt, half), None, 1, require_ood=False)
            any_pass = ind.any(1)
            first = ind[:, 0]
            for var, v in (("no ledger (report best of R re-splits)", any_pass),
                           ("ledger (first split only)", first)):
                r, se = _rate(v)
                rows.append({"failure": "D4 re-split fishing", "scenario": f"true p={p:.2f}, R={R}",
                             "variant": var, "claim_rate": r, "mc_se": se, "R": R, "p_true": p,
                             "claim_is_false": True})
    return pd.DataFrame(rows)


def ledger_demo():
    """Real ValidationLedger: second evaluation of overlapping IDs must be refused."""
    L = CORE["ValidationLedger"]()
    cal, tst = [f"i{k}" for k in range(100)], [f"i{k}" for k in range(100, 200)]
    L.verify_and_lock_splits(cal, tst)
    blocked = {}
    for name, (c2, t2) in {"re-split of same pool": (cal[:50] + tst[:50], cal[50:] + tst[50:]),
                           "role rotation (swap cal/test)": (tst, cal),
                           "subset of cal as new cal": (cal[:60], [f"z{k}" for k in range(100)])}.items():
        try:
            L.verify_and_lock_splits(c2, t2)
            blocked[name] = False
        except Exception:
            blocked[name] = True
    return pd.DataFrame([{"attempt": k, "blocked_by_ledger": v} for k, v in blocked.items()])


def exp_D5_ood(reps, rng, N=100, p_in=0.65, p_oods=(0.65, 0.60, 0.55, 0.50, 0.45)):
    rows = []
    for po in p_oods:
        kc, kt, ko = rng.binomial(N, p_in, reps), rng.binomial(N, p_in, reps), rng.binomial(N, po, reps)
        cl, ind, cr = decide((kc, N, kc, N), (kt, N, kt, N), (ko, N, ko, N), 1)
        for var, v in (("in-domain claim only (no OOD gate)", ind), ("cross-domain (OOD gate)", cr)):
            r, se = _rate(v)
            rows.append({"failure": "D5 distribution shift", "scenario": f"true p_in={p_in}, p_ood={po:.2f}",
                         "variant": var, "claim_rate": r, "mc_se": se, "p_ood": po,
                         "claim_is_false": po <= 0.50})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# E (proposal): confirm cal survivors on TEST at alpha/|S| instead of alpha/m
# ------------------------------------------------------------------------------
def exp_E_adaptive(reps, rng, Ns=(100, 250), m=14, p_sigs=(0.65, 0.70), n_sig=2):
    rows = []
    for N in Ns:
        for ps in p_sigs:
            pt = np.array([ps] * n_sig + [0.55] * (m - n_sig))
            sig = pt > K.THR
            kc, kt = rng.binomial(N, pt, (reps, m)), rng.binomial(N, pt, (reps, m))
            cl, ind, _ = decide((kc, N, kc, N), (kt, N, kt, N), None, m, require_ood=False)
            surv = cl.sum(1)
            ada = np.zeros_like(cl)
            for s_ in range(1, m + 1):
                r_ = surv == s_
                if r_.any():
                    ts = stat_pass(kt[r_], N, K.THR, K.ALPHA / s_, K.MIN_N)
                    ada[r_] = cl[r_] & ts
            for var, d in (("current: test at alpha/m", ind), ("adaptive: test at alpha/|S|", ada)):
                rows.append({"N": N, "p_signal": ps, "variant": var,
                             "FWER": d[:, ~sig].any(1).mean(),
                             "power_per_signal": d[:, sig].mean()})
    return pd.DataFrame(rows)



# ------------------------------------------------------------------------------
# F: dependent (clustered) pairs
# ------------------------------------------------------------------------------
def _icc_deff(kj, c):
    if c == 1:
        return np.zeros(kj.shape[0]), np.ones(kj.shape[0])
    J = kj.shape[1]
    mj = kj / c
    msb = c * ((mj - mj.mean(1, keepdims=True)) ** 2).sum(1) / (J - 1)
    msw = (kj * (c - kj) / c).sum(1) / (J * (c - 1))
    icc = np.maximum((msb - msw) / (msb + (c - 1) * msw + 1e-12), 0.0)
    return icc, 1 + (c - 1) * icc


def _clustered_kj(rng, reps, N, c, rho, p):
    J = N // c
    if rho <= 1e-9:
        q = np.full((reps, J), p)
    else:
        q = rng.beta(p * (1 - rho) / rho, (1 - p) * (1 - rho) / rho, (reps, J))
    return rng.binomial(c, q)


def exp_F_cluster(reps, rng, N=600, cs=(1, 5, 10), rhos=(0.0, 0.1, 0.3, 0.6), ps=(0.55, 0.70)):
    rows = []
    for c in cs:
        for rho in (rhos if c > 1 else (0.0,)):
            for p in ps:
                kjs = [_clustered_kj(rng, reps, N, c, rho, p) for _ in range(2)]
                ks = [kj.sum(1) for kj in kjs]
                naive = decide((ks[0], N, ks[0], N), (ks[1], N, ks[1], N), None, 1, require_ood=False)
                eff = []
                for kj, k in zip(kjs, ks):
                    _, deff = _icc_deff(kj, c)
                    n_eff = np.floor(N / deff).astype(int)
                    k_eff = np.rint(k * n_eff / N).astype(int)
                    eff.append((k_eff, n_eff, k_eff, n_eff))
                corr = decide(eff[0], eff[1], None, 1, require_ood=False)
                for meth, (cl, ind, _) in (("naive binomial", naive), ("ICC / design-effect corrected", corr)):
                    rows.append({"cluster_size": c, "icc": rho, "p_true": p, "method": meth,
                                 "claim_rate_cal": cl.mean(), "claim_rate_in_domain": ind.mean()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# G: ties
# ------------------------------------------------------------------------------
def exp_G_ties(reps, rng, N=100, ts=(0.0, 0.1, 0.3, 0.5), ps=(0.55, 0.70)):
    rows = []
    for p in ps:
        for t in ts:
            sp = {"drop ties": [], "ties = coin flip": [], "ties = loss": []}
            for _ in range(2):
                n_nt = rng.binomial(N, 1 - t, reps)
                k_nt = rng.binomial(n_nt, p)
                tie_w = rng.binomial(N - n_nt, 0.5)
                sp["drop ties"].append((k_nt, n_nt, k_nt, n_nt))
                sp["ties = coin flip"].append((k_nt + tie_w, N, k_nt + tie_w, N))
                sp["ties = loss"].append((k_nt, N, k_nt, N))
            for meth, (c_, t_) in sp.items():
                cl, ind, _ = decide(c_, t_, None, 1, require_ood=False)
                rows.append({"tie_rate": t, "p_true_among_decided": p, "method": meth,
                             "claim_rate_in_domain": ind.mean()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# H: proxy (judge) noise and systematic bias, with a gold-subset audit
# ------------------------------------------------------------------------------
def exp_H_proxy(reps, rng, N=200, n_gold=200, ps=(0.50, 0.55, 0.70)):
    rows = []

    def claim(p_obs, fp_ucb=None):
        out = []
        for _ in range(2):
            k = rng.binomial(N, p_obs)
            if fp_ucb is not None:
                padj = np.maximum(0.0, (k / N - fp_ucb) / (1 - fp_ucb))
                k = np.rint(N * padj).astype(int)
            out.append((k, N, k, N))
        return decide(out[0], out[1], None, 1, require_ood=False)[1].mean()

    for p in ps:
        for eps in (0.0, 0.05, 0.10, 0.20):
            rows.append({"kind": "random judge noise", "level": eps, "p_true": p, "method": "unaudited",
                         "claim_rate_in_domain": claim(np.full(reps, eps + p * (1 - 2 * eps)))})
        for beta_ in (0.0, 0.05, 0.10, 0.15):
            p_obs = np.full(reps, p + (1 - p) * beta_)
            rows.append({"kind": "systematic judge bias (false wins)", "level": beta_, "p_true": p,
                         "method": "unaudited", "claim_rate_in_domain": claim(p_obs)})
            n0 = rng.binomial(n_gold, 1 - p, reps)
            fpev = rng.binomial(n0, beta_)
            ucb = np.where(n0 > fpev, beta.ppf(0.95, fpev + 1, np.maximum(n0 - fpev, 1)), 1.0)
            rows.append({"kind": "systematic judge bias (false wins)", "level": beta_, "p_true": p,
                         "method": "gold audit, worst-case correction",
                         "claim_rate_in_domain": claim(p_obs, np.clip(ucb, 0, 0.99))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# I: sensitivity to the constants
# ------------------------------------------------------------------------------
def exp_I_constants(reps, rng):
    grid = np.round(np.arange(0.50, 0.98, 0.0025), 4)
    rows = []
    for thr in (0.52, 0.55, 0.58, 0.60):
        for alpha in (0.01, 0.05, 0.10):
            for m in (1, 14):
                for N in (50, 100, 250, 500):
                    tab = _table(N, thr, alpha / m)
                    pw = np.array([binom.pmf(np.arange(N + 1), N, p)[tab].sum() ** 2 for p in grid])
                    hit = np.flatnonzero((pw >= 0.8) & (grid > thr))
                    rows.append({"thr": thr, "alpha": alpha, "m": m, "N": N,
                                 "mde80_in_domain": float(grid[hit[0]]) if len(hit) else np.nan,
                                 "false_claim_at_boundary": float(binom.pmf(np.arange(N + 1), N, thr)[tab].sum() ** 2)})
    T1 = pd.DataFrame(rows)

    rows = []
    old = K.OOD_SHIFT
    N = 100
    for lim in (0.05, 0.10, 0.15, 0.20):
        K.OOD_SHIFT = lim
        for po in (0.65, 0.60, 0.55, 0.50):
            kc, kt, ko = rng.binomial(N, 0.65, reps), rng.binomial(N, 0.65, reps), rng.binomial(N, po, reps)
            _, _, cr = decide((kc, N, kc, N), (kt, N, kt, N), (ko, N, ko, N), 1)
            rows.append({"ood_shift_limit": lim, "p_in": 0.65, "p_ood": po, "cross_domain_claim_rate": cr.mean()})
    K.OOD_SHIFT = old
    T2 = pd.DataFrame(rows)

    rows = []
    old = K.MAX_GAP
    N = 300
    for gap in (0.02, 0.05, 0.10):
        K.MAX_GAP = gap
        for f in (0.10, 0.20, 0.30):
            pop = f * 0.30 + (1 - f) * 0.60
            sps = []
            for _ in range(2):
                hard = rng.random((reps // 5, N)) < f
                w = np.where(hard, rng.random((reps // 5, N)) < 0.30, rng.random((reps // 5, N)) < 0.60)
                sps.append((w.sum(1), N, (w & ~hard).sum(1), (~hard).sum(1)))
            _, ind, _ = decide(sps[0], sps[1], None, 1, require_ood=False)
            rows.append({"max_gap": gap, "hard_share": f, "pop_acc": pop, "claim_is_false": pop <= K.THR,
                         "claim_rate": ind.mean()})
    K.MAX_GAP = old
    T3 = pd.DataFrame(rows)
    return T1, T2, T3


# ------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------
def fig_A(A, outdir):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    d = A[A.N == 100]
    for a, p0 in zip(ax, (0.55, 0.50)):
        s = d[d.p_true == p0]
        for col, lab in (("fwer_cal", "cal gate"), ("fwer_in_domain", "cal + test"), ("fwer_cross_domain", "cal + test + OOD")):
            a.plot(s.m, s[col], marker="o", label=lab)
        a.axhline(0.05, color="k", ls="--", lw=1)
        a.set_xscale("log"); a.set_xlabel("number of hypotheses m")
        a.set_title(f"all hypotheses null, true win rate {p0}  (N=100/split)")
    ax[0].set_ylabel("family-wise false-claim rate"); ax[0].legend()
    fig.tight_layout(); fig.savefig(f"{outdir}/figA1_fwer.png", dpi=150); plt.close(fig)

    ns = np.arange(50, 501)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m in (1, 14):
        ax.plot(ns, size_curve(ns, m), label=f"achieved size, m={m}")
        ax.axhline(K.ALPHA / m, ls=":", color="gray")
    ax.set_xlabel("clean pairs n"); ax.set_ylabel("P(cal gate passes | p = 0.55)")
    ax.set_title("Exact test is conservative at the boundary (dotted = alpha/m)")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{outdir}/figA2_size.png", dpi=150); plt.close(fig)


def fig_B(B, MDE, outdir):
    d = B[B.ood_shift == 0.0]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    for j, m in enumerate((1, 5, 14)):
        for i, (col, ttl) in enumerate((("power_in_domain", "in-domain (cal+test)"),
                                        ("power_cross_domain", "cross-domain (+OOD)"))):
            for p, g in d[d.m == m].groupby("p_true"):
                ax[i, j].plot(g.N, g[col], marker="o", label=f"p={p:.2f}")
            ax[i, j].axhline(0.8, color="k", ls="--", lw=1)
            ax[i, j].set_title(f"{ttl}, m={m}")
            ax[i, j].set_xscale("log")
        ax[1, j].set_xlabel("clean pairs per split")
    ax[0, 0].set_ylabel("power"); ax[1, 0].set_ylabel("power"); ax[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{outdir}/figB1_power.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m in (1, 14):
        s = MDE[MDE.m == m]
        ax.plot(s.N, s.mde80_in_domain, marker="o", label=f"in-domain, m={m}")
        ax.plot(s.N, s.mde80_cross_domain, marker="s", ls="--", label=f"cross-domain, m={m}")
    ax.set_xscale("log"); ax.set_xlabel("clean pairs per split"); ax.set_ylabel("min. true win rate for 80% power")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{outdir}/figB2_mde.png", dpi=150); plt.close(fig)


def fig_C(C, outdir):
    worlds = C.world.unique()
    fig, ax = plt.subplots(1, len(worlds), figsize=(16, 5), sharey=True)
    for a, w in zip(ax, worlds):
        s = C[C.world == w].iloc[::-1]
        a.barh(s.method, s.FWER)
        a.axvline(0.05, color="k", ls="--", lw=1)
        a.set_title(w, fontsize=9); a.set_xlabel("false-claim rate (any false claim in family)")
        a.set_xlim(0, 1)
    fig.tight_layout(); fig.savefig(f"{outdir}/figC1_baselines_fwer.png", dpi=150); plt.close(fig)
    s = C[C.world.str.startswith("W3")].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(s.method, s.power_per_signal)
    ax.set_xlabel("power per true signal (W3)"); fig.tight_layout()
    fig.savefig(f"{outdir}/figC2_baselines_power.png", dpi=150); plt.close(fig)


def fig_D(D, outdir):
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    ax = ax.ravel()
    for i, (fail, g) in enumerate(D.groupby("failure")):
        a = ax[i]
        if fail == "D4 re-split fishing":
            for var, s in g.groupby("variant"):
                s = s[s.p_true == 0.55]
                a.plot(s.R, s.claim_rate, marker="o", label=var)
            a.set_xscale("log"); a.set_xlabel("re-splits tried R")
            a.set_title(fail + " (true p=0.55)")
        else:
            piv = g.pivot_table(index="scenario", columns="variant", values="claim_rate", sort=False)
            piv.plot.bar(ax=a, rot=25)
            a.set_title(fail); a.set_xlabel("")
        a.set_ylabel("claim rate"); a.legend(fontsize=7)
    ax[5].axis("off")
    fig.tight_layout(); fig.savefig(f"{outdir}/figD_ablations.png", dpi=150); plt.close(fig)


def fig_FGHI(F, G, H, I1, I2, I3, outdir):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, p, ttl in zip(ax, (0.55, 0.70), ("true p = 0.55 (false claims)", "true p = 0.70 (power)")):
        for (c, meth), g in F[(F.p_true == p) & (F.cluster_size == 10)].groupby(["cluster_size", "method"]):
            a.plot(g.icc, g.claim_rate_in_domain, marker="o", label=f"{meth}")
        a.set_title(f"clusters of 10, {ttl}"); a.set_xlabel("intra-cluster correlation")
    ax[0].axhline(0.05, color="k", ls="--", lw=1); ax[0].set_ylabel("in-domain claim rate"); ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{outdir}/figF_clusters.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for meth, g in G[G.p_true_among_decided == 0.70].groupby("method"):
        ax.plot(g.tie_rate, g.claim_rate_in_domain, marker="o", label=meth)
    ax.set_xlabel("tie rate"); ax.set_ylabel("power (true p=0.70 among decided pairs)"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{outdir}/figG_ties.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for p, g in H[H.kind == "random judge noise"].groupby("p_true"):
        ax[0].plot(g.level, g.claim_rate_in_domain, marker="o", label=f"true p={p:.2f}")
    ax[0].set_title("random judge noise: power loss, no inflation"); ax[0].set_xlabel("flip rate"); ax[0].legend()
    g = H[(H.kind != "random judge noise") & (H.p_true == 0.55)]
    for meth, s in g.groupby("method"):
        ax[1].plot(s.level, s.claim_rate_in_domain, marker="o", label=meth)
    ax[1].set_title("systematic bias, true p = 0.55 (all claims false)"); ax[1].set_xlabel("false-win rate of judge")
    ax[1].legend(fontsize=8)
    for a in ax: a.set_ylabel("in-domain claim rate")
    fig.tight_layout(); fig.savefig(f"{outdir}/figH_proxy.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    d = I1[(I1.alpha == 0.05) & (I1.m == 14)]
    for N, g in d.groupby("N"):
        ax[0].plot(g.thr, g.mde80_in_domain, marker="o", label=f"N={N}")
    ax[0].set_title("threshold vs min. detectable win rate (m=14)"); ax[0].set_xlabel("threshold"); ax[0].legend()
    for lim, g in I2.groupby("ood_shift_limit"):
        ax[1].plot(g.p_ood, g.cross_domain_claim_rate, marker="o", label=f"limit {lim:.2f}")
    ax[1].set_title("OOD shift limit (p_in=0.65)"); ax[1].set_xlabel("true OOD win rate"); ax[1].legend()
    for gap, g in I3.groupby("max_gap"):
        ax[2].plot(g.pop_acc, g.claim_rate, marker="o", label=f"max gap {gap:.2f}")
    ax[2].axvline(0.55, color="k", ls="--", lw=1)
    ax[2].set_title("selection-gap limit"); ax[2].set_xlabel("population accuracy (claim false left of line)"); ax[2].legend()
    fig.tight_layout(); fig.savefig(f"{outdir}/figI_sensitivity.png", dpi=150); plt.close(fig)


# ------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["check", "A", "B", "C", "D", "E", "F", "G", "H", "I"])
    ap.add_argument("--reps", type=int, default=20000)
    ap.add_argument("--rep-real", type=int, default=600, help="reps for experiments that call real sanitizer/detector")
    ap.add_argument("--claim-src", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "claim_core.py"))
    ap.add_argument("--out", default="claim_sim_out")
    ap.add_argument("--seed", type=int, default=20261203)
    a = ap.parse_args()
    load_claim(a.claim_src)
    os.makedirs(f"{a.out}/tables", exist_ok=True)
    os.makedirs(f"{a.out}/figures", exist_ok=True)
    rng = np.random.default_rng(a.seed)
    T, F = f"{a.out}/tables", f"{a.out}/figures"
    t0 = time.time()

    if "check" in a.exp:
        df = exp_check(rng)
        df.to_csv(f"{T}/check_equivalence.csv", index=False)
        print(df.to_string(index=False), f"[{time.time()-t0:.0f}s]")
        assert df.mismatches.iloc[0] == 0, "fast rule disagrees with real evaluate_hypotheses"
    if "A" in a.exp:
        A = exp_A(a.reps, rng); A.to_csv(f"{T}/A_error_control.csv", index=False); fig_A(A, F)
        print("A done", f"[{time.time()-t0:.0f}s]")
    if "B" in a.exp:
        B = exp_B(a.reps, rng); B.to_csv(f"{T}/B_power.csv", index=False)
        M = exp_B_mde(rng); M.to_csv(f"{T}/B_mde.csv", index=False); fig_B(B, M, F)
        print("B done", f"[{time.time()-t0:.0f}s]")
    if "C" in a.exp:
        C = exp_C(a.reps, rng); C.to_csv(f"{T}/C_baselines.csv", index=False); fig_C(C, F)
        print("C done", f"[{time.time()-t0:.0f}s]")
    if "D" in a.exp:
        parts = [exp_D1_length(a.rep_real, rng), exp_D2_leak(a.rep_real, rng),
                 exp_D3_selection(a.rep_real * 3, rng), exp_D4_fishing(a.reps, rng),
                 exp_D5_ood(a.reps, rng)]
        D = pd.concat(parts, ignore_index=True)
        D.to_csv(f"{T}/D_ablations.csv", index=False)
        ledger_demo().to_csv(f"{T}/D4_ledger_demo.csv", index=False)
        fig_D(D, F)
        print("D done", f"[{time.time()-t0:.0f}s]")
    if set(a.exp) & {"F", "G", "H", "I"}:
        FF = exp_F_cluster(a.reps, rng); FF.to_csv(f"{T}/F_clusters.csv", index=False)
        GG = exp_G_ties(a.reps, rng); GG.to_csv(f"{T}/G_ties.csv", index=False)
        HH = exp_H_proxy(a.reps, rng); HH.to_csv(f"{T}/H_proxy.csv", index=False)
        I1, I2, I3 = exp_I_constants(a.reps, rng)
        I1.to_csv(f"{T}/I_threshold_alpha.csv", index=False); I2.to_csv(f"{T}/I_ood_shift.csv", index=False)
        I3.to_csv(f"{T}/I_max_gap.csv", index=False)
        fig_FGHI(FF, GG, HH, I1, I2, I3, F)
        print("F-I done", f"[{time.time()-t0:.0f}s]")
    if "E" in a.exp:
        E = exp_E_adaptive(a.reps, rng); E.to_csv(f"{T}/E_adaptive_test_alpha.csv", index=False)
        print("E done", f"[{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
