"""
claim_fast: vectorised, table-lookup copy of the CLAIM v2.6.1 decision rule, for large simulations.
Verified equal to claim_core.evaluate_hypotheses by tests/test_fast_equals_core.py.
Splits are tuples (k_raw, n_raw, k_clean, n_clean); k and n may be arrays (one entry per hypothesis or replicate).
`decide_adaptive` is an EXTENSION (not part of the frozen core): confirm cal survivors on test at alpha/|S|.
"""
import numpy as np
from scipy.stats import beta, binom
import claim_core as C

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
        if u >= min_n:
            m = nb == u
            out[m] = _table(int(u), p0, a)[kb[m]]
    return out


def split_flags(split, a_m, ni=0.0, thr=None, min_n=None):
    thr = C.THR if thr is None else thr
    min_n = C.MIN_CLEAN_N if min_n is None else min_n
    kr, nr, kc, nc = [np.asarray(x) for x in np.broadcast_arrays(*split)]
    acc_raw, acc_c = kr / np.maximum(nr, 1), kc / np.maximum(nc, 1)
    st = stat_pass(kc, nc, thr - ni, a_m, min_n)
    leak = (acc_raw >= thr) & (acc_c < thr) & ((acc_raw - acc_c) > C.MAX_DIFFICULTY_GAP)
    sel = ((acc_c - acc_raw) > C.MAX_DIFFICULTY_GAP) | ((acc_raw < thr) & (thr <= acc_c))
    small = nc < min_n
    return st, np.where(small, False, leak), np.where(small, False, sel), acc_c


def decide(cal, test, ood, m, *, alpha=None, thr=None, min_n=None, require_ood=True, gates=None):
    """Returns (claim, in_domain, cross_domain) boolean arrays."""
    alpha = C.ALPHA if alpha is None else alpha
    thr = C.THR if thr is None else thr
    g = {"leak": True, "sel": True, "ood": True}
    g.update(gates or {})
    a_m = alpha / m
    cs, cl, cse, cacc = split_flags(cal, a_m, 0.0, thr, min_n)
    ts, tl, tse, _ = split_flags(test, a_m, 0.0, thr, min_n)
    claim = cs & ~(cl & g["leak"]) & ~(cse & g["sel"])
    in_dom = claim & ts & ~(tl & g["leak"]) & ~(tse & g["sel"])
    if ood is None:
        cross = np.zeros_like(in_dom)  # v2.6.2: no OOD evaluated -> cross-domain is never confirmed
    else:
        os_, ol, ose, oacc = split_flags(ood, a_m, C.OOD_NI_MARGIN, thr, min_n)
        ok = os_ & (np.abs(cacc - oacc) <= C.OOD_MAX_SHIFT) & ~(ol & g["leak"]) & ~(ose & g["sel"])
        blocked = ~ok if g["ood"] else np.zeros_like(ok)
        cross = in_dom & ~blocked
    return claim, in_dom, cross


def decide_adaptive(cal, test, m, *, alpha=None, thr=None, min_n=None):
    """EXTENSION. Cal gate at alpha/m (selection); survivors confirmed on test at alpha/|S|.
    FWER <= alpha because the test split is independent of the selection. Arrays have shape (reps, m)."""
    alpha = C.ALPHA if alpha is None else alpha
    thr = C.THR if thr is None else thr
    min_n = C.MIN_CLEAN_N if min_n is None else min_n
    claim, _, _ = decide(cal, test, None, m, alpha=alpha, thr=thr, min_n=min_n, require_ood=False)
    surv = claim.sum(-1)
    out = np.zeros_like(claim)
    kt, nt = np.asarray(test[2]), np.asarray(test[3])
    for s in range(1, m + 1):
        r = surv == s
        if r.any():
            out[r] = claim[r] & stat_pass(kt[r], np.broadcast_to(nt, kt.shape)[r], thr, alpha / s, min_n)
    return claim, out
