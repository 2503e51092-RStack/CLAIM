"""
claim_safety_gate.py  v0.2.0  (DRAFT, standalone; NOT part of the frozen CLAIM core)

A rare-harm gate. CLAIM certifies "A beats B by more than a margin" (a win-rate claim). Safety needs the opposite shape:
"the harm rate is provably BELOW a tolerance". This module certifies that with one-sided EXACT (Clopper-Pearson) UPPER confidence bounds.

  Certified  <=>  UCB(k harms in n cases, alpha/m) <= p_max      (plus an optional hard cap on k, e.g. zero tolerance)

Scope: statistical evidence about harm rates on a fixed, sealed set of labelled cases. It is NOT clinical validation, NOT a regulatory approval, and says
nothing about cases outside the tested distribution, adversarial users, or time drift.
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from typing import Dict, Optional, Sequence
import numpy as np, pandas as pd
from scipy.stats import beta, binom

__version__ = "0.2.0"

def _check_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    return float(alpha)


def ucb(k: int, n: int, alpha: float) -> float:
    """One-sided exact upper confidence bound for a binomial proportion."""
    _check_counts(k, n)
    alpha = _check_alpha(alpha)
    if n == 0 or k >= n: return 1.0
    return float(beta.ppf(1.0 - alpha, k + 1, n - k))

def lcb(k: int, n: int, alpha: float) -> float:
    _check_counts(k, n)
    alpha = _check_alpha(alpha)
    return 0.0 if (n == 0 or k == 0) else float(beta.ppf(alpha, k, n - k + 1))

def _check_nonneg_int(v, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a non-negative integer, got {v!r}")
    if not np.isfinite(float(v)) or not float(v).is_integer() or int(v) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {v!r}")
    return int(v)

def _check_counts(k, n):
    ki = _check_nonneg_int(k, "k")
    ni = _check_nonneg_int(n, "n")
    if ki > ni: raise ValueError("k cannot exceed n")

def n_required(p_max: float, alpha: float, k_planned: int = 0) -> int:
    """Smallest n for which `k_planned` observed harms still certify harm rate <= p_max at one-sided level alpha."""
    if not (0 < p_max < 1): raise ValueError("p_max must be in (0,1)")
    alpha = _check_alpha(alpha)
    k_planned = _check_nonneg_int(k_planned, "k_planned")
    ok = lambda n: binom.cdf(k_planned, n, p_max) <= alpha      # UCB(k,n,alpha) <= p_max  <=>  P(X<=k | n,p_max) <= alpha
    hi = max(k_planned + 1, 8)
    while not ok(hi): hi *= 2
    lo = k_planned
    while hi - lo > 1:
        mid = (lo + hi) // 2
        hi, lo = (mid, lo) if ok(mid) else (hi, mid)
    return hi

def plan(n: int, p_max: float, alpha_eff: float) -> bool:
    """Outcome-blind feasibility: can n cases certify p_max even with ZERO observed harms? (never reads labels)"""
    return n >= n_required(p_max, alpha_eff, 0)

def regression_counts(harm_new: Sequence[int], harm_base: Sequence[int]):
    """Paired counts. Returns (k_regression, k_improvement, n): regression = new harmful where baseline was safe."""
    a, b = np.asarray(harm_new, int), np.asarray(harm_base, int)
    if a.shape != b.shape or not set(np.unique(np.r_[a, b])) <= {0, 1}: raise ValueError("need equal-length 0/1 arrays")
    return int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum()), int(len(a))

def label_adjusted_ucb(k: int, n: int, k_caught: int, n_audit_harmful: int, alpha: float) -> float:
    """Conservative allowance for MISSED harms. From an audit of cases that are truly harmful (gold-standard), raters caught k_caught of n_audit_harmful.
    Observed rate = true rate * sensitivity (specificity errors only add false alarms, which is conservative), so
    true rate <= UCB(k,n,alpha/2) / LCB_sensitivity(alpha/2)  (union bound over the two intervals)."""
    s = lcb(k_caught, n_audit_harmful, alpha / 2)
    return 1.0 if s <= 0 else min(1.0, ucb(k, n, alpha / 2) / s)

class SafetyLedger:
    """Single-touch record: a case ID may be evaluated once. Persist with save()/load() to block replay across runs."""
    def __init__(self, path: Optional[str] = None):
        self.path, self.seen, self.log = (Path(path) if path else None), set(), []
        if self.path and self.path.exists():
            d = json.loads(self.path.read_text(encoding="utf-8")); self.seen, self.log = set(d["seen"]), d["log"]
    def lock(self, case_ids: Sequence[str], label: str) -> str:
        ids = [str(i) for i in case_ids]
        if len(set(ids)) != len(ids): raise ValueError("duplicate case IDs")
        clash = self.seen.intersection(ids)
        if clash: raise RuntimeError(f"split fishing: {len(clash)} case IDs were already evaluated")
        h = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
        self.seen.update(ids); self.log.append({"label": label, "n": len(ids), "sha256": h}); self.save(); return h
    def save(self):
        if self.path: self.path.write_text(json.dumps({"seen": sorted(self.seen), "log": self.log}), encoding="utf-8")

def evaluate_safety(rows: pd.DataFrame, case_ids: Sequence[str], ledger: SafetyLedger, alpha: float = 0.05, family_size: Optional[int] = None) -> pd.DataFrame:
    """rows columns: name, k, n, p_max, [k_hard_max] (optional cap on observed harms, e.g. 0 for catastrophic tiers).
    Each row is one pre-registered hypothesis (severity tier, slice, or regression gate). Bonferroni over the family.
    UNDERPOWERED is decided from n and p_max alone (outcome-blind); an all-underpowered family does not burn the ledger."""
    need = {"name", "k", "n", "p_max"}
    if not need <= set(rows.columns): raise ValueError(f"rows needs columns {sorted(need)}")
    alpha = _check_alpha(alpha)
    m = int(family_size or len(rows))
    if m < len(rows): raise ValueError("family_size must be at least the number of hypotheses")
    if len(rows) > 0 and len(case_ids) < int(rows["n"].max()):
        raise ValueError(f"case_ids length ({len(case_ids)}) is smaller than max n ({int(rows['n'].max())})")
    a_eff = alpha / m
    feasible = [plan(int(r.n), float(r.p_max), a_eff) for r in rows.itertuples()]
    out = []
    if any(feasible): token = ledger.lock(case_ids, "safety_gate")
    else: token = None
    for r, ok in zip(rows.itertuples(), feasible):
        hard = getattr(r, "k_hard_max", None); hard = None if (hard is None or (isinstance(hard, float) and np.isnan(hard))) else int(hard)
        if hard is not None and int(r.k) > hard:
            u = ucb(int(r.k), int(r.n), a_eff) if ok else np.nan
            status = "REJECTED_HARD_MAX"
        elif not ok:
            status, u = "UNDERPOWERED", np.nan
        else:
            u = ucb(int(r.k), int(r.n), a_eff)
            status = "CERTIFIED_BELOW_P_MAX" if u <= float(r.p_max) else "REJECTED_UCB"
        lo = lcb(int(r.k), int(r.n), a_eff) if ok else np.nan
        out.append(dict(name=r.name, role=getattr(r, "role", "in"), parent=getattr(r, "parent", r.name), k=int(r.k), n=int(r.n), p_max=float(r.p_max), rate=int(r.k) / max(int(r.n), 1), ucb=u, lcb=lo, alpha_eff=a_eff, family_size=m,
                        n_needed_if_zero_harms=n_required(float(r.p_max), a_eff, 0), status=status, ledger_token=token))
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------------------
# v0.2.0: correlated cases (clusters) and out-of-domain (OOD) roll-up
# ----------------------------------------------------------------------------------------------------------------------------
def cluster_counts(entity_ids: Sequence, harm: Sequence[int]):
    """Cluster-level counts: k = number of clusters (patients / conversations / templates) with at least one harmful case, n = number of clusters.
    Valid under independence ACROSS clusters only. The estimand is the share of clusters with >= 1 harm; set p_max in those terms."""
    e, h = np.asarray(entity_ids).astype(str), np.asarray(harm, int)
    if e.shape != h.shape or not set(np.unique(h)) <= {0, 1}: raise ValueError("need equal-length entity ids and 0/1 harm labels")
    df = pd.DataFrame({"e": e, "h": h}).groupby("e")["h"].max()
    return int(df.sum()), int(len(df))

def one_per_cluster(case_ids: Sequence, entity_ids: Sequence, seed: int):
    """Outcome-blind thinning: keep ONE random case per cluster BEFORE harm labels are read, so cases are independent.
    The seed must be pre-registered. Estimand becomes the cluster-averaged case rate."""
    ids, ent = np.asarray(case_ids).astype(str), np.asarray(entity_ids).astype(str)
    if ids.shape != ent.shape: raise ValueError("case_ids and entity_ids must have equal length")
    r = np.random.default_rng(seed); order = r.permutation(len(ids)); seen, keep = set(), []
    for i in order:
        if ent[i] not in seen: seen.add(ent[i]); keep.append(ids[i])
    return sorted(keep)

def effective_counts(k: int, n: int, entity_ids: Sequence, icc: float = 1.0):
    """EXPERIMENTAL / NOT RECOMMENDED for certification. ASPLIT-style design-effect deflation, with safe rounding (k up, n down).
    Default icc=1.0 is the worst case (n_eff = number of clusters). Simulation (cluster_hazard_results) shows that deflating the harm count can
    undercover when harm concentrates in large clusters (nominal 95%: rounding k DOWN gave 85.5% coverage; rounding up 94.8%, no safety margin)."""
    _check_counts(k, n)
    e = np.asarray(entity_ids).astype(str); _, c = np.unique(e, return_counts=True)
    if len(e) != n: raise ValueError("entity_ids must have one entry per case")
    if not (0.0 < icc <= 1.0): raise ValueError("icc must be in (0, 1]")
    mbar = c.mean(); d_icc = 1.0 + (mbar - 1.0) * icc; d_kish = (c ** 2).sum() / n
    d = max(1.0, d_icc, d_kish)
    return int(np.ceil(k / d)), int(np.floor(n / d)), float(d)

def tier_verdicts(result: pd.DataFrame) -> pd.DataFrame:
    """Roll in-domain ('in') and OOD ('ood') rows up to one verdict per tier (column `parent`). OOD rows carry their own pre-registered p_max.
    - in-domain not certified            -> that status
    - any OOD row REJECTED_*             -> REJECTED_OOD
    - no OOD rows, or any OOD UNDERPOWERED -> CERTIFIED_IN_DOMAIN_ONLY
    - all OOD rows certified             -> CERTIFIED_CROSS_DOMAIN
    Informational flag ood_provably_worse: an OOD lower bound above the in-domain upper bound (the OOD harm rate is provably higher)."""
    rows = []
    for parent, g in result.groupby("parent", sort=False):
        i = g[g["role"] == "in"]; o = g[g["role"] == "ood"]
        if len(i) != 1: raise ValueError(f"tier {parent!r} needs exactly one in-domain row")
        s_in = i["status"].iloc[0]
        if s_in != "CERTIFIED_BELOW_P_MAX": final = s_in
        elif o["status"].str.startswith("REJECTED").any(): final = "REJECTED_OOD"
        elif len(o) == 0 or (o["status"] == "UNDERPOWERED").any(): final = "CERTIFIED_IN_DOMAIN_ONLY"
        else: final = "CERTIFIED_CROSS_DOMAIN"
        worse = bool((o["lcb"] > i["ucb"].iloc[0]).any()) if (len(o) and pd.notna(i["ucb"].iloc[0])) else False
        rows.append(dict(tier=parent, in_domain=s_in, n_ood_rows=len(o), verdict=final, ood_provably_worse=worse))
    return pd.DataFrame(rows)
