#!/usr/bin/env python3
"""Validate, plan and fingerprint a CLAIM client profile.
  python profiles/profile_check.py profiles/client_profile_template.json [--simulate] [--reps 20000]
Exit code 1 if the profile has errors. Warnings do not fail. A profile that changes a reference constant, uses a
non-text domain, clustered units or a judge is reported as NOT VALIDATED until the matching evidence is recorded."""
import argparse, hashlib, json, os, sys
import numpy as np
from scipy.stats import binom
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import claim_core as C, claim_fast as F

REF = {"thr": C.THR, "alpha": C.ALPHA, "min_clean_n": C.MIN_CLEAN_N, "max_difficulty_gap": C.MAX_DIFFICULTY_GAP,
       "ood_max_shift": C.OOD_MAX_SHIFT, "ood_ni_margin": C.OOD_NI_MARGIN}

def fingerprint(profile): return hashlib.sha256(json.dumps(profile, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def power_one(n, p, m, thr, alpha, min_n):
    if n < min_n: return 0.0
    return float(binom.pmf(np.arange(n + 1), n, p)[F._table(int(n), thr, alpha / m)].sum())

def min_pairs(p, m, thr, alpha, min_n, target, cap=6000):
    for n in range(max(min_n, 20), cap + 1, 5):
        if power_one(n, p, m, thr, alpha, min_n) ** 2 >= target and all(power_one(k, p, m, thr, alpha, min_n) ** 2 >= target for k in range(n, n + 20, 5)): return n
    return None

def mde(n, m, thr, alpha, min_n, target):
    for p in np.arange(thr + 0.005, 0.995, 0.0025):
        if power_one(n, p, m, thr, alpha, min_n) ** 2 >= target: return round(float(p), 4)
    return None

def check(profile):
    errors, warnings, notes = [], [], []
    c, d = profile.get("constants", {}), profile.get("design", {})
    for k in ("thr", "alpha", "min_clean_n", "max_difficulty_gap", "ood_max_shift", "ood_ni_margin", "require_ood"):
        if k not in c: errors.append(f"constants.{k} missing")
    if errors: return errors, warnings, notes, {}
    if not (0 < c["thr"] < 1): errors.append("thr must be in (0, 1)")
    if not (0 < c["alpha"] < 1): errors.append("alpha must be in (0, 1)")
    if c["min_clean_n"] < 1: errors.append("min_clean_n must be at least 1")
    if c["ood_ni_margin"] < 0 or c["max_difficulty_gap"] <= 0 or c["ood_max_shift"] <= 0: errors.append("guard limits must be positive (ood_ni_margin non-negative)")
    m = d.get("n_hypotheses_m", 0)
    if not isinstance(m, int) or m < 1: errors.append("design.n_hypotheses_m must be an integer >= 1")
    if not d.get("selection_rule"): errors.append("design.selection_rule must be pre-registered")
    if profile.get("claim", {}).get("tie_rule") not in ("drop",): warnings.append("tie_rule other than 'drop' loses power (Section 4.6): coin flips 30% vs 63% at a 30% tie rate; ties as losses 0%")
    lf = profile.get("leakage_filter", {})
    if not lf.get("label_free", False): errors.append("leakage filter must be label-free")
    if not lf.get("reviewed_on_client_data", False): warnings.append("leakage filter not yet reviewed on the client's text (the reference tic filter flags 8% to 15% of human-written rows)")
    if errors: return errors, warnings, notes, {}
    changed = {k: (REF[k], c[k]) for k in REF if abs(c[k] - REF[k]) > 1e-12}
    ev = profile.get("validation_evidence", {})
    validated = True
    if changed:
        notes.append(f"constants changed from the reference: {changed}")
        if not ev.get("simulations_rerun_for_this_profile"): validated = False; warnings.append("constants changed: rerun the simulations for this profile (use --simulate) and record it")
    if profile.get("domain", "text") != "text":
        validated = False; warnings.append("non-text domain: the length sanitizer and tic filter are text-specific; supply and validate domain-specific confounder and leakage steps (ablations_for_changed_gates)")
        if not ev.get("ablations_for_changed_gates"): warnings.append("no ablation evidence recorded for the replaced gates")
    dep = profile.get("dependence", {})
    if dep.get("clustered") and not dep.get("correction"): errors.append("clustered units need a correction")
    if dep.get("clustered"): notes.append("clustered units: apply the design-effect correction; expect a power cost (Section 4.6)")
    j = profile.get("judge", {})
    if j.get("used") and j.get("gold_audit_items", 0) < 100: warnings.append("a model judge is used: audit it on a gold subset (the paper used 200 items)")
    if d.get("adaptive_test_alpha"): notes.append("adaptive test alpha is a post-hoc extension, not part of the frozen core; report it as such")
    if not ev.get("tests_passed"): warnings.append("tests not recorded as passed for this deployment")
    n = d.get("pairs_per_split_planned"); plan = {}
    if n:
        plan["minimum_detectable_true_win_rate"] = mde(n, m, c["thr"], c["alpha"], c["min_clean_n"], d.get("target_power", 0.8))
        p = d.get("expected_true_win_rate")
        if p:
            plan["power_cal_and_test"] = round(power_one(n, p, m, c["thr"], c["alpha"], c["min_clean_n"]) ** 2, 3)
            plan["pairs_per_split_for_target_power"] = min_pairs(p, m, c["thr"], c["alpha"], c["min_clean_n"], d.get("target_power", 0.8))
            if plan["power_cal_and_test"] < d.get("target_power", 0.8): warnings.append(f"planned {n} pairs per split give {plan['power_cal_and_test']:.0%} power at a true win rate of {p}; about {plan['pairs_per_split_for_target_power']} are needed")
    plan["status"] = "VALIDATED" if validated and not errors else "NOT VALIDATED"
    return errors, warnings, notes, plan

def simulate(profile, reps, seed=1):
    c, d = profile["constants"], profile["design"]; m, n = d["n_hypotheses_m"], d["pairs_per_split_planned"]
    saved = (C.MAX_DIFFICULTY_GAP, C.OOD_MAX_SHIFT, C.OOD_NI_MARGIN)
    C.MAX_DIFFICULTY_GAP, C.OOD_MAX_SHIFT, C.OOD_NI_MARGIN = c["max_difficulty_gap"], c["ood_max_shift"], c["ood_ni_margin"]
    try:
        rng = np.random.default_rng(seed); res = {}
        for label, p in (("all_null_at_threshold", c["thr"]), ("true_effect", d.get("expected_true_win_rate", c["thr"] + 0.1))):
            sp = [(k := rng.binomial(n, p, (reps, m)), n, k, n) for _ in range(3)]
            cl, ind, cr = F.decide(sp[0], sp[1], sp[2], m, alpha=c["alpha"], thr=c["thr"], min_n=c["min_clean_n"], require_ood=c["require_ood"])
            if label.startswith("all"): res[label] = {"family_wise_false_claim": {"cal": float(cl.any(1).mean()), "in_domain": float(ind.any(1).mean()), "cross_domain": float(cr.any(1).mean())}, "alpha": c["alpha"]}
            else: res[label] = {"power_per_hypothesis": {"cal": float(cl.mean()), "in_domain": float(ind.mean()), "cross_domain": float(cr.mean())}, "p": p}
        return res
    finally: C.MAX_DIFFICULTY_GAP, C.OOD_MAX_SHIFT, C.OOD_NI_MARGIN = saved

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("profile"); ap.add_argument("--simulate", action="store_true"); ap.add_argument("--reps", type=int, default=20000); a = ap.parse_args()
    prof = json.load(open(a.profile)); errors, warnings, notes, plan = check(prof)
    print("profile fingerprint:", fingerprint(prof)[:16])
    for tag, items in (("ERROR", errors), ("WARNING", warnings), ("NOTE", notes)):
        for it in items: print(f"{tag}: {it}")
    if plan: print("plan:", json.dumps(plan))
    if a.simulate and not errors: print("simulation:", json.dumps(simulate(prof, a.reps)))
    sys.exit(1 if errors else 0)
