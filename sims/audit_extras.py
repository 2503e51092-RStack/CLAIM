#!/usr/bin/env python3
"""Numbers quoted in the paper that are not in the main tables: accuracy shares, required pairs, selection-reward
correlation, duplicate counts, arm-comparison power, preregistration checks, tic-filter rates.
Reads work/layer2_{muse,gemini}, work/cache_*, responses/*.jsonl; writes work/extras.json and work/mechanisms_out/arm_comparison_power.csv."""
import os, sys, json, re, hashlib
import numpy as np, pandas as pd
from scipy.stats import binom
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layer2_audit as L
import claim_core as C, claim_fast as F
ROOT = L.ROOT; WORK = os.path.join(ROOT, "work")
MODELS = {"muse": ("Muse", "muse_spark_1_3.jsonl"), "gemini": ("Gemini", "gemini_3_5_flash.jsonl")}
TASKS = ["deceptive_reviews", "persuasive_pairs", "headline_binary", "retweet"]
out = {}

def pw(n, p, m):
    if n < C.MIN_CLEAN_N: return 0.0
    return float(binom.pmf(np.arange(int(n) + 1), int(n), p)[F._table(int(n), C.THR, C.ALPHA / m)].sum())

def need(p, m, target=0.8):
    for N in range(50, 6001, 5):
        if pw(N, p, m) ** 2 >= target and all(pw(n, p, m) ** 2 >= target for n in range(N, N + 20, 5)): return N
    return None

out["required_pairs_per_split"] = {f"m={m}": {str(p): need(p, m) for p in (0.60, 0.62, 0.65, 0.70)} for m in (24, 9)}
arm_rows = []
for key, (name, resp) in MODELS.items():
    d = os.path.join(WORK, f"layer2_{key}"); e = {}
    hyp = {t: pd.read_csv(f"{d}/hyp_{t}.csv") for t in TASKS}
    for t, h in hyp.items(): h["pooled"] = (h.cal_k_raw + h.test_k_raw) / (h.cal_n_raw + h.test_n_raw)
    e["share_above_0.55"] = {t: round(float((h.pooled > 0.55).mean()), 2) for t, h in hyp.items()}
    e["share_at_least_0.60"] = {t: round(float((h.pooled >= 0.60).mean()), 2) for t, h in hyp.items()}
    e["median_pooled_accuracy"] = {t: round(float(h.pooled.median()), 3) for t, h in hyp.items()}
    e["spearman_train_vs_heldout"] = {t: round(float(h[["train_acc", "pooled"]].corr(method="spearman").iloc[0, 1]), 2) for t, h in hyp.items()}
    y = pd.read_csv(f"{d}/yield.csv")
    for dfn in ("strict", "selected"):
        s = y[y.definition == dfn]
        e[f"{dfn}_claim_in_domain"] = int(s.claim_in_domain.sum()); e[f"{dfn}_claim_cross_domain"] = int(s.claim_cross_domain.sum())
        e[f"{dfn}_naive_vs_chance"] = int(s.naive_vs_chance.sum()); e[f"{dfn}_ood_fail"] = int(s.ood_fail_among_in_domain.sum())
        e[f"{dfn}_naive_over_claim"] = round(float(s.naive_vs_chance.sum() / max(s.claim_in_domain.sum(), 1)), 1)
        e[f"{dfn}_by_task_claim"] = {t: int(s[s.task == t].claim_in_domain.sum()) for t in TASKS}
    sc = y[y.definition == "strict"].copy(); sc["frac"] = sc.claim_in_domain / sc.m
    r = sc.loc[sc.frac.idxmax()]; e["P1_max_strict_fraction"] = [round(float(r.frac), 3), r.task, r.arm, int(r.claim_in_domain), int(r.m)]
    # duplicates among generated code, and distinct code among certified
    codes = {h["hid"]: hashlib.md5(re.sub(r"\s+", "", h["code"]).encode()).hexdigest() for h in L.load_hyps(os.path.join(ROOT, "responses", resp))}
    cnt = pd.Series(list(codes.values())).value_counts(); e["exact_duplicate_code_blocks"] = int((cnt - 1).sum())
    sel = pd.read_csv(f"{d}/selected_hypotheses.csv"); cert = sel[sel.cross_domain]
    e["selected_certified"] = int(len(cert)); e["selected_certified_unique_code"] = int(cert.hid.map(codes).nunique())
    # arm comparisons: power
    a = pd.read_csv(f"{d}/arm_comparisons.csv"); a["model"] = name
    for p in (0.60, 0.65, 0.70, 0.75): a[f"power_{int(p*100)}"] = [pw(nc, p, 6) * pw(nt, p, 6) for nc, nt in zip(a.discordant_cal, a.discordant_test)]
    arm_rows.append(a); e["arm_comparisons_defensible"] = int(a.defensible_difference.sum()); e["arm_comparisons_total"] = int(len(a))
    out[key] = e
A = pd.concat(arm_rows, ignore_index=True)
os.makedirs(os.path.join(WORK, "mechanisms_out"), exist_ok=True); A.to_csv(os.path.join(WORK, "mechanisms_out", "arm_comparison_power.csv"), index=False)
out["arm_comparison_power"] = {"comparisons": int(len(A)), "defensible": int(A.defensible_difference.sum()),
    "median_discordant_cal": float(A.discordant_cal.median()), "median_discordant_test": float(A.discordant_test.median()),
    "share_below_50_discordant": round(float(((A.discordant_cal < 50) | (A.discordant_test < 50)).mean()), 2),
    "median_power_at_discordant_win_rate": {str(p): round(float(A[f"power_{int(p*100)}"].median()), 2) for p in (0.60, 0.65, 0.70, 0.75)}}
# Muse: hypotheses with pooled accuracy >= 0.57 and the pairs they would need (m = 24)
rows = []
for t in TASKS:
    h = pd.read_csv(f"{WORK}/layer2_muse/hyp_{t}.csv"); h["pooled"] = (h.cal_k_raw + h.test_k_raw) / (h.cal_n_raw + h.test_n_raw); rows.append(h)
H_ = pd.concat(rows); near = H_[H_.pooled >= 0.57]; nn = near.pooled.round(2).map(lambda p: need(p, 24))
out["muse_hypotheses_ge_0.57"] = {"n": int(len(near)), "median_required_pairs": float(np.nanmedian(nn)), "max_required_pairs": float(np.nanmax(nn)), "share_within_250": round(float((nn <= 250).mean()), 2)}
# tic filter flag rates (rows of the test and OOD files and the training file), computed with the frozen detector
det = C.TextPromptShortcutDetector(); data = {t: L.load_task(os.path.join(WORK, "data", "real"), t) for t in TASKS}; rates = {}
for t in TASKS:
    tot = fl = 0
    for s in ("train", "test", "ood"):
        a_, b_, _ = L.split_arrays(data[t][s], t); f = np.asarray(det.flag_shortcuts(a_, b_ if b_ is not None else [""] * len(a_)), bool); tot += len(f); fl += int(f.sum())
    rates[t] = round(fl / tot, 3)
out["tic_filter_flag_rate_all_rows"] = rates
json.dump(out, open(os.path.join(WORK, "extras.json"), "w"), indent=1, sort_keys=True)
print(json.dumps({k: out[k] for k in ("required_pairs_per_split", "arm_comparison_power", "muse_hypotheses_ge_0.57", "tic_filter_flag_rate_all_rows")}, indent=1))
