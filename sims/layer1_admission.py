#!/usr/bin/env python3
"""
Layer 1: validate CLAIM on HypoBench synthetic admission / admission_adv variants,
where the ground-truth rule is known.

Bank per variant (M=20 hypotheses, all deterministic, no LLM):
  true     : the ground-truth rule, hand-encoded (single-clause variants only)
  prior    : (adv family only) the intuitive rule math=='A', which is FALSE there
  partial  : (depth_2 only) math-only rule, informative but incomplete (reported, not scored as false)
  null     : rules on distractor columns (independent of the label by construction)
             and random-bit rules; population accuracy is exactly 0.5 on balanced data
Per replicate: fresh cal/test partition of the pooled rows, fresh null draw.

Methods compared on identical data: point estimate, uncorrected exact, Bonferroni,
BH, CLAIM cal gate, CLAIM in-domain (cal+test).  Cross-family OOD test: the normal-family
true rule is evaluated on the adversarial sibling, where the truth is inverted.

Usage: python layer1_admission.py --data /path/to/HypoBench-datasets --out layer1_out
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import claim_sim as S
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

M = 20
VARIANTS = ["level_1/base", "level_2/depth_2", "level_2/distractor_3", "level_2/noise_10",
            "level_3/distractor_6", "level_3/noise_20", "level_4/distractor_10", "level_4/noise_30"]
FAMS = ["admission", "admission_adv"]


def load_pool(root, fam, var):
    d = f"{root}/synthetic/{fam}/{var}"
    dfs = []
    for sp in ("train", "val", "test"):
        p = [f for f in os.listdir(d) if f.endswith(f"_{sp}.json")][0]
        dfs.append(pd.DataFrame(json.load(open(f"{d}/{p}"))))
    df = pd.concat(dfs, ignore_index=True)
    lab = df.columns[-1]
    y = (df[lab] == "admitted").astype(int).to_numpy()
    return df.drop(columns=[lab]), y


def true_rule(df, fam, var):
    m = df["math"]
    if fam == "admission":
        return ((m == "A") & (df["num_publications"] >= 1)) if "depth_2" in var else (m == "A")
    return ((m == "F") & (df["num_publications"] == 0)) if "depth_2" in var else (m == "F")


def relevant_cols(var):
    return ["math", "num_publications"] if "depth_2" in var else ["math"]


def null_library(df, var):
    rules = []
    for c in df.columns:
        if c in relevant_cols(var):
            continue
        s = df[c]
        if s.dtype.kind in "iuf":
            u = sorted(s.unique())
            rules += [(s >= t) for t in u[1:]] + [(s <= t) for t in u[:-1]]
        else:
            rules += [(s == v) for v in sorted(s.unique())]
    return [r.to_numpy() for r in rules]


def build_bank(df, y, fam, var, rng):
    cols, kinds = [], []
    cols.append(true_rule(df, fam, var).to_numpy()); kinds.append("true")
    if fam == "admission_adv":
        cols.append((df["math"] == "A").to_numpy()); kinds.append("prior")
    if "depth_2" in var:
        cols.append((df["math"] == ("A" if fam == "admission" else "F")).to_numpy()); kinds.append("partial")
    lib = null_library(df, var)
    need = M - len(cols)
    pick = rng.permutation(len(lib))[:need] if lib else []
    cols += [lib[i] for i in pick]; kinds += ["null"] * len(pick)
    while len(cols) < M:
        cols.append(rng.random(len(df)) < 0.5); kinds.append("null")
    P = np.stack(cols, 1)
    return P, np.array(kinds)


def run_variant(root, fam, var, Ns, R, rng, thr_floor=0.55):
    df, y = load_pool(root, fam, var)
    maj = max(y.mean(), 1 - y.mean())
    thr = max(thr_floor, maj + 0.05)
    n = len(y)
    rows = []
    P0, kinds0 = build_bank(df, y, fam, var, np.random.default_rng(0))
    true_acc = float((P0[:, 0] == y).mean())
    for N in Ns:
        kc = np.zeros((R, M), int); kt = np.zeros((R, M), int); kinds_all = []
        for r in range(R):
            P, kinds = build_bank(df, y, fam, var, rng)
            idx = rng.permutation(n)
            ic, it = idx[:N], idx[N:2 * N]
            kc[r] = (P[ic] == y[ic, None]).sum(0); kt[r] = (P[it] == y[it, None]).sum(0)
            kinds_all.append(kinds)
        kinds_all = np.array(kinds_all)
        cl, ind, _ = S.decide((kc, N, kc, N), (kt, N, kt, N), None, M, thr=thr, require_ood=False)
        k = kc + kt; nn = 2 * N
        p_thr = np.where(k > 0, binom.sf(k - 1, nn, thr), 1.0)
        p_ch = np.where(k > 0, binom.sf(k - 1, nn, 0.5), 1.0)
        dec = {"point estimate > thr": k / nn > thr,
               "exact test vs chance 0.5, uncorrected": p_ch <= 0.05,
               "exact test vs chance 0.5, Bonferroni": p_ch <= 0.05 / M,
               "exact test, uncorrected": p_thr <= 0.05,
               "exact test, Bonferroni": p_thr <= 0.05 / M,
               "exact test, BH": S._bh(p_thr, 0.05),
               "CLAIM cal gate": cl, "CLAIM in-domain": ind}
        for meth, d in dec.items():
            isnull, istrue = kinds_all == "null", kinds_all == "true"
            fp = (d & isnull)
            rows.append({"family": fam, "variant": var, "N": N, "thr": round(thr, 3), "true_rule_acc": round(true_acc, 3),
                         "method": meth, "sensitivity": float(d[istrue].mean()),
                         "false_claim_per_null": float(fp.sum() / isnull.sum()),
                         "FWER": float(fp.any(1).mean()),
                         "partial_certified": float(d[kinds_all == "partial"].mean()) if (kinds_all == "partial").any() else np.nan,
                         "prior_certified": float(d[kinds_all == "prior"].mean()) if (kinds_all == "prior").any() else np.nan})
    return rows


def run_ood(root, R, rng, N=300):
    out = []
    for var in VARIANTS:
        dfa, ya = load_pool(root, "admission", var)
        dfb, yb = load_pool(root, "admission_adv", var)
        assert list(dfa.columns) == list(dfb.columns), var
        maj = max(ya.mean(), 1 - ya.mean()); thr = max(0.55, maj + 0.05)
        kc = np.zeros((R, M), int); kt = kc.copy(); ko = kc.copy(); kinds_all = []
        for r in range(R):
            P, kinds = build_bank(dfa, ya, "admission", var, rng)
            # same rules evaluated on the adversarial sibling: rebuild with identical column logic
            lib_seed = rng.integers(1 << 31)
            Pa, kinds_a = build_bank(dfa, ya, "admission", var, np.random.default_rng(lib_seed))
            Pb, kinds_b = build_bank(dfb, yb, "admission", var, np.random.default_rng(lib_seed))
            idx = rng.permutation(len(ya)); ic, it = idx[:N], idx[N:2 * N]
            io = rng.permutation(len(yb))[:N]
            kc[r] = (Pa[ic] == ya[ic, None]).sum(0); kt[r] = (Pa[it] == ya[it, None]).sum(0)
            ko[r] = (Pb[io] == yb[io, None]).sum(0); kinds_all.append(kinds_a)
        kinds_all = np.array(kinds_all)
        cl, ind, cross = S.decide((kc, N, kc, N), (kt, N, kt, N), (ko, N, ko, N), M, thr=thr, require_ood=True)
        t, nl = kinds_all == "true", kinds_all == "null"
        out.append({"variant": var, "in_domain_true_certified": float(ind[t].mean()),
                    "cross_domain_true_certified": float(cross[t].mean()),
                    "ood_true_rule_acc": float(ko[t].mean() / N),
                    "in_domain_FWER": float((ind & nl).any(1).mean()),
                    "cross_domain_FWER": float((cross & nl).any(1).mean())})
    return pd.DataFrame(out)


def figures(D, O, outdir):
    d = D[D.method.isin(["CLAIM in-domain", "exact test, uncorrected"])]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    s = D[(D.method == "CLAIM in-domain") & (D.family == "admission") & D.variant.str.contains("noise|base")]
    for var, g in s.groupby("variant"):
        ax[0].plot(g.N, g.sensitivity, marker="o", label=f"{var} (rule acc {g.true_rule_acc.iloc[0]})")
    ax[0].set_xscale("log"); ax[0].set_xlabel("pairs per split"); ax[0].set_ylabel("true rule certified")
    ax[0].set_title("CLAIM sensitivity vs label noise"); ax[0].legend(fontsize=7)
    s = D[D.N == 300].groupby("method")[["FWER"]].mean().reindex(
        ["point estimate > thr", "exact test vs chance 0.5, uncorrected", "exact test vs chance 0.5, Bonferroni", "exact test, uncorrected", "exact test, Bonferroni", "exact test, BH", "CLAIM cal gate", "CLAIM in-domain"])
    ax[1].barh(s.index[::-1], s.FWER.values[::-1]); ax[1].axvline(0.05, color="k", ls="--", lw=1)
    ax[1].set_xlabel("P(at least one false claim among 19 nulls)"); ax[1].set_title("Specificity, 300 pairs/split, mean over variants")
    fig.tight_layout(); fig.savefig(f"{outdir}/figL1_validation.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", default="layer1_out")
    ap.add_argument("--reps", type=int, default=300); ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--claim-src", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "claim_core.py"))
    a = ap.parse_args()
    S.load_claim(a.claim_src); os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = []
    for fam in FAMS:
        for var in VARIANTS:
            rows += run_variant(a.data, fam, var, (50, 100, 200, 300), a.reps, rng)
    D = pd.DataFrame(rows); D.to_csv(f"{a.out}/L1_validation.csv", index=False)
    O = run_ood(a.data, a.reps, rng); O.to_csv(f"{a.out}/L1_cross_family_ood.csv", index=False)
    figures(D, O, a.out)
    print("done", D.shape, O.shape)


if __name__ == "__main__":
    main()
