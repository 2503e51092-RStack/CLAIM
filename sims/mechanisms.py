#!/usr/bin/env python3
"""Group certified hypotheses into distinct mechanisms by agreement of their scores on the test rows
(Spearman rho >= RHO, average linkage). Exploratory; reports sensitivity to RHO."""
import sys, os, json, hashlib
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layer2_audit as L
ROOT = L.ROOT
WORK = os.path.join(ROOT, "work")

RUNS = {"Muse": dict(resp=None, cache=os.path.join(WORK, "cache_muse"), sel="layer2_muse/selected_hypotheses.csv"),
        "Gemini": dict(resp=None, cache=os.path.join(WORK, "cache_gemini"), sel="layer2_gemini/selected_hypotheses.csv")}
DATA = os.path.join(WORK, "data", "real")

def feats(run, task, hids, info, kind):
    cache = RUNS[run]["cache"]; i = info["test"]; n = i["n"]; out = {}
    for h in hids:
        d = json.load(open(f"{cache}/{hashlib.md5(h.encode()).hexdigest()}.json"))
        v = np.nan_to_num(np.array([np.nan if x is None else x for x in d["scores"]], float))
        x = v[i["off"]: i["off"] + n * (2 if kind == "pair" else 1)]
        out[h] = (x[:n] - x[n:]) if kind == "pair" else x
    return out

def run(rho_cut=0.7):
    rows = []
    for task in L.TASKS:
        kind = L.TASKS[task]["kind"]; info = L.prep_task({task: L.load_task(DATA, task)}, task)
        recs = []
        for run_name, cfg in RUNS.items():
            s = pd.read_csv(cfg["sel"]); s = s[(s.task == task) & s.cross_domain]
            f = feats(run_name, task, s.hid.tolist(), info, kind)
            for _, r in s.iterrows():
                recs.append(dict(run=run_name, hid=r.hid, arm=r.arm, statement=r.statement, acc=r.pooled_acc, x=f[r.hid]))
        if not recs: continue
        X = np.array([r["x"] for r in recs]); n = len(recs)
        if n == 1: cl = np.array([1])
        else:
            rho = np.array(spearmanr(X.T).statistic if n > 2 else [[1, spearmanr(X[0], X[1]).statistic], [spearmanr(X[0], X[1]).statistic, 1]])
            rho = np.nan_to_num(rho, nan=0.0); np.fill_diagonal(rho, 1.0)
            D = np.clip(1 - rho, 0, 2); D = (D + D.T) / 2; np.fill_diagonal(D, 0)
            cl = fcluster(linkage(squareform(D, checks=False), "average"), 1 - rho_cut, "distance")
        for r, c in zip(recs, cl): r["cluster"] = f"{task}#{c}"; r.pop("x")
        rows += recs
    return pd.DataFrame(rows)

if __name__ == "__main__":
    os.chdir(WORK); os.makedirs("mechanisms_out", exist_ok=True)
    sens = []
    for cut in (0.5, 0.7, 0.9):
        d = run(cut); sens.append((cut, d.cluster.nunique(), len(d)))
        if cut == 0.7: d.to_csv("mechanisms_out/certified_with_cluster.csv", index=False)
    print("certified hypotheses and distinct clusters by rho cutoff:", sens)
    d = pd.read_csv("mechanisms_out/certified_with_cluster.csv")
    g = d.groupby("cluster").agg(task=("cluster", lambda x: x.iloc[0].split("#")[0]), n=("hid", "size"), muse=("run", lambda x: (x == "Muse").sum()), gemini=("run", lambda x: (x == "Gemini").sum()),
                                 arms=("arm", lambda x: "".join(sorted({a[0] for a in x}))), acc_min=("acc", "min"), acc_max=("acc", "max"))
    rep = d.sort_values("acc", ascending=False).groupby("cluster").first().statement.str.replace(r"\s+", " ", regex=True).str[:150]
    g["example_statement"] = rep; g = g.sort_values(["task", "n"], ascending=[True, False]); g.to_csv("mechanisms_out/mechanisms.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 150)
    print(g.round(3).to_string())
