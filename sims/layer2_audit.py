#!/usr/bin/env python3
"""Layer 2 audit: LLM-generated executable hypotheses vs CLAIM on HypoBench real tasks.
  python layer2_audit.py score   --resp responses.jsonl --data DATA/real --cache scores_cache
  python layer2_audit.py analyze --resp responses.jsonl --data DATA/real --cache scores_cache --out layer2_out
Protocol: PREREGISTRATION.md (frozen before responses)."""
import argparse, json, os, re, subprocess, sys, tempfile, hashlib
import numpy as np, pandas as pd
from scipy.stats import binom
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
import claim_sim as S, hb_loader as H

SEED = 20261205
TASKS = {
 "persuasive_pairs": dict(kind="pair", cols=("argument_1", "argument_2"), first=lambda l: l == "first", ood="persuasive_pairs_human_gt_ood.json"),
 "headline_binary": dict(kind="pair", cols=("headline_1", "headline_2"), first=lambda l: l.startswith("Headline 1"), ood="headline_binary_ood.json"),
 "retweet": dict(kind="pair", cols=("first_tweet", "second_tweet"), first=lambda l: l == "first", ood="retweet_ood.json"),
 "deceptive_reviews": dict(kind="single", cols=("review_sentence",), first=lambda l: l == "deceptive", ood="ood_hotel_reviews_all.json"),
}
ARMS = ["A_zeroshot", "B_literature", "C_data", "D_lit_data"]

def load_hyps(path):
    out = []
    for l in open(path):
        r = json.loads(l)
        t = re.sub(r"^```(?:json)?\s*|\s*```$", "", r["response_text"].strip())
        task, arm, seed = r["job_id"].split("|")
        for o in json.loads(t):
            out.append(dict(task=task, arm=arm, seed=int(seed), hid=f"{r['job_id']}|{o['id']}", statement=o["statement"], code=o["code"]))
    return out

def load_task(root, task):
    sp = TASKS[task]; d = f"{root}/{task}"
    tr, te = H.load_split(d, "train"), H.load_split(d, "test")
    raw = json.load(open(f"{d}/{sp['ood']}"))
    ood = pd.DataFrame(raw) if isinstance(raw, (dict, list)) else None
    return {"train": tr, "test": te, "ood": ood}

def split_arrays(df, task):
    sp = TASKS[task]; first = df["label"].astype(str).map(sp["first"]).to_numpy()
    if sp["kind"] == "pair":
        a, b = df[sp["cols"][0]].astype(str).tolist(), df[sp["cols"][1]].astype(str).tolist()
    else:
        a, b = df[sp["cols"][0]].astype(str).tolist(), None
    return a, b, first

def all_texts(data, task):
    out = []
    for s in ("train", "test", "ood"):
        a, b, _ = split_arrays(data[s], task); out += a + (b or [])
    return out

def run_score(code, texts, timeout=120):
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/c.py", "w").write(code); json.dump(texts, open(f"{d}/t.json", "w"))
        try:
            r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sandbox_run.py"), f"{d}/c.py", f"{d}/t.json"],
                               capture_output=True, text=True, timeout=timeout)
            if r.returncode != 0: return None, f"exit{r.returncode}"
            return json.loads(r.stdout), "ok"
        except subprocess.TimeoutExpired:
            return None, "timeout"
        except Exception as e:
            return None, "err"

def stage_score(a):
    hyps = load_hyps(a.resp); os.makedirs(a.cache, exist_ok=True)
    data = {t: load_task(a.data, t) for t in TASKS}; texts = {t: all_texts(data[t], t) for t in TASKS}
    n = 0
    for h in hyps:
        f = f"{a.cache}/{hashlib.md5(h['hid'].encode()).hexdigest()}.json"
        if os.path.exists(f): continue
        sc, st = run_score(h["code"], texts[h["task"]])
        json.dump({"hid": h["hid"], "status": st, "scores": sc}, open(f, "w")); n += 1
        if n >= a.limit: break
    done = len([x for x in os.listdir(a.cache)])
    print(f"scored this call: {n}; cache has {done}/{len(hyps)}")

def wc(s): return len(s.split())

def prep_task(data, task):
    """arrays per split: first-wins truth, words_diff, raw score slot indices"""
    info, off = {}, 0
    for s in ("train", "test", "ood"):
        a, b, first = split_arrays(data[task][s], task); n = len(a)
        info[s] = dict(n=n, a=a, b=b, first=first, off=off,
                       wd=(np.array([wc(x) for x in a]) - np.array([wc(x) for x in b])) if b is not None else np.array([wc(x) for x in a]))
        off += n * (2 if b is not None else 1)
    return info

def stage_analyze(a):
    S.load_claim(a.claim_src); os.makedirs(a.out, exist_ok=True)
    hyps = load_hyps(a.resp); data = {t: load_task(a.data, t) for t in TASKS}
    rng = np.random.default_rng(SEED)
    CS, DET = S.CORE["TextLengthSanitizer"], S.CORE["TextPromptShortcutDetector"]()
    rows, val_rows, reason_rows = [], [], []
    comp_rows = []; best_by = {}
    for task in TASKS:
        kind = TASKS[task]["kind"]; info = prep_task(data, task)
        ntest = info["test"]["n"]; perm = rng.permutation(ntest); cal_i, tst_i = np.sort(perm[: ntest // 2]), np.sort(perm[ntest // 2:])
        # tic flags per split row
        flags = {}
        for s in ("train", "test", "ood"):
            i = info[s]; fa = np.asarray(DET.flag_shortcuts(i["a"], i["b"] if i["b"] is not None else [""] * i["n"]), bool)
            flags[s] = np.zeros_like(fa) if getattr(a, "no_tic", False) else fa
        H_t = [h for h in hyps if h["task"] == task]; sc = {}
        for h in H_t:
            f = f"{a.cache}/{hashlib.md5(h['hid'].encode()).hexdigest()}.json"; d = json.load(open(f))
            if d["status"] != "ok":
                val_rows.append(dict(task=task, arm=h["arm"], hid=h["hid"], valid=False, why=d["status"])); continue
            arr = np.array([np.nan if v is None else v for v in d["scores"]], float)
            err = np.isnan(arr).mean()
            if err > 0.01:
                val_rows.append(dict(task=task, arm=h["arm"], hid=h["hid"], valid=False, why=f"errors {err:.2%}")); continue
            val_rows.append(dict(task=task, arm=h["arm"], hid=h["hid"], valid=True, why="ok")); sc[h["hid"]] = np.nan_to_num(arr, nan=0.0)
        hv = [h for h in H_t if h["hid"] in sc]
        # feature matrices
        def feat(s):
            i = info[s]; n = i["n"]; cols = {}
            for h in hv:
                v = sc[h["hid"]]; x = v[i["off"]: i["off"] + n * (2 if kind == "pair" else 1)]
                cols[h["hid"]] = (x[:n] - x[n:]) if kind == "pair" else x
            df = pd.DataFrame(cols); df["words_diff"] = i["wd"]; return df
        F = {s: feat(s) for s in ("train", "test", "ood")}
        hcols = [h["hid"] for h in hv]
        san = CS(("words_diff",)).fit(F["train"], feature_cols=hcols)
        R = {s: san.transform(F[s]) for s in F}
        med_raw = {h: np.median(F["train"][h]) for h in hcols}; med_res = {h: np.median(R["train"][h]) for h in hcols}
        def wins(s, h, resid=True, idx=None):
            i = info[s]; X = (R if resid else F)[s][h].to_numpy(); first = i["first"]
            if idx is not None: X, first = X[idx], first[idx]
            if kind == "pair":
                tie = np.abs(X) < 1e-12; pred = X > 0; w = (pred == first).astype(float); w[tie] = np.nan; return w
            m = (med_res if resid else med_raw)[h]; return ((X > m) == first).astype(float)
        if not hv: continue
        for h in hv:
            w_tr = wins("train", h["hid"]); nn = int((~np.isnan(w_tr)).sum())
            h["train_nn"] = nn
            h["train_acc"] = float(np.nanmean(w_tr)) if nn > 0 else np.nan
            h["tie_rate"] = float(np.isnan(w_tr).mean())
        # pooled stats
        recs = []
        for h in hv:
            hid = h["hid"]; rec = dict(task=task, arm=h["arm"], seed=h["seed"], hid=hid, statement=h["statement"], train_acc=h["train_acc"], tie_rate=h["tie_rate"], train_nn=h["train_nn"])
            for nm, idx, s in (("cal", cal_i, "test"), ("test", tst_i, "test"), ("ood", np.arange(info["ood"]["n"]), "ood")):
                w = wins(s, hid, True, idx); fl = flags[s][idx]; ok = ~np.isnan(w)
                rec[f"{nm}_n_raw"] = int(ok.sum()); rec[f"{nm}_k_raw"] = int(np.nansum(w))
                okc = ok & ~fl; rec[f"{nm}_n_clean"] = int(okc.sum()); rec[f"{nm}_k_clean"] = int(np.nansum(w[okc])); rec[f"{nm}_w"] = np.where(ok, w, np.nan)
            # naive predictor: no sanitizer, pooled cal+test
            wn = np.concatenate([wins("test", hid, False, cal_i), wins("test", hid, False, tst_i)]); wn = wn[~np.isnan(wn)]
            rec["naive_n"], rec["naive_k"] = len(wn), int(wn.sum()); recs.append(rec)
        D = pd.DataFrame(recs)
        # selection: top-3 per call by train accuracy (ties dropped, need >=50 non-tied train pairs)
        D["call"] = D.hid.str.rsplit("|", n=1).str[0]
        eligible = D["train_nn"] >= 50
        D["rank_in_call"] = D[eligible].groupby("call")["train_acc"].rank(ascending=False, method="first")
        D["selected"] = eligible & (D["rank_in_call"] <= 3)
        for arm in ARMS:
            g = D[D.arm == arm]
            for defn, gg in (("strict", g), ("selected", g[g.selected])):
                if len(gg) == 0: continue
                m = len(gg)
                cal = (gg.cal_k_raw.values, gg.cal_n_raw.values, gg.cal_k_clean.values, gg.cal_n_clean.values)
                tst = (gg.test_k_raw.values, gg.test_n_raw.values, gg.test_k_clean.values, gg.test_n_clean.values)
                oo = (gg.ood_k_raw.values, gg.ood_n_raw.values, gg.ood_k_clean.values, gg.ood_n_clean.values)
                cl, ind, cr = S.decide(cal, tst, oo, m, require_ood=True)
                kn, nn = gg.naive_k.values, gg.naive_n.values
                p_ch = np.where(kn > 0, binom.sf(kn - 1, nn, 0.5), 1.0)
                acc_pool = (gg.cal_k_raw.values + gg.test_k_raw.values) / np.maximum(gg.cal_n_raw.values + gg.test_n_raw.values, 1)
                rows.append(dict(task=task, arm=arm, definition=defn, m=m, mean_pooled_acc=float(acc_pool.mean()),
                                 naive_vs_chance=int(((p_ch <= 0.05) & (np.where(nn > 0, kn / np.maximum(nn, 1), 0.0) > 0.5)).sum()), naive_point_gt_055=int((np.where(nn > 0, kn / np.maximum(nn, 1), 0.0) > 0.55).sum()),
                                 claim_cal=int(cl.sum()), claim_in_domain=int(ind.sum()), claim_cross_domain=int(cr.sum()),
                                 ood_fail_among_in_domain=int((ind & ~cr).sum())))
                if defn == "selected":
                    for (_, r), c1, c2, c3 in zip(gg.iterrows(), cl, ind, cr):
                        reason_rows.append(dict(task=task, arm=arm, hid=r.hid, statement=r.statement, pooled_acc=(r.cal_k_raw + r.test_k_raw) / max(r.cal_n_raw + r.test_n_raw, 1),
                                                cal_pass=bool(c1), in_domain=bool(c2), cross_domain=bool(c3), train_acc=r.train_acc))
        # arm comparison (layer 3): best selected hypothesis per arm by train accuracy
        best = {}
        for arm in ARMS:
            g = D[(D.arm == arm)]
            if len(g): best[arm] = g.sort_values("train_acc", ascending=False).iloc[0]
        pairs = [(x, y) for i, x in enumerate(ARMS) for y in ARMS[i + 1:] if x in best and y in best]
        for x, y in pairs:
            bx, by = best[x], best[y]; sp = (x, y) if bx.train_acc >= by.train_acc else (y, x); bx, by = best[sp[0]], best[sp[1]]
            def disc(nm):
                wx, wy = bx[f"{nm}_w"], by[f"{nm}_w"]; ok = ~np.isnan(wx) & ~np.isnan(wy) & (wx != wy); return int(((wx == 1) & ok).sum()), int(ok.sum())
            (kc_, nc_), (kt_, nt_) = disc("cal"), disc("test")
            cl, ind, _ = S.decide((kc_, nc_, kc_, nc_), (kt_, nt_, kt_, nt_), None, len(pairs), require_ood=False)
            acc = lambda b: (b.cal_k_raw + b.test_k_raw) / max(b.cal_n_raw + b.test_n_raw, 1)
            comp_rows.append(dict(task=task, better_on_train=sp[0], other=sp[1], acc_better=round(float(acc(bx)), 3), acc_other=round(float(acc(by)), 3),
                                  discordant_cal=nc_, discordant_test=nt_, win_rate_cal=round(kc_ / max(nc_, 1), 3), win_rate_test=round(kt_ / max(nt_, 1), 3), defensible_difference=bool(ind)))
        D.drop(columns=[c for c in D.columns if c.endswith("_w")]).to_csv(f"{a.out}/hyp_{task}.csv", index=False)
    pd.DataFrame(val_rows).to_csv(f"{a.out}/validity.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{a.out}/yield.csv", index=False)
    pd.DataFrame(reason_rows).to_csv(f"{a.out}/selected_hypotheses.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(f"{a.out}/arm_comparisons.csv", index=False)
    print("done")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["score", "analyze"])
    ap.add_argument("--resp", default=os.path.join(ROOT, "responses", "muse_spark_1_3.jsonl")); ap.add_argument("--data", default=os.path.join(ROOT, "work", "data", "real"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "work", "cache_muse")); ap.add_argument("--out", default="layer2_out")
    ap.add_argument("--no-tic", action="store_true", help="sensitivity analysis: disable the tic filter")
    ap.add_argument("--limit", type=int, default=10**9); ap.add_argument("--claim-src", default=os.path.join(ROOT, "src", "claim_core.py"))
    a = ap.parse_args(); stage_score(a) if a.stage == "score" else stage_analyze(a)
