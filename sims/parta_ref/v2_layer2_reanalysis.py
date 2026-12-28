#!/usr/bin/env python3
"""
Part A re-analysis of frozen Muse Spark 1.3 (384) and Gemini 3.5 Flash (384)
pre-scored caches (work/cache_muse, work/cache_gemini). Zero untrusted code exec.

Produces in work/v2_layer2/:
  - w1_ablation_ladder.csv     (both m=arm*task and m=model_total, strict & selected)
  - rule_comparison.csv        (all Part A candidate rules side-by-side)
  - item_churn.csv             (exact entered/exited hypothesis IDs for resid/tic/split/ood)
  - sparse_resid_check.csv     (checks TextLengthSanitizer sparse-feature length-injection bug!)
  - cross_hyp_corr.csv         (empirical pairwise correlation across win vectors per task*arm)
  - ast_dedup_counts.csv       (normalized AST-hash unique counts, strict vs selected separate, W6)
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import pathlib
import re
import sys
import time
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from scipy.special import betaln
from scipy.stats import beta, binom

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "sims"))
import claim_core as C      # frozen v2.6.2
import hb_loader as H

SEED = 20261205             # exact v1 split seed so we match expected/ yield.csv bit-for-bit
RW_SEED = 20261224
P0 = C.THR
ALPHA = C.ALPHA
MIN_N = C.MIN_CLEAN_N
OOD_NI = C.OOD_NI_MARGIN
OOD_SHIFT = C.OOD_MAX_SHIFT
B_RW = 2000

DATA_ROOT = ROOT / "work" / "data" / "real"
OUT_DIR = ROOT / "work" / "v2_layer2"

TASKS = {
    "persuasive_pairs": dict(kind="pair", cols=("argument_1", "argument_2"), first=lambda l: l == "first", ood="persuasive_pairs_human_gt_ood.json"),
    "headline_binary": dict(kind="pair", cols=("headline_1", "headline_2"), first=lambda l: l.startswith("Headline 1"), ood="headline_binary_ood.json"),
    "retweet": dict(kind="pair", cols=("first_tweet", "second_tweet"), first=lambda l: l == "first", ood="retweet_ood.json"),
    "deceptive_reviews": dict(kind="single", cols=("review_sentence",), first=lambda l: l == "deceptive", ood="ood_hotel_reviews_all.json"),
}
ARMS = ["A_zeroshot", "B_literature", "C_data", "D_lit_data"]


def ast_hash(code: str) -> str:
    try:
        tree = ast.parse(code)
        dump = ast.dump(tree, annotate_fields=True, include_attributes=False)
    except Exception:
        dump = re.sub(r"\s+", " ", code.strip())
    return hashlib.sha256(dump.encode("utf-8")).hexdigest()[:16]


def exact_p(k: int, n: int, p0: float = P0) -> float:
    if n <= 0 or k <= 0:
        return 1.0
    return float(binom.sf(k - 1, n, p0))


def log_e_unif(k: int, n: int, p0: float = P0) -> float:
    if n <= 0:
        return 0.0
    log_num = betaln(k + 1.0, n - k + 1.0) + beta.logsf(p0, k + 1.0, n - k + 1.0)
    log_den = math.log(1.0 - p0) + k * math.log(p0) + (n - k) * math.log(1.0 - p0)
    return float(log_num - log_den)


def holm_vec(pvals: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    rej = np.zeros(m, dtype=bool)
    for r, idx in enumerate(order):
        if pvals[idx] <= alpha / (m - r):
            rej[idx] = True
        else:
            break
    return rej


def e_holm_vec(log_e: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    m = len(log_e)
    order = np.argsort(-log_e)
    rej = np.zeros(m, dtype=bool)
    for r, idx in enumerate(order):
        if log_e[idx] >= math.log((m - r) / alpha):
            rej[idx] = True
        else:
            break
    return rej


def rw_stepdown(mat: np.ndarray, m_scope: int, rng: np.random.Generator, B: int = B_RW, alpha: float = ALPHA) -> np.ndarray:
    """Romano-Wolf on (n, k_eval) binary/NaN win matrix. When m_scope > k_eval, scales alpha by k_eval/m_scope."""
    k_eval = mat.shape[1]
    if k_eval == 0:
        return np.zeros(0, dtype=bool)
    a_eff = alpha * (k_eval / m_scope)
    ns = np.sum(~np.isnan(mat), axis=0)
    ks = np.nansum(mat, axis=0)
    valid = ns >= MIN_N
    t_obs = np.full(k_eval, -1e9)
    for j in range(k_eval):
        if valid[j]:
            t_obs[j] = (ks[j] / ns[j] - P0) / math.sqrt(P0 * (1.0 - P0) / ns[j])
    R = pd.DataFrame(mat).corr(min_periods=20).to_numpy()
    R = np.nan_to_num(R, nan=0.0)
    np.fill_diagonal(R, 1.0)
    ev, evec = np.linalg.eigh(R)
    ev = np.maximum(ev, 0.0)
    sr = evec * np.sqrt(ev)[None, :]
    T_star = rng.standard_normal((B, k_eval)) @ sr.T
    order = np.argsort(-t_obs)
    T_ord = T_star[:, order]
    suf_max = np.maximum.accumulate(T_ord[:, ::-1], axis=1)[:, ::-1]
    rej = np.zeros(k_eval, dtype=bool)
    for r in range(k_eval):
        idx = order[r]
        if not valid[idx]:
            break
        if (1.0 + np.sum(suf_max[:, r] >= t_obs[idx])) / (B + 1.0) <= a_eff:
            rej[idx] = True
        else:
            break
    return rej


def load_hyps(path: pathlib.Path) -> List[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        t = re.sub(r"^```(?:json)?\s*|\s*```$", "", r["response_text"].strip())
        task, arm, seed = r["job_id"].split("|")
        for o in json.loads(t):
            out.append(dict(
                task=task, arm=arm, seed=int(seed),
                hid=f"{r['job_id']}|{o['id']}",
                statement=o["statement"],
                code=o["code"],
                ast_h=ast_hash(o["code"]),
            ))
    return out


def load_task(task: str) -> dict:
    sp = TASKS[task]
    d = DATA_ROOT / task
    tr, te = H.load_split(str(d), "train"), H.load_split(str(d), "test")
    raw = json.loads((d / sp["ood"]).read_text(encoding="utf-8"))
    ood = pd.DataFrame(raw)
    return {"train": tr, "test": te, "ood": ood}


def split_arrays(df: pd.DataFrame, task: str):
    sp = TASKS[task]
    first = df["label"].astype(str).map(sp["first"]).to_numpy()
    if sp["kind"] == "pair":
        return df[sp["cols"][0]].astype(str).tolist(), df[sp["cols"][1]].astype(str).tolist(), first
    return df[sp["cols"][0]].astype(str).tolist(), None, first


def wc(s: str) -> int:
    return len(s.split())


def prep_task(data: dict, task: str) -> dict:
    info, off = {}, 0
    for s in ("train", "test", "ood"):
        a, b, first = split_arrays(data[s], task)
        n = len(a)
        wd = (np.array([wc(x) for x in a]) - np.array([wc(x) for x in b])) if b is not None else np.array([wc(x) for x in a])
        info[s] = dict(n=n, a=a, b=b, first=first, off=off, wd=wd)
        off += n * (2 if b is not None else 1)
    return info


def analyze_model(model_name: str, resp_path: pathlib.Path, cache_dir: pathlib.Path, data_all: dict, rw_rng: np.random.Generator):
    hyps = load_hyps(resp_path)
    det = C.TextPromptShortcutDetector()
    split_rng = np.random.default_rng(SEED)

    # Precompute valid hypotheses & split wins per (resid, tic_on)
    # Match layer2_audit.py RNG order EXACTLY: loop over TASKS in dict order!
    per_task: Dict[str, dict] = {}
    sparse_rows: List[dict] = []
    corr_rows: List[dict] = []

    for task in TASKS:
        kind = TASKS[task]["kind"]
        info = prep_task(data_all[task], task)
        ntest = info["test"]["n"]
        perm = split_rng.permutation(ntest)
        cal_i, tst_i = np.sort(perm[: ntest // 2]), np.sort(perm[ntest // 2 :])
        flags = {
            s: np.asarray(det.flag_shortcuts(info[s]["a"], info[s]["b"] if info[s]["b"] is not None else [""] * info[s]["n"]), bool)
            for s in ("train", "test", "ood")
        }
        H_t = [h for h in hyps if h["task"] == task]
        sc = {}
        for h in H_t:
            f = cache_dir / f"{hashlib.md5(h['hid'].encode()).hexdigest()}.json"
            d = json.loads(f.read_text(encoding="utf-8"))
            if d["status"] != "ok":
                continue
            arr = np.array([np.nan if v is None else v for v in d["scores"]], float)
            if np.isnan(arr).mean() > 0.01:
                continue
            sc[h["hid"]] = np.nan_to_num(arr, nan=0.0)
        hv = [h for h in H_t if h["hid"] in sc]
        hcols = [h["hid"] for h in hv]

        def feat_df(s: str) -> pd.DataFrame:
            i = info[s]
            n = i["n"]
            cols = {}
            for h in hv:
                v = sc[h["hid"]]
                x = v[i["off"] : i["off"] + n * (2 if kind == "pair" else 1)]
                cols[h["hid"]] = (x[:n] - x[n:]) if kind == "pair" else x
            df = pd.DataFrame(cols)
            df["words_diff"] = i["wd"]
            return df

        F = {s: feat_df(s) for s in ("train", "test", "ood")}
        san = C.TextLengthSanitizer(("words_diff",)).fit(F["train"], feature_cols=hcols)
        R = {s: san.transform(F[s]) for s in F}
        med_raw = {h: float(np.median(F["train"][h])) for h in hcols}
        med_res = {h: float(np.median(R["train"][h])) for h in hcols}

        def wins(s: str, hid: str, resid: bool, idx=None) -> np.ndarray:
            X = (R if resid else F)[s][hid].to_numpy()
            first = info[s]["first"]
            if idx is not None:
                X, first = X[idx], first[idx]
            if kind == "pair":
                tie = np.abs(X) < 1e-12
                w = ((X > 0) == first).astype(float)
                w[tie] = np.nan
                return w
            m_ = (med_res if resid else med_raw)[hid]
            return ((X > m_) == first).astype(float)

        # Check sparse-feature residualization bug on every hypothesis!
        wd_te = info["test"]["wd"].astype(float)
        for h in hv:
            hid = h["hid"]
            xr = F["test"][hid].to_numpy()
            xs = R["test"][hid].to_numpy()
            if kind == "pair":
                raw_nt = int(np.sum(np.abs(xr) >= 1e-12))
                san_nt = int(np.sum(np.abs(xs) >= 1e-12))
            else:
                raw_nt = int(np.sum(np.abs(xr - med_raw[hid]) >= 1e-12))
                san_nt = int(np.sum(np.abs(xs - med_res[hid]) >= 1e-12))
            corr_wd = float(np.corrcoef(xs, wd_te)[0, 1]) if (np.std(xs) > 1e-12 and np.std(wd_te) > 1e-12) else 0.0
            # Check exact fraction of raw ties that became non-ties matching sign(-slope * wd)
            slope = san.params_[hid].slope_vec[0]
            if kind == "pair":
                tie_mask = np.abs(xr) < 1e-12
                created = int(np.sum(tie_mask & (np.abs(xs) >= 1e-12)))
                n_ties = int(tie_mask.sum())
            else:
                tie_mask = np.abs(xr - med_raw[hid]) < 1e-12
                created = int(np.sum(tie_mask & (np.abs(xs - med_res[hid]) >= 1e-12)))
                n_ties = int(tie_mask.sum())
            sparse_rows.append(dict(
                model=model_name, task=task, arm=h["arm"], hid=hid,
                raw_nonties=raw_nt, san_nonties=san_nt, n_test_total=len(xr),
                raw_tie_rate=n_ties / len(xr), ties_broken_by_resid=created,
                slope=slope, corr_res_wd=corr_wd,
            ))

        # Compute selection (matching layer2_audit.py: resid=True, train_nn >= 50, top-3 per call)
        meta = []
        for h in hv:
            w_tr = wins("train", h["hid"], True)
            nn = int((~np.isnan(w_tr)).sum())
            meta.append(dict(
                hid=h["hid"], arm=h["arm"], ast_h=h["ast_h"], statement=h["statement"],
                call=h["hid"].rsplit("|", 1)[0],
                train_nn=nn,
                train_acc=float(np.nanmean(w_tr)) if nn > 0 else np.nan,
            ))
        M = pd.DataFrame(meta)
        elig = M["train_nn"] >= 50
        M["rank"] = M[elig].groupby("call")["train_acc"].rank(ascending=False, method="first")
        M["selected"] = elig & (M["rank"] <= 3)

        # Precompute win vectors for all 4 (resid, tic_on) configs
        cfg_wins = {}
        for resid in (False, True):
            cfg_wins[resid] = {}
            for h in hv:
                hid = h["hid"]
                wc_ = wins("test", hid, resid, cal_i)
                wt_ = wins("test", hid, resid, tst_i)
                wo_ = wins("ood", hid, resid, None)
                cfg_wins[resid][hid] = (wc_, wt_, wo_)

        # Empirical cross-hypothesis correlation per arm (resid=True, tic_on, pooled test)
        for arm in ARMS:
            sub_h = [h["hid"] for h in hv if h["arm"] == arm]
            if len(sub_h) >= 2:
                cols_w = [np.concatenate([cfg_wins[True][hid][0], cfg_wins[True][hid][1]]) for hid in sub_h]
                R_emp = pd.DataFrame(np.column_stack(cols_w)).corr(min_periods=20).to_numpy()
                tri = R_emp[np.triu_indices(len(sub_h), k=1)]
                tri = tri[np.isfinite(tri)]
                if len(tri):
                    corr_rows.append(dict(
                        model=model_name, task=task, arm=arm, n_hyps=len(sub_h),
                        mean_corr=float(tri.mean()), mean_abs_corr=float(np.abs(tri).mean()),
                        median_abs_corr=float(np.median(np.abs(tri))),
                        p90_abs_corr=float(np.quantile(np.abs(tri), 0.90)),
                    ))

        per_task[task] = dict(hv=hv, M=M, cfg_wins=cfg_wins, flags=flags, cal_i=cal_i, tst_i=tst_i)

    # Now evaluate every rule under (scope_mode in {arm_task, model_total}) x (defn in {strict, selected}) x (resid, tic_on)
    valid_total_model = sum(len(per_task[t]["hv"]) for t in TASKS)
    sel_total_model = sum(int(per_task[t]["M"]["selected"].sum()) for t in TASKS)

    def eval_config(resid: bool, tic_on: bool, scope_mode: str, defn: str) -> Tuple[Dict[str, Set[str]], dict]:
        rule_sets: Dict[str, Set[str]] = {}
        stats_extra = {}
        for task in TASKS:
            ptk = per_task[task]
            M = ptk["M"]
            flags = ptk["flags"]
            cal_i, tst_i = ptk["cal_i"], ptk["tst_i"]
            fc = ~flags["test"][cal_i] if tic_on else np.ones(len(cal_i), bool)
            ft = ~flags["test"][tst_i] if tic_on else np.ones(len(tst_i), bool)
            fo = ~flags["ood"] if tic_on else np.ones(len(flags["ood"]), bool)

            for arm in ARMS:
                g = M[M.arm == arm]
                if defn == "selected":
                    g = g[g.selected]
                if len(g) == 0:
                    continue
                hids = g["hid"].tolist()
                k_eval = len(hids)
                m = k_eval if scope_mode == "arm_task" else (valid_total_model if defn == "strict" else sel_total_model)

                def get_st(idx_split: int, f_mask: np.ndarray):
                    kr, nr, kc, nc = [], [], [], []
                    wc_list = []
                    for hid in hids:
                        w = ptk["cfg_wins"][resid][hid][idx_split]
                        ok = ~np.isnan(w)
                        okc = ok & f_mask
                        kr.append(int(np.nansum(w)))
                        nr.append(int(ok.sum()))
                        kc.append(int(np.nansum(w[okc])))
                        nc.append(int(okc.sum()))
                        wc_list.append(np.where(f_mask, w, np.nan))
                    return (np.array(kr), np.array(nr), np.array(kc), np.array(nc)), np.column_stack(wc_list)

                cal_st, wc_mat = get_st(0, fc)
                tst_st, wt_mat = get_st(1, ft)
                ood_st, _ = get_st(2, fo)

                def split_g(st, a_lvl: float, ni: float = 0.0):
                    kr, nr, kc, nc = st
                    ar = kr / np.maximum(nr, 1)
                    ac = kc / np.maximum(nc, 1)
                    pv = np.array([exact_p(int(k), int(n), P0 - ni) for k, n in zip(kc, nc)])
                    pass_ = (nc >= MIN_N) & (pv <= a_lvl)
                    leak = (nc >= MIN_N) & (ar >= P0) & (ac < P0) & ((ar - ac) > C.MAX_DIFFICULTY_GAP)
                    sel = (nc >= MIN_N) & (((ac - ar) > C.MAX_DIFFICULTY_GAP) | ((ar < P0) & (P0 <= ac)))
                    return pass_, leak, sel, ac, pv

                a_m = ALPHA / m
                sq_a = math.sqrt(ALPHA / m)
                cs, cl, cse, cacc, pc = split_g(cal_st, a_m)
                ts, tl, tse, tacc, pt = split_g(tst_st, a_m)
                os_, ol, ose, oacc, _ = split_g(ood_st, a_m, OOD_NI)
                shift_ok = np.abs(cacc - oacc) <= OOD_SHIFT

                cs_sq, _, _, _, _ = split_g(cal_st, sq_a)
                ts_sq, _, _, _, _ = split_g(tst_st, sq_a)

                # Pooled clean & pooled raw
                kp_c, np_c = cal_st[2] + tst_st[2], cal_st[3] + tst_st[3]
                kp_r, np_r = cal_st[0] + tst_st[0], cal_st[1] + tst_st[1]
                pp_c = np.array([exact_p(int(k), int(n), P0) if n >= MIN_N else 1.0 for k, n in zip(kp_c, np_c)])
                pp_r = np.array([exact_p(int(k), int(n), P0) if n >= MIN_N else 1.0 for k, n in zip(kp_r, np_r)])
                pp50_r = np.array([exact_p(int(k), int(n), 0.50) if n >= MIN_N else 1.0 for k, n in zip(kp_r, np_r)])
                le_c = np.array([log_e_unif(int(k), int(n), P0) if n >= MIN_N else 0.0 for k, n in zip(kp_c, np_c)])

                in_v = (cs & ~cl & ~cse) & (ts & ~tl & ~tse)
                ood_ni = os_ & ~ol & ~ose
                ood_2s = ood_ni & shift_ok
                in_sq = (cs_sq & ~cl & ~cse) & (ts_sq & ~tl & ~tse)

                # Adaptive & screen_10
                S_ad = cs & ~cl & ~cse
                ad_ok = S_ad & (tst_st[3] >= MIN_N) & (pt <= ALPHA / max(int(S_ad.sum()), 1))
                S_10 = (cal_st[3] >= MIN_N) & (pc <= 0.10) & ~cl & ~cse
                sc10_ok = S_10 & (tst_st[3] >= MIN_N) & (pt <= ALPHA / max(int(S_10.sum()), 1))

                # Holm (scaled for model_total conservatively using a_eff = ALPHA * k_eval / m)
                a_holm = ALPHA * (k_eval / m)
                hm = (np_c >= MIN_N) & holm_vec(pp_c, a_holm)
                eh = (np_c >= MIN_N) & e_holm_vec(le_c, a_holm)

                # Romano-Wolf (only for arm_task to keep exact interpretation clean)
                if scope_mode == "arm_task":
                    Wp = np.vstack([wc_mat, wt_mat])
                    rw_p = rw_stepdown(Wp, m, rw_rng, B=B_RW, alpha=ALPHA)
                else:
                    rw_p = np.zeros(k_eval, dtype=bool)

                masks = {
                    "pooled_gt050_uncorr": (np_r >= 1) & (pp50_r <= ALPHA) & (kp_r / np.maximum(np_r, 1) > 0.50),
                    "pooled_gt055_uncorr": (np_r >= 1) & (pp_r <= ALPHA),
                    "pooled_bonf_cur": (np_c >= MIN_N) & (pp_c <= a_m),
                    "pooled_bonf_raw": (np_r >= MIN_N) & (pp_r <= a_m),
                    "holm_pooled": hm,
                    "pooled_guard": (np_c >= MIN_N) & (pp_c <= a_m) & (cacc >= P0) & (tacc >= P0),
                    "twosplit_bonf": (cal_st[3] >= MIN_N) & (tst_st[3] >= MIN_N) & cs & ts,
                    "adaptive_split": ad_ok,
                    "screen_10": sc10_ok,
                    "rw_pooled": rw_p,
                    "e_unif_bonf": (np_c >= MIN_N) & (le_c >= math.log(m / ALPHA)),
                    "e_unif_holm": eh,
                    "claim_v262_in": in_v,
                    "claim_v262_2sided": in_v & ood_2s,
                    "claim_ni_only": in_v & ood_ni,
                    "claim_sqrt_in": in_sq,
                    "claim_sqrt_2sided": in_sq & ood_2s,
                    "claim_sqrt_ni": in_sq & ood_ni,
                }
                for rname, mk in masks.items():
                    s_ = rule_sets.setdefault(rname, set())
                    for j, flag in enumerate(mk):
                        if flag:
                            s_.add(hids[j])
        return rule_sets, stats_extra

    # Build AST hash lookup
    hid_to_ast = {h["hid"]: h["ast_h"] for h in hyps}
    w1_rows, cmp_rows, churn_rows, ast_rows = [], [], [], []

    for scope_mode in ("arm_task", "model_total"):
        for defn in ("strict", "selected"):
            # All 4 toggles for churn
            s_raw_off, _ = eval_config(False, False, scope_mode, defn)
            s_raw_on, _ = eval_config(False, True, scope_mode, defn)
            s_res_off, _ = eval_config(True, False, scope_mode, defn)
            s_res_on, _ = eval_config(True, True, scope_mode, defn)

            # W1 ladder (exact order matching reviewer report!)
            ladder = [
                ("1_raw_pooled_gt050_uncorr", s_raw_off["pooled_gt050_uncorr"]),
                ("2_raw_pooled_gt055_uncorr", s_raw_off["pooled_gt055_uncorr"]),
                ("3_raw_pooled_gt055_bonf", s_raw_off["pooled_bonf_cur"]),
                ("4_san_tic_pooled_gt055_bonf", s_res_on["pooled_bonf_cur"]),
                ("5_san_tic_twosplit_bonf", s_res_on["twosplit_bonf"]),
                ("6_full_claim_v262_2sided", s_res_on["claim_v262_2sided"]),
                ("7_claim_ni_only", s_res_on["claim_ni_only"]),
                ("8_claim_sqrt_in", s_res_on["claim_sqrt_in"]),
                ("9_claim_sqrt_2sided", s_res_on["claim_sqrt_2sided"]),
                ("10_claim_sqrt_ni", s_res_on["claim_sqrt_ni"]),
            ]
            for step, st in ladder:
                w1_rows.append(dict(model=model_name, scope=scope_mode, defn=defn, step=step, count=len(st)))

            # Full rule comparison (resid=True, tic_on=True)
            for rname, st in s_res_on.items():
                if scope_mode == "model_total" and rname == "rw_pooled":
                    continue
                cmp_rows.append(dict(model=model_name, scope=scope_mode, defn=defn, rule=rname, count=len(st),
                                     unique_ast=len({hid_to_ast[x] for x in st})))
                if rname in ("claim_v262_2sided", "claim_sqrt_2sided", "claim_sqrt_ni", "holm_pooled", "e_unif_holm", "rw_pooled"):
                    ast_rows.append(dict(model=model_name, scope=scope_mode, defn=defn, rule=rname,
                                         count=len(st), unique_ast=len({hid_to_ast[x] for x in st})))

            # Item-level churn
            for rname in ("pooled_bonf_cur", "holm_pooled", "claim_v262_2sided", "claim_sqrt_2sided", "claim_sqrt_ni"):
                for tname, a, b in [
                    ("raw->resid (tic_off)", s_raw_off[rname], s_res_off[rname]),
                    ("raw->resid (tic_on)", s_raw_on[rname], s_res_on[rname]),
                    ("ticon->ticoff (resid)", s_res_on[rname], s_res_off[rname]),
                    ("raw_ticoff->resid_ticon", s_raw_off[rname], s_res_on[rname]),
                ]:
                    churn_rows.append(dict(
                        model=model_name, scope=scope_mode, defn=defn, rule=rname, toggle=tname,
                        n_before=len(a), n_after=len(b),
                        entered=len(b - a), exited=len(a - b),
                        entered_ids=";".join(sorted(b - a))[:500],
                        exited_ids=";".join(sorted(a - b))[:500],
                    ))
            # Split/OOD churn
            for tname, a, b in [
                ("claim_v262_in->2sided", s_res_on["claim_v262_in"], s_res_on["claim_v262_2sided"]),
                ("claim_sqrt_in->2sided", s_res_on["claim_sqrt_in"], s_res_on["claim_sqrt_2sided"]),
                ("claim_sqrt_in->ni", s_res_on["claim_sqrt_in"], s_res_on["claim_sqrt_ni"]),
                ("claim_v262->claim_sqrt_2s", s_res_on["claim_v262_2sided"], s_res_on["claim_sqrt_2sided"]),
            ]:
                churn_rows.append(dict(
                    model=model_name, scope=scope_mode, defn=defn, rule="transition", toggle=tname,
                    n_before=len(a), n_after=len(b),
                    entered=len(b - a), exited=len(a - b),
                    entered_ids=";".join(sorted(b - a))[:500],
                    exited_ids=";".join(sorted(a - b))[:500],
                ))

    return (
        pd.DataFrame(w1_rows),
        pd.DataFrame(cmp_rows),
        pd.DataFrame(churn_rows),
        pd.DataFrame(sparse_rows),
        pd.DataFrame(corr_rows),
        pd.DataFrame(ast_rows),
    )


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data_all = {t: load_task(t) for t in TASKS}
    rw_rng = np.random.default_rng(RW_SEED)

    all_parts = [[], [], [], [], [], []]
    for m_name, resp_f, cache_d in [
        ("muse", ROOT / "responses" / "muse_spark_1_3.jsonl", ROOT / "work" / "cache_muse"),
        ("gemini", ROOT / "responses" / "gemini_3_5_flash.jsonl", ROOT / "work" / "cache_gemini"),
    ]:
        print(f"Analyzing {m_name} ...")
        parts = analyze_model(m_name, resp_f, cache_d, data_all, rw_rng)
        for i in range(6):
            all_parts[i].append(parts[i])

    names = ["w1_ablation_ladder.csv", "rule_comparison.csv", "item_churn.csv",
             "sparse_resid_check.csv", "cross_hyp_corr.csv", "ast_dedup_counts.csv"]
    dfs = [pd.concat(p, ignore_index=True) for p in all_parts]
    for fn, df in zip(names, dfs):
        df.to_csv(OUT_DIR / fn, index=False)

    w1, cmp_, churn, sparse, corr, ast_d = dfs

    # Verify exact match to expected/yield.csv!
    for m_name, exp_s, exp_sel in [("muse", 24, 28), ("gemini", 8, 25)]:
        gs = int(w1[(w1.model == m_name) & (w1.scope == "arm_task") & (w1.defn == "strict") & (w1.step == "6_full_claim_v262_2sided")]["count"].iloc[0])
        gsl = int(w1[(w1.model == m_name) & (w1.scope == "arm_task") & (w1.defn == "selected") & (w1.step == "6_full_claim_v262_2sided")]["count"].iloc[0])
        print(f"[check] {m_name}: claim_v262 strict={gs} (expected {exp_s}), selected={gsl} (expected {exp_sel})")

    print("\n=== W1 ABLATION LADDER (strict, m=arm*task vs m=model_total) ===")
    print(w1[w1.defn == "strict"].pivot_table(index="step", columns=["scope", "model"], values="count").to_string())

    print("\n=== FULL RULE COMPARISON (resid=True, tic_on=True, strict) ===")
    print(cmp_[cmp_.defn == "strict"].pivot_table(index="rule", columns=["scope", "model"], values="count").to_string())

    print("\n=== ITEM-LEVEL CHURN (strict, arm_task, nonzero only) ===")
    ch = churn[(churn.scope == "arm_task") & (churn.defn == "strict") & ((churn.entered > 0) | (churn.exited > 0))]
    print(ch[["model", "rule", "toggle", "n_before", "n_after", "entered", "exited"]].to_string(index=False))

    print("\n=== SPARSE-FEATURE RESIDUALIZATION CHECK ===")
    sp_hi = sparse[sparse.raw_tie_rate >= 0.50]
    print(f"Hypotheses with raw_tie_rate >= 50%: {len(sp_hi)}/{len(sparse)}")
    if len(sp_hi):
        print(f"  of those, ties_broken_by_resid > 0: {int((sp_hi.ties_broken_by_resid > 0).sum())}/{len(sp_hi)}")
        print(f"  mean |corr(res, words_diff)| among broken: {sp_hi[sp_hi.ties_broken_by_resid > 0]['corr_res_wd'].abs().mean():.4f}")

    print("\n=== EMPIRICAL CROSS-HYPOTHESIS CORRELATION (per task*arm) ===")
    print(corr.groupby(["model", "task"])[["mean_corr", "mean_abs_corr", "p90_abs_corr"]].mean().round(3).to_string())

    print(f"\nDone in {time.time() - t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
