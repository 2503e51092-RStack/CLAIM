#!/usr/bin/env python3
"""
Durable reproducible check for the sparse-feature TextLengthSanitizer tie-breaking bug
on the frozen Muse Spark 1.3 (384) and Gemini 3.5 Flash (384) caches.

Compares original layer2_audit.py binarization vs pair-only tie-preserving binarization
(on pairwise tasks, raw ties |score_a - score_b| < 1e-12 stay NaN after residualization;
on single-text tasks, all rows are kept under the median rule to avoid median-drop class skew).

Outputs to work/v2_layer2/:
  - pair_tie_preserving_summary.csv
  - pair_tie_preserving_by_task.csv
  - pair_tie_preserving_persuasive_detail.csv
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
from typing import List

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "sims"))
import claim_core as C  # frozen v2.6.2
import v2_layer2_reanalysis as L

OUT_DIR = L.OUT_DIR


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data_all = {t: L.load_task(t) for t in L.TASKS}
    det = C.TextPromptShortcutDetector()

    summary_rows: List[dict] = []
    task_rows: List[dict] = []
    detail_rows: List[dict] = []

    for mname, rpath, cdir in [
        ("muse", ROOT / "responses" / "muse_spark_1_3.jsonl", ROOT / "work" / "cache_muse"),
        ("gemini", ROOT / "responses" / "gemini_3_5_flash.jsonl", ROOT / "work" / "cache_gemini"),
    ]:
        hyps = L.load_hyps(rpath)
        split_rng = np.random.default_rng(L.SEED)

        for task in L.TASKS:
            kind = L.TASKS[task]["kind"]
            info = L.prep_task(data_all[task], task)
            ntest = info["test"]["n"]
            perm = split_rng.permutation(ntest)
            cal_i, tst_i = np.sort(perm[: ntest // 2]), np.sort(perm[ntest // 2 :])
            flags = {
                s: np.asarray(
                    det.flag_shortcuts(
                        info[s]["a"],
                        info[s]["b"] if info[s]["b"] is not None else [""] * info[s]["n"],
                    ),
                    bool,
                )
                for s in ("train", "test", "ood")
            }

            H_t = [h for h in hyps if h["task"] == task]
            sc = {}
            for h in H_t:
                d = json.loads((cdir / f"{hashlib.md5(h['hid'].encode()).hexdigest()}.json").read_text(encoding="utf-8"))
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
            med_res = {h: float(np.median(R["train"][h])) for h in hcols}

            def wins_mode(s: str, hid: str, tie_preserve: bool, idx=None) -> np.ndarray:
                Xr = F[s][hid].to_numpy()
                Xs = R[s][hid].to_numpy()
                first = info[s]["first"]
                if idx is not None:
                    Xr, Xs, first = Xr[idx], Xs[idx], first[idx]
                if kind == "pair":
                    tie = (np.abs(Xr) < 1e-12) if tie_preserve else (np.abs(Xs) < 1e-12)
                    w = ((Xs > 0) == first).astype(float)
                    w[tie] = np.nan
                    return w
                return ((Xs > med_res[hid]) == first).astype(float)

            for tie_preserve in (False, True):
                mode = "pair_tie_preserving" if tie_preserve else "v1_original"
                t_counts = {"claim_v262_2sided": 0, "claim_v262_ni": 0, "claim_sqrt_2sided": 0, "claim_sqrt_ni": 0, "holm_pooled": 0, "e_unif_holm": 0}
                for arm in L.ARMS:
                    sub = [h["hid"] for h in hv if h["arm"] == arm]
                    if not sub:
                        continue
                    m = len(sub)
                    a_m = L.ALPHA / m
                    sq_a = math.sqrt(a_m)

                    def get_st(s: str, idx):
                        kr, nr, kc, nc = [], [], [], []
                        fl = flags[s][idx] if idx is not None else flags[s]
                        for hid in sub:
                            w = wins_mode(s, hid, tie_preserve, idx)
                            ok = ~np.isnan(w)
                            okc = ok & ~fl
                            kr.append(int(np.nansum(w)))
                            nr.append(int(ok.sum()))
                            kc.append(int(np.nansum(w[okc])))
                            nc.append(int(okc.sum()))
                        return np.array(kr), np.array(nr), np.array(kc), np.array(nc)

                    c_, t_, o_ = get_st("test", cal_i), get_st("test", tst_i), get_st("ood", None)

                    def sg(st, al: float, ni: float = 0.0):
                        kr, nr, kc, nc = st
                        ar = kr / np.maximum(nr, 1)
                        ac = kc / np.maximum(nc, 1)
                        pv = np.array([L.exact_p(int(k), int(n), L.P0 - ni) for k, n in zip(kc, nc)])
                        lk = (nc >= L.MIN_N) & (ar >= L.P0) & (ac < L.P0) & ((ar - ac) > C.MAX_DIFFICULTY_GAP)
                        sl = (nc >= L.MIN_N) & (((ac - ar) > C.MAX_DIFFICULTY_GAP) | ((ar < L.P0) & (L.P0 <= ac)))
                        return (nc >= L.MIN_N) & (pv <= al) & ~lk & ~sl, ac

                    cv, cacc = sg(c_, a_m)
                    tv, _ = sg(t_, a_m)
                    csq, _ = sg(c_, sq_a)
                    tsq, _ = sg(t_, sq_a)
                    ov, oacc = sg(o_, a_m, L.OOD_NI)
                    sh_ok = np.abs(cacc - oacc) <= L.OOD_SHIFT

                    kp, np_ = c_[2] + t_[2], c_[3] + t_[3]
                    pp = np.array([L.exact_p(int(k), int(n), L.P0) if n >= L.MIN_N else 1.0 for k, n in zip(kp, np_)])
                    le = np.array([L.log_e_unif(int(k), int(n), L.P0) if n >= L.MIN_N else 0.0 for k, n in zip(kp, np_)])

                    v2s = cv & tv & ov & sh_ok
                    vni = cv & tv & ov
                    s2s = csq & tsq & ov & sh_ok
                    sni = csq & tsq & ov
                    hm = (np_ >= L.MIN_N) & L.holm_vec(pp, L.ALPHA)
                    eh = (np_ >= L.MIN_N) & L.e_holm_vec(le, L.ALPHA)

                    t_counts["claim_v262_2sided"] += int(v2s.sum())
                    t_counts["claim_v262_ni"] += int(vni.sum())
                    t_counts["claim_sqrt_2sided"] += int(s2s.sum())
                    t_counts["claim_sqrt_ni"] += int(sni.sum())
                    t_counts["holm_pooled"] += int(hm.sum())
                    t_counts["e_unif_holm"] += int(eh.sum())

                    # Record detailed persuasive_pairs rows for v1_original certifications
                    if task == "persuasive_pairs" and not tie_preserve:
                        first_te = info["test"]["first"]
                        for j, hid in enumerate(sub):
                            if v2s[j] or s2s[j]:
                                xr = F["test"][hid].to_numpy()
                                xs = R["test"][hid].to_numpy()
                                raw_nt = np.abs(xr) >= 1e-12
                                brk = (~raw_nt) & (np.abs(xs) >= 1e-12)
                                detail_rows.append(dict(
                                    model=mname, arm=arm, hid=hid,
                                    v1_claim_v262=bool(v2s[j]), v1_claim_sqrt_2s=bool(s2s[j]),
                                    raw_nonties_test=int(raw_nt.sum()),
                                    broken_ties_test=int(brk.sum()),
                                    acc_raw_nonties=float(np.mean((xs[raw_nt] > 0) == first_te[raw_nt])) if raw_nt.any() else np.nan,
                                    acc_broken_ties=float(np.mean((xs[brk] > 0) == first_te[brk])) if brk.any() else np.nan,
                                    slope=float(san.params_[hid].slope_vec[0]),
                                ))

                for rname, cnt in t_counts.items():
                    task_rows.append(dict(model=mname, mode=mode, task=task, rule=rname, count=cnt))

    tdf = pd.DataFrame(task_rows)
    sdf = tdf.groupby(["model", "mode", "rule"], as_index=False)["count"].sum()
    ddf = pd.DataFrame(detail_rows)

    tdf.to_csv(OUT_DIR / "pair_tie_preserving_by_task.csv", index=False)
    sdf.to_csv(OUT_DIR / "pair_tie_preserving_summary.csv", index=False)
    ddf.to_csv(OUT_DIR / "pair_tie_preserving_persuasive_detail.csv", index=False)

    print("=== STRICT COUNTS (m=arm*task): v1_original vs pair_tie_preserving ===")
    print(sdf.pivot_table(index="rule", columns=["model", "mode"], values="count").to_string())
    print("\n=== BY TASK (claim_v262_ni, claim_sqrt_ni, holm_pooled) ===")
    sub = tdf[tdf.rule.isin(["claim_v262_ni", "claim_sqrt_ni", "holm_pooled"])]
    print(sub.pivot_table(index=["task", "rule"], columns=["model", "mode"], values="count").to_string())
    print(f"\nSaved persuasive detail rows: {len(ddf)} -> {OUT_DIR}")


if __name__ == "__main__":
    main()
