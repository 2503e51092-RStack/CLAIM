#!/usr/bin/env python3
"""
Part B scorer (POSIX-only via sims/sandbox_run.py), response auditor, and
manifest builder for PREREGISTRATION_V2_PART_B.md + Amendment #3.

Updates (Amendment #2 / #3):
- Uses sims/partb_json_parser.py (`strip_think_fences_plus_lone_json_apos_v1`)
  supporting `--parse-mode {repaired,strict}` (default: `repaired`; always report
  `strict` alongside as mandatory sensitivity).
- Provides `sanitize_and_binarize()` using `clip=False` and pair-only raw-tie
  preservation (`|raw_diff| < 1e-12` stays `NaN` on pairwise tasks; single-text
  keeps all rows under median rule).
- Adds `audit-responses` subcommand to verify isolated chats (`bleed_warnings`,
  `input_tokens`, `requested_kwargs`), strict vs repaired counts, and AST dedup
  before running POSIX scoring.

Never runs untrusted LLM-generated Python unsandboxed on Windows.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import pathlib
import re
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import betaln
from scipy.stats import beta, binom

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "sims"))
import claim_core as C  # frozen v2.6.2
import hb_loader as H
import partb_json_parser as P

SPLIT_SEED = 20261225
RW_SEED = 20261226
P0 = C.THR
ALPHA = C.ALPHA
MIN_N = C.MIN_CLEAN_N
OOD_NI = C.OOD_NI_MARGIN
OOD_SHIFT = C.OOD_MAX_SHIFT
B_RW = 2000

DATA_ROOT = ROOT / "work" / "data" / "real"
SHP_DIR = ROOT / "work" / "shp"
OUT_DIR = ROOT / "work" / "v2_partb"
ARMS = ["A_zeroshot", "B_literature", "C_data", "D_lit_data"]
TASK_NAMES = ["dreaddit", "gptgc_detect", "shp_matched", "shp_upward_w4"]


def ast_hash(code: str) -> str:
    try:
        tree = ast.parse(code)
        dump = ast.dump(tree, annotate_fields=True, include_attributes=False)
    except Exception:
        dump = re.sub(r"\s+", " ", code.strip())
    return hashlib.sha256(dump.encode("utf-8")).hexdigest()[:16]


def exact_p(k: int, n: int, p0: float = P0) -> float:
    return 1.0 if (n <= 0 or k <= 0) else float(binom.sf(k - 1, n, p0))


def log_e_unif(k: int, n: int, p0: float = P0) -> float:
    if n <= 0:
        return 0.0
    ln = betaln(k + 1.0, n - k + 1.0) + beta.logsf(p0, k + 1.0, n - k + 1.0)
    ld = math.log(1.0 - p0) + k * math.log(p0) + (n - k) * math.log(1.0 - p0)
    return float(ln - ld)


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


def bh_vec(pvals: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    ok = pvals[order] <= alpha * (np.arange(1, m + 1) / m)
    rej = np.zeros(m, dtype=bool)
    if ok.any():
        rej[order[: int(np.where(ok)[0][-1]) + 1]] = True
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


def rw_stepdown(
    mat: np.ndarray,
    m_scope: int,
    rng: np.random.Generator,
    B: int = B_RW,
    alpha: float = ALPHA,
) -> np.ndarray:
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
    sr = evec * np.sqrt(np.maximum(ev, 0.0))[None, :]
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


def sanitize_and_binarize(
    raw_train: pd.DataFrame,
    raw_eval: pd.DataFrame,
    y_eval: np.ndarray,
    feature_cols: List[str],
    kind: str,
    tie_preserving: bool = True,
    clip: bool = False,
) -> Dict[str, np.ndarray]:
    """Train-fitted residualization + binarization aligned with Amendment #2/#3.

    Default `tie_preserving=True, clip=False`:
      - Pairwise tasks: raw ties (|raw_diff| < 1e-12) remain NaN after residualization.
      - Single-text tasks: all rows kept under the train residual median rule.
    """
    san = C.TextLengthSanitizer(("words_diff",)).fit(raw_train, feature_cols=feature_cols)
    res_train = san.transform(raw_train, clip=clip)
    res_eval = san.transform(raw_eval, clip=clip)
    y_bool = np.asarray(y_eval, dtype=bool)

    wins: Dict[str, np.ndarray] = {}
    for col in feature_cols:
        xr = raw_eval[col].to_numpy(dtype=float)
        xs = res_eval[col].to_numpy(dtype=float)
        if kind == "pair":
            tie = (~np.isfinite(xr)) | (np.abs(xr) < 1e-12) if tie_preserving else (~np.isfinite(xs)) | (np.abs(xs) < 1e-12)
            w = ((xs > 0.0) == y_bool).astype(float)
            w[tie] = np.nan
            wins[col] = w
        else:
            med = float(np.median(res_train[col].to_numpy(dtype=float)))
            wins[col] = ((xs > med) == y_bool).astype(float)
    return wins


def dedup_one_per_post(df: pd.DataFrame) -> np.ndarray:
    keys = [
        hashlib.sha256(f"{SPLIT_SEED}|{p}|{ca}|{cb}".encode("utf-8")).hexdigest()
        for p, ca, cb in zip(df["post_id"], df["c_root_id_A"], df["c_root_id_B"])
    ]
    tmp = pd.DataFrame({"post_id": df["post_id"].to_numpy(), "h": keys, "idx": np.arange(len(df))})
    chosen = tmp.sort_values("h").groupby("post_id", sort=False)["idx"].first().to_numpy()
    mask = np.zeros(len(df), dtype=bool)
    mask[chosen] = True
    return mask


def load_partb_tasks() -> Dict[str, dict]:
    """Loads exact Part B frozen tasks, including 127-row dedup on gptgc_detect OOD."""
    tasks: Dict[str, dict] = {}
    rng = np.random.default_rng(SPLIT_SEED)

    d_tr = H.load_split(str(DATA_ROOT / "dreaddit"), "train")
    d_te = H.load_split(str(DATA_ROOT / "dreaddit"), "test")
    d_oo = pd.DataFrame(json.loads((DATA_ROOT / "dreaddit" / "dreaddit_ood.json").read_text(encoding="utf-8")))
    perm = rng.permutation(len(d_te))
    cal_i, tst_i = np.sort(perm[: len(d_te) // 2]), np.sort(perm[len(d_te) // 2 :])
    tasks["dreaddit"] = dict(
        kind="single",
        primary_tic=True,
        primary_group="ungrouped",
        splits={
            "train": dict(a=d_tr["text"].astype(str).tolist(), b=None, y=(d_tr["label"].astype(str) == "has stress").to_numpy()),
            "cal": dict(a=d_te.iloc[cal_i]["text"].astype(str).tolist(), b=None, y=(d_te.iloc[cal_i]["label"].astype(str) == "has stress").to_numpy()),
            "test": dict(a=d_te.iloc[tst_i]["text"].astype(str).tolist(), b=None, y=(d_te.iloc[tst_i]["label"].astype(str) == "has stress").to_numpy()),
            "ood": dict(a=d_oo["text"].astype(str).tolist(), b=None, y=(d_oo["label"].astype(str) == "has stress").to_numpy()),
        },
    )

    g_tr = H.load_split(str(DATA_ROOT / "gptgc_detect"), "train")
    g_te = H.load_split(str(DATA_ROOT / "gptgc_detect"), "test")
    l_te = H.load_split(str(DATA_ROOT / "llamagc_detect"), "test")
    g_set = set(s.strip() for s in g_te["story"].astype(str).tolist())
    l_disj = l_te[[s.strip() not in g_set for s in l_te["story"].astype(str).tolist()]].reset_index(drop=True)
    perm_g = rng.permutation(len(g_te))
    cal_g, tst_g = np.sort(perm_g[: len(g_te) // 2]), np.sort(perm_g[len(g_te) // 2 :])
    tasks["gptgc_detect"] = dict(
        kind="single",
        primary_tic=False,
        primary_group="ungrouped",
        n_ood_dropped_overlap=len(l_te) - len(l_disj),
        splits={
            "train": dict(a=g_tr["story"].astype(str).tolist(), b=None, y=(g_tr["label"].astype(str).str.upper() != "HUMAN").to_numpy()),
            "cal": dict(a=g_te.iloc[cal_g]["story"].astype(str).tolist(), b=None, y=(g_te.iloc[cal_g]["label"].astype(str).str.upper() != "HUMAN").to_numpy()),
            "test": dict(a=g_te.iloc[tst_g]["story"].astype(str).tolist(), b=None, y=(g_te.iloc[tst_g]["label"].astype(str).str.upper() != "HUMAN").to_numpy()),
            "ood": dict(a=l_disj["story"].astype(str).tolist(), b=None, y=(l_disj["label"].astype(str).str.upper() != "HUMAN").to_numpy()),
        },
    )

    shp_val = pd.read_parquet(SHP_DIR / "validation.parquet")
    shp_te = pd.read_parquet(SHP_DIR / "test.parquet")
    shp_val["sub"] = shp_val["domain"].str.replace("_validation$", "", regex=True)
    shp_te["sub"] = shp_te["domain"].str.replace("_test$", "", regex=True)
    for tname, id_subs, ood_subs in [
        ("shp_matched", ["askengineers", "askculinary"], ["askscience", "askphilosophy"]),
        ("shp_upward_w4", ["askengineers"], ["asksciencefiction"]),
    ]:
        dv = shp_val[shp_val["sub"].isin(id_subs)].reset_index(drop=True)
        di = shp_te[shp_te["sub"].isin(id_subs)].reset_index(drop=True)
        do = shp_te[shp_te["sub"].isin(ood_subs)].reset_index(drop=True)
        posts = sorted(di["post_id"].unique())
        pm = rng.permutation(len(posts))
        cp = set(posts[i] for i in pm[: len(posts) // 2])
        d_cal = di[di["post_id"].isin(cp)].reset_index(drop=True)
        d_tst = di[~di["post_id"].isin(cp)].reset_index(drop=True)
        tasks[tname] = dict(
            kind="pair",
            primary_tic=True,
            primary_group="cluster_safe_1pp",
            splits={
                "train": dict(a=dv["human_ref_A"].astype(str).tolist(), b=dv["human_ref_B"].astype(str).tolist(), y=(dv["labels"].astype(int) == 1).to_numpy(), one_pp=dedup_one_per_post(dv)),
                "cal": dict(a=d_cal["human_ref_A"].astype(str).tolist(), b=d_cal["human_ref_B"].astype(str).tolist(), y=(d_cal["labels"].astype(int) == 1).to_numpy(), one_pp=dedup_one_per_post(d_cal)),
                "test": dict(a=d_tst["human_ref_A"].astype(str).tolist(), b=d_tst["human_ref_B"].astype(str).tolist(), y=(d_tst["labels"].astype(int) == 1).to_numpy(), one_pp=dedup_one_per_post(d_tst)),
                "ood": dict(a=do["human_ref_A"].astype(str).tolist(), b=do["human_ref_B"].astype(str).tolist(), y=(do["labels"].astype(int) == 1).to_numpy(), one_pp=dedup_one_per_post(do)),
            },
        )
    return tasks


def load_hyps(resp_path: pathlib.Path, parse_mode: str = "repaired") -> Tuple[List[dict], List[dict], dict]:
    """Parse responses using Amendment #2/#3 state-machine parser.

    `parse_mode`:
      - "repaired" (primary): applies `strip_think_fences_plus_lone_json_apos_v1`.
      - "strict" (mandatory sensitivity): zero escape repair.
    """
    if parse_mode not in ("repaired", "strict"):
        raise ValueError(f"Unsupported parse_mode={parse_mode!r}")

    hyps, excl = [], []
    stats = dict(
        n_rows=0,
        strict_ok_calls=0,
        repaired_ok_calls=0,
        total_repaired_escapes=0,
        bs_control_char_items=0,
        bleed_suspect_calls=0,
        non_isolated_calls=0,
    )
    for line in resp_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        stats["n_rows"] += 1
        if r.get("isolated_chat") is not True:
            stats["non_isolated_calls"] += 1
        km = r.get("kbench_meta") or {}
        in_tok = km.get("input_tokens")
        if r.get("arm") in ("A_zeroshot", "B_literature") and isinstance(in_tok, int) and in_tok > 1000:
            stats["bleed_suspect_calls"] += 1

        raw_src = r.get("response_raw") if "response_raw" in r else r.get("response_text", "")
        if not raw_src:
            excl.append(dict(job_id=r["job_id"], reason=r.get("error", "empty_response")))
            continue

        arr_rep, pstat = P.parse_partb_response(raw_src)
        if pstat["parse_ok_strict"]:
            stats["strict_ok_calls"] += 1
        if pstat["parse_ok_repaired"]:
            stats["repaired_ok_calls"] += 1
        stats["total_repaired_escapes"] += pstat["n_repaired"]

        if parse_mode == "strict":
            if not pstat["parse_ok_strict"]:
                excl.append(dict(job_id=r["job_id"], reason=pstat["error_strict"] or "strict_parse_fail"))
                continue
            arr = json.loads(pstat["response_text"])
        else:
            if not pstat["parse_ok_repaired"] or arr_rep is None:
                excl.append(dict(job_id=r["job_id"], reason=pstat["error_repaired"] or "repaired_parse_fail"))
                continue
            arr = arr_rep

        for o in arr:
            if not isinstance(o, dict) or not {"id", "statement", "code"}.issubset(o.keys()):
                excl.append(dict(job_id=r["job_id"], reason="missing_keys"))
                continue
            code_str = str(o["code"])
            if "\x08" in code_str:
                stats["bs_control_char_items"] += 1
            hid = f"{r['job_id']}|{o['id']}"
            hyps.append(
                dict(
                    task=r["task"],
                    arm=r["arm"],
                    seed=int(r["seed"]),
                    hid=hid,
                    statement=str(o["statement"]),
                    code=code_str,
                    ast_h=ast_hash(code_str),
                )
            )
    return hyps, excl, stats


def stage_audit_responses(resp_path: pathlib.Path, parse_mode: str = "repaired") -> None:
    hyps, excl, stats = load_hyps(resp_path, parse_mode=parse_mode)
    unique_ast = len(set(h["ast_h"] for h in hyps))
    report = {
        "response_file": str(resp_path),
        "parser_rule": P.PARSER_RULE_ID,
        "parse_mode": parse_mode,
        **stats,
        "parsed_hyps": len(hyps),
        "unique_ast": unique_ast,
        "exact_ast_dups": len(hyps) - unique_ast,
        "exclusions": len(excl),
    }
    print(json.dumps(report, indent=2))
    if excl:
        print("Sample exclusions (up to 10):")
        for e in excl[:10]:
            print(f"  {e}")


def stage_score(resp_path: pathlib.Path, cache_dir: pathlib.Path, parse_mode: str = "repaired", timeout: int = 120) -> None:
    """POSIX-only sandboxed scoring using sims/sandbox_run.py."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_partb_tasks()
    texts_by_task = {}
    for tname, tk in tasks.items():
        all_t = []
        for s in ("train", "cal", "test", "ood"):
            sp = tk["splits"][s]
            all_t.extend(sp["a"])
            if sp["b"] is not None:
                all_t.extend(sp["b"])
        texts_by_task[tname] = all_t

    hyps, excl, stats = load_hyps(resp_path, parse_mode=parse_mode)
    if stats["non_isolated_calls"] > 0 or stats["bleed_suspect_calls"] > 0:
        raise RuntimeError(
            f"Refusing primary score on potentially contaminated run: "
            f"non_isolated={stats['non_isolated_calls']}, bleed_suspect={stats['bleed_suspect_calls']}"
        )

    sandbox = ROOT / "sims" / "sandbox_run.py"
    scored = 0
    for h in hyps:
        out_f = cache_dir / f"{hashlib.md5(h['hid'].encode()).hexdigest()}.json"
        if out_f.exists():
            continue
        with tempfile.TemporaryDirectory() as td:
            cf = pathlib.Path(td) / "c.py"
            tf = pathlib.Path(td) / "t.json"
            cf.write_text(h["code"], encoding="utf-8")
            tf.write_text(json.dumps(texts_by_task[h["task"]]), encoding="utf-8")
            try:
                p = subprocess.run([sys.executable, str(sandbox), str(cf), str(tf)], capture_output=True, text=True, timeout=timeout)
                if p.returncode != 0:
                    sc, st = None, f"exit{p.returncode}"
                else:
                    sc, st = json.loads(p.stdout), "ok"
            except subprocess.TimeoutExpired:
                sc, st = None, "timeout"
            except Exception:
                sc, st = None, "err"
        out_f.write_text(json.dumps({"hid": h["hid"], "status": st, "scores": sc}), encoding="utf-8")
        scored += 1
    print(f"Scored {scored} new hypotheses ({len(hyps)} parsed [{parse_mode}], {len(excl)} exclusions) -> {cache_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["audit-responses", "score", "build-manifest"])
    ap.add_argument("--resp", type=pathlib.Path)
    ap.add_argument("--cache", type=pathlib.Path)
    ap.add_argument("--parse-mode", choices=["repaired", "strict"], default="repaired")
    args = ap.parse_args()
    if args.stage == "audit-responses":
        assert args.resp
        stage_audit_responses(args.resp, parse_mode=args.parse_mode)
    elif args.stage == "score":
        assert args.resp and args.cache
        stage_score(args.resp, args.cache, parse_mode=args.parse_mode)
    else:
        tasks = load_partb_tasks()
        for tn, tk in tasks.items():
            sizes = {s: len(sp["y"]) for s, sp in tk["splits"].items()}
            extra = f" (dropped_overlap={tk.get('n_ood_dropped_overlap', 0)})" if tn == "gptgc_detect" else ""
            print(f"{tn:15s} kind={tk['kind']:6s} sizes={sizes}{extra}")


if __name__ == "__main__":
    main()
