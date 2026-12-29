#!/usr/bin/env python3
"""
Part B scorer (POSIX-only via sims/sandbox_run.py), response auditor, & full analyzer
for PREREGISTRATION_V2_PART_B.md (SHA-256 fd77b9cc...) + Amendments #2-#4.
Never runs untrusted LLM-generated Python unsandboxed on Windows.

Subcommands:
  audit-responses : Read-only verification of responses_partb.jsonl (Amendment #2
                    deterministic parser, Amendment #3 bleed alarm, resumed-JSONL
                    deduplication, strict vs repaired counts, unique AST counts).
  score           : POSIX-only sandboxed execution via sims/sandbox_run.py over the
                    repaired-parse superset (strict & repaired share one cache).
  analyze         : Computes all 15 preregistered rules under both m=arm*task and
                    m=model_total, strict & selected (top-3/call, train_nn>=50)
                    separate, strict & repaired parse modes side by side, raw /
                    pair_tie_preserving (clip=False) / v1 (clip=False & True) /
                    v2.7.0 secondary refusal telemetry, item-level churn, W1 ladder,
                    tic precondition checks (LEAKAGE_COLLAPSE & label minority class),
                    AST dedup counts, and exact B-P1..B-P6 verdicts.
  build-manifest  : Verifies frozen split sizes (including 127-row gptgc OOD drop)
                    and writes SHA-256 manifest over aggregate outputs only.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy.special import betaln
from scipy.stats import beta, binom

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "sims"))
import claim_core as C  # frozen v2.6.2
import hb_loader as H
import partb_json_parser as P  # frozen Amendment #2 parser

try:
    import claim_v270 as V270
except ImportError:
    V270 = None

SPLIT_SEED = 20261225
RW_SEED = 20261226
P0 = C.THR
ALPHA = C.ALPHA
MIN_N = C.MIN_CLEAN_N
OOD_NI = C.OOD_NI_MARGIN
OOD_SHIFT = C.OOD_MAX_SHIFT
B_RW = 2000
TIE_TOL = 1e-12
MAX_NAN_FRAC = 0.01
BLEED_TOKEN_LIMIT = 1000
SELECTED_TOP_K = 3
LEAKAGE_COLLAPSE_THR = 0.10

DATA_ROOT = ROOT / "work" / "data" / "real"
SHP_DIR = ROOT / "work" / "shp"
OUT_DIR = ROOT / "work" / "v2_partb"
ARMS = ["A_zeroshot", "B_literature", "C_data", "D_lit_data"]
TASK_NAMES = ["dreaddit", "gptgc_detect", "shp_matched", "shp_upward_w4"]

# Exact 15 preregistered rules from PREREGISTRATION_V2_PART_B.md §3
RULE_METADATA = {
    "claim_v262_2sided": {"fwer_admissible": True, "reference_only": False},
    "claim_ni_only": {"fwer_admissible": True, "reference_only": False},
    "claim_sqrt_2sided": {"fwer_admissible": True, "reference_only": False},
    "claim_sqrt_ni": {"fwer_admissible": True, "reference_only": False},
    "pooled_bonf": {"fwer_admissible": True, "reference_only": False},
    "holm_pooled": {"fwer_admissible": True, "reference_only": False},
    "pooled_guard": {"fwer_admissible": True, "reference_only": False},
    "adaptive_split": {"fwer_admissible": True, "reference_only": False},
    "screen_10": {"fwer_admissible": True, "reference_only": False},
    "rw_pooled": {"fwer_admissible": True, "reference_only": False},
    "e_unif_bonf": {"fwer_admissible": True, "reference_only": False},
    "e_unif_holm": {"fwer_admissible": True, "reference_only": False},
    "uncorr_050": {"fwer_admissible": False, "reference_only": True},
    "uncorr_055": {"fwer_admissible": False, "reference_only": True},
    "bh_pooled": {"fwer_admissible": False, "reference_only": True},
}


# =============================================================================
# Core Statistical & Hashing Primitives (matching v2_layer2_reanalysis.py)
# =============================================================================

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
    if m == 0:
        return np.zeros(0, dtype=bool)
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
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(pvals)
    ok = pvals[order] <= alpha * (np.arange(1, m + 1) / m)
    rej = np.zeros(m, dtype=bool)
    if ok.any():
        rej[order[: int(np.where(ok)[0][-1]) + 1]] = True
    return rej


def e_holm_vec(log_e: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    m = len(log_e)
    if m == 0:
        return np.zeros(0, dtype=bool)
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
    a_eff = alpha * (k_eval / max(int(m_scope), k_eval))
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


# =============================================================================
# Frozen Task Loader (exact SPLIT_SEED=20261225 RNG sequence preserved verbatim)
# =============================================================================

def load_partb_tasks(
    data_root: pathlib.Path = DATA_ROOT,
    shp_dir: pathlib.Path = SHP_DIR,
) -> Dict[str, dict]:
    """Loads exact Part B frozen tasks, including 127-row dedup on gptgc_detect OOD."""
    tasks: Dict[str, dict] = {}
    rng = np.random.default_rng(SPLIT_SEED)

    # 1. dreaddit
    d_tr = H.load_split(str(data_root / "dreaddit"), "train")
    d_te = H.load_split(str(data_root / "dreaddit"), "test")
    d_oo = pd.DataFrame(json.loads((data_root / "dreaddit" / "dreaddit_ood.json").read_text(encoding="utf-8")))
    perm = rng.permutation(len(d_te))
    cal_i, tst_i = np.sort(perm[: len(d_te) // 2]), np.sort(perm[len(d_te) // 2 :])
    tasks["dreaddit"] = dict(
        kind="single", primary_tic=True, primary_group="ungrouped",
        splits={
            "train": dict(a=d_tr["text"].astype(str).tolist(), b=None, y=(d_tr["label"].astype(str) == "has stress").to_numpy()),
            "cal": dict(a=d_te.iloc[cal_i]["text"].astype(str).tolist(), b=None, y=(d_te.iloc[cal_i]["label"].astype(str) == "has stress").to_numpy()),
            "test": dict(a=d_te.iloc[tst_i]["text"].astype(str).tolist(), b=None, y=(d_te.iloc[tst_i]["label"].astype(str) == "has stress").to_numpy()),
            "ood": dict(a=d_oo["text"].astype(str).tolist(), b=None, y=(d_oo["label"].astype(str) == "has stress").to_numpy()),
        },
    )

    # 2. gptgc_detect (OOD = llamagc_detect test MINUS 127 exact rows shared with gptgc_detect test!)
    g_tr = H.load_split(str(data_root / "gptgc_detect"), "train")
    g_te = H.load_split(str(data_root / "gptgc_detect"), "test")
    l_te = H.load_split(str(data_root / "llamagc_detect"), "test")
    g_set = set(s.strip() for s in g_te["story"].astype(str).tolist())
    l_disj = l_te[[s.strip() not in g_set for s in l_te["story"].astype(str).tolist()]].reset_index(drop=True)
    perm_g = rng.permutation(len(g_te))
    cal_g, tst_g = np.sort(perm_g[: len(g_te) // 2]), np.sort(perm_g[len(g_te) // 2 :])
    tasks["gptgc_detect"] = dict(
        kind="single", primary_tic=False, primary_group="ungrouped",
        n_ood_dropped_overlap=len(l_te) - len(l_disj),
        splits={
            "train": dict(a=g_tr["story"].astype(str).tolist(), b=None, y=(g_tr["label"].astype(str).str.upper() != "HUMAN").to_numpy()),
            "cal": dict(a=g_te.iloc[cal_g]["story"].astype(str).tolist(), b=None, y=(g_te.iloc[cal_g]["label"].astype(str).str.upper() != "HUMAN").to_numpy()),
            "test": dict(a=g_te.iloc[tst_g]["story"].astype(str).tolist(), b=None, y=(g_te.iloc[tst_g]["label"].astype(str).str.upper() != "HUMAN").to_numpy()),
            "ood": dict(a=l_disj["story"].astype(str).tolist(), b=None, y=(l_disj["label"].astype(str).str.upper() != "HUMAN").to_numpy()),
        },
    )

    # 3 & 4. SHP tasks
    shp_val = pd.read_parquet(shp_dir / "validation.parquet")
    shp_te = pd.read_parquet(shp_dir / "test.parquet")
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
            kind="pair", primary_tic=True, primary_group="cluster_safe_1pp",
            splits={
                "train": dict(a=dv["human_ref_A"].astype(str).tolist(), b=dv["human_ref_B"].astype(str).tolist(), y=(dv["labels"].astype(int) == 1).to_numpy(), one_pp=dedup_one_per_post(dv)),
                "cal": dict(a=d_cal["human_ref_A"].astype(str).tolist(), b=d_cal["human_ref_B"].astype(str).tolist(), y=(d_cal["labels"].astype(int) == 1).to_numpy(), one_pp=dedup_one_per_post(d_cal)),
                "test": dict(a=d_tst["human_ref_A"].astype(str).tolist(), b=d_tst["human_ref_B"].astype(str).tolist(), y=(d_tst["labels"].astype(int) == 1).to_numpy(), one_pp=dedup_one_per_post(d_tst)),
                "ood": dict(a=do["human_ref_A"].astype(str).tolist(), b=do["human_ref_B"].astype(str).tolist(), y=(do["labels"].astype(int) == 1).to_numpy(), one_pp=dedup_one_per_post(do)),
            },
        )
    return tasks


# =============================================================================
# Amendment #2-#4 Compliant Response Loader (Deduplicates Resumed JSONLs)
# =============================================================================

def _dedup_response_records(resp_path: pathlib.Path) -> Tuple[List[dict], int]:
    raw_lines = [json.loads(line) for line in resp_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_job: Dict[str, dict] = {}
    order: List[str] = []
    n_dupes = 0
    for rec in raw_lines:
        jid = str(rec["job_id"])
        if jid not in by_job:
            by_job[jid] = rec
            order.append(jid)
        else:
            n_dupes += 1
            prev_ok = by_job[jid].get("http_status", 200) == 200
            curr_ok = rec.get("http_status", 200) == 200
            if curr_ok or not prev_ok:
                by_job[jid] = rec
    return [by_job[jid] for jid in order], n_dupes


def load_hyps(
    resp_path: pathlib.Path,
    parse_mode: str = "repaired",
) -> Tuple[List[dict], List[dict], Dict[str, Any]]:
    if parse_mode not in ("repaired", "strict"):
        raise ValueError(f"Unsupported parse_mode={parse_mode!r}")

    records, n_resumed_dupes = _dedup_response_records(resp_path)
    hyps: List[dict] = []
    excl: List[dict] = []
    stats = {
        "n_unique_jobs": len(records),
        "n_resumed_dup_lines": n_resumed_dupes,
        "n_http_200": 0,
        "n_parse_ok_strict": 0,
        "n_parse_ok_repaired": 0,
        "n_repaired_calls": 0,
        "total_apos_repairs": 0,
        "bleed_warnings": 0,
        "ab_max_input_tokens": 0,
        "total_cost_usd": 0.0,
    }

    for r in records:
        jid = str(r["job_id"])
        http_status = r.get("http_status", 200)
        if http_status == 200:
            stats["n_http_200"] += 1

        in_tok = r.get("input_tokens")
        if in_tok is None and isinstance(r.get("kbench_meta"), dict):
            in_tok = r["kbench_meta"].get("input_tokens")
        if in_tok is not None and r.get("arm") in ("A_zeroshot", "B_literature"):
            in_tok_i = int(in_tok)
            stats["ab_max_input_tokens"] = max(stats["ab_max_input_tokens"], in_tok_i)
            if in_tok_i > BLEED_TOKEN_LIMIT:
                stats["bleed_warnings"] += 1

        if r.get("cost_usd") is not None:
            stats["total_cost_usd"] += float(r["cost_usd"])

        if http_status != 200:
            excl.append(dict(
                job_id=jid, task=r.get("task", ""), arm=r.get("arm", ""), seed=r.get("seed", -1),
                hid="", stage="call", parse_mode=parse_mode,
                reason=f"http_{http_status}:{r.get('call_error') or r.get('error') or 'non_200'}",
            ))
            continue

        raw_text = r.get("raw_response")
        if raw_text is None:
            raw_text = r.get("response_raw")
        if raw_text is None:
            raw_text = r.get("response_text", "")

        arr_rep, st = P.parse_partb_response(raw_text)
        if st["parse_ok_strict"]:
            stats["n_parse_ok_strict"] += 1
        if st["parse_ok_repaired"]:
            stats["n_parse_ok_repaired"] += 1
        if st["n_repaired"] > 0 and st["parse_ok_repaired"]:
            stats["n_repaired_calls"] += 1
            stats["total_apos_repairs"] += int(st["n_repaired"])

        if parse_mode == "strict":
            if not st["parse_ok_strict"]:
                other = st.get("other_invalid_escapes") or []
                reason = f"strict_parse_fail(other={other}):{st['error_strict']}" if other else f"strict_parse_fail:{st['error_strict']}"
                excl.append(dict(
                    job_id=jid, task=r["task"], arm=r["arm"], seed=int(r["seed"]),
                    hid="", stage="call", parse_mode=parse_mode, reason=reason,
                ))
                continue
            arr = json.loads(st["response_text"])
        else:
            if not st["parse_ok_repaired"] or arr_rep is None:
                other = st.get("other_invalid_escapes") or []
                reason = f"repaired_parse_fail(other={other}):{st['error_repaired']}" if other else f"repaired_parse_fail:{st['error_repaired']}"
                excl.append(dict(
                    job_id=jid, task=r["task"], arm=r["arm"], seed=int(r["seed"]),
                    hid="", stage="call", parse_mode=parse_mode, reason=reason,
                ))
                continue
            arr = arr_rep

        for idx_o, o in enumerate(arr):
            if not isinstance(o, dict) or not {"id", "statement", "code"}.issubset(o.keys()):
                excl.append(dict(
                    job_id=jid, task=r["task"], arm=r["arm"], seed=int(r["seed"]),
                    hid=f"{jid}|idx{idx_o}", stage="item", parse_mode=parse_mode, reason="missing_keys",
                ))
                continue
            hid = f"{jid}|{o['id']}"
            hyps.append(dict(
                job_id=jid,
                task=r["task"],
                arm=r["arm"],
                seed=int(r["seed"]),
                hid=hid,
                statement=str(o["statement"]),
                code=str(o["code"]),
                ast_h=ast_hash(str(o["code"])),
                parse_ok_strict=bool(st["parse_ok_strict"]),
                n_repaired=int(st["n_repaired"]),
            ))
    return hyps, excl, stats


# =============================================================================
# Subcommand 1: audit-responses
# =============================================================================

def stage_audit_responses(resp_path: pathlib.Path, out_dir: pathlib.Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(resp_path.read_bytes()).hexdigest()
    summary = {"responses_path": str(resp_path), "responses_sha256": sha}
    all_excl: List[dict] = []
    for mode in ("strict", "repaired"):
        hyps, excl, st = load_hyps(resp_path, parse_mode=mode)
        summary[mode] = {
            **st,
            "n_hypotheses": len(hyps),
            "n_unique_asts": len({h["ast_h"] for h in hyps}),
            "n_exclusions": len(excl),
        }
        all_excl.extend(excl)
    (out_dir / "response_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(all_excl).to_csv(out_dir / "response_exclusions.csv", index=False)
    print(
        f"[audit-responses] {resp_path.name} sha={sha[:12]} | "
        f"http200={summary['repaired']['n_http_200']}/{summary['repaired']['n_unique_jobs']} | "
        f"strict={summary['strict']['n_parse_ok_strict']} ({summary['strict']['n_hypotheses']} hyps) | "
        f"repaired={summary['repaired']['n_parse_ok_repaired']} ({summary['repaired']['n_hypotheses']} hyps, "
        f"unique_ast={summary['repaired']['n_unique_asts']}) | bleed={summary['repaired']['bleed_warnings']}"
    )


# =============================================================================
# Subcommand 2: score (POSIX-only via sims/sandbox_run.py, repaired superset)
# =============================================================================

def compute_score_cache_key(
    hid: str,
    code: str,
    texts_sha256: str,
    sandbox_sha256: str,
) -> str:
    """Content-addressed cache key over hypothesis id, code, task texts, and sandbox runner."""
    code_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
    payload = json.dumps(
        [hid, code_sha, texts_sha256, sandbox_sha256],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_cached_score_entry(
    cache_dir: pathlib.Path,
    cache_key: str,
) -> Optional[dict]:
    """Load a cached score entry only if its stored cache_key matches."""
    cf = cache_dir / f"{cache_key}.json"
    if not cf.exists():
        return None
    try:
        data = json.loads(cf.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("cache_key") != cache_key:
        return None
    return data


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stage_score(
    resp_path: pathlib.Path,
    cache_dir: pathlib.Path,
    data_root: pathlib.Path = DATA_ROOT,
    shp_dir: pathlib.Path = SHP_DIR,
    timeout: int = 120,
) -> None:
    if os.name != "posix":
        raise RuntimeError(
            "HARD RULE #5 VIOLATION BLOCKED: `score` must run on POSIX (Linux/WSL/Kaggle) "
            "with isolated container/bwrap sandbox via sims/sandbox_run.py. Never run untrusted code on Windows."
        )
    import resource as _res  # noqa: F401

    cache_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_partb_tasks(data_root=data_root, shp_dir=shp_dir)
    texts_by_task: Dict[str, List[str]] = {}
    for tname, tk in tasks.items():
        all_t: List[str] = []
        for s in ("train", "cal", "test", "ood"):
            sp = tk["splits"][s]
            all_t.extend(sp["a"])
            if sp["b"] is not None:
                all_t.extend(sp["b"])
        texts_by_task[tname] = all_t

    hyps, excl, _ = load_hyps(resp_path, parse_mode="repaired")
    sandbox = ROOT / "sims" / "sandbox_run.py"
    if not sandbox.exists():
        raise FileNotFoundError(f"Missing sandbox runner: {sandbox}")
    sandbox_sha = _sha256_bytes(sandbox.read_bytes())

    scored = 0
    cached = 0
    with tempfile.TemporaryDirectory() as td_texts:
        task_text_files: Dict[str, pathlib.Path] = {}
        task_text_shas: Dict[str, str] = {}
        for tname, tlist in texts_by_task.items():
            tf = pathlib.Path(td_texts) / f"{tname}_texts.json"
            payload = json.dumps(tlist).encode("utf-8")
            tf.write_bytes(payload)
            task_text_files[tname] = tf
            task_text_shas[tname] = _sha256_bytes(payload)

        for h in hyps:
            cache_key = compute_score_cache_key(
                h["hid"], h["code"], task_text_shas[h["task"]], sandbox_sha
            )
            if load_cached_score_entry(cache_dir, cache_key) is not None:
                cached += 1
                continue
            out_f = cache_dir / f"{cache_key}.json"
            with tempfile.TemporaryDirectory() as td_code:
                cf = pathlib.Path(td_code) / "c.py"
                cf.write_text(h["code"], encoding="utf-8")
                tf = task_text_files[h["task"]]
                try:
                    p = subprocess.run(
                        [sys.executable, str(sandbox), str(cf), str(tf)],
                        capture_output=True, text=True, timeout=timeout,
                    )
                    if p.returncode != 0:
                        sc, st = None, f"exit{p.returncode}"
                    else:
                        sc, st = json.loads(p.stdout), "ok"
                except subprocess.TimeoutExpired:
                    sc, st = None, "timeout"
                except Exception as exc:
                    sc, st = None, f"err:{type(exc).__name__}"
            out_f.write_text(
                json.dumps({
                    "cache_key": cache_key,
                    "hid": h["hid"],
                    "code_sha256": _sha256_bytes(h["code"].encode("utf-8")),
                    "texts_sha256": task_text_shas[h["task"]],
                    "sandbox_sha256": sandbox_sha,
                    "task": h["task"],
                    "status": st,
                    "scores": sc,
                }),
                encoding="utf-8",
            )
            scored += 1

    print(
        f"[score] Scored {scored} new ({cached} cached) / {len(hyps)} repaired-parse hypotheses "
        f"({len(excl)} call/item exclusions) -> {cache_dir}"
    )


# =============================================================================
# Subcommand 3: analyze (All 15 Rules + Preconditions + Churn + B-P1..B-P6)
# =============================================================================

def _word_counts(texts: Sequence[str]) -> np.ndarray:
    return np.array([len(str(t).split()) for t in texts], dtype=float)


def _slice_task_splits(scores: np.ndarray, tk: dict) -> Dict[str, np.ndarray]:
    kind = tk["kind"]
    off = 0
    out: Dict[str, np.ndarray] = {}
    for s in ("train", "cal", "test", "ood"):
        n = len(tk["splits"][s]["y"])
        if kind == "pair":
            seg = scores[off : off + 2 * n]
            out[s] = seg[:n] - seg[n : 2 * n]
            off += 2 * n
        else:
            out[s] = scores[off : off + n]
            off += n
    return out


def _compute_preconditions(
    tasks: Dict[str, dict],
    tic_by_task: Dict[str, Dict[str, np.ndarray]],
) -> pd.DataFrame:
    """Compute LEAKAGE_COLLAPSE (>10% dropped) and label minority-class counts (NOT mean(win))."""
    rows: List[dict] = []
    for tname, tk in tasks.items():
        gmodes = ["cluster_safe_1pp", "ungrouped"] if tk["kind"] == "pair" else ["ungrouped"]
        for gm in gmodes:
            for s_label in ("train", "cal", "test", "full_test", "ood"):
                if s_label == "full_test":
                    y_c = tk["splits"]["cal"]["y"]
                    y_t = tk["splits"]["test"]["y"]
                    f_c = tic_by_task[tname]["cal"]
                    f_t = tic_by_task[tname]["test"]
                    if gm == "cluster_safe_1pp" and "one_pp" in tk["splits"]["cal"]:
                        mc, mt = tk["splits"]["cal"]["one_pp"], tk["splits"]["test"]["one_pp"]
                        y_c, f_c = y_c[mc], f_c[mc]
                        y_t, f_t = y_t[mt], f_t[mt]
                    y = np.concatenate([y_c, y_t])
                    fl = np.concatenate([f_c, f_t])
                else:
                    y = tk["splits"][s_label]["y"]
                    fl = tic_by_task[tname][s_label]
                    if gm == "cluster_safe_1pp" and "one_pp" in tk["splits"][s_label]:
                        m = tk["splits"][s_label]["one_pp"]
                        y, fl = y[m], fl[m]

                n_tot = int(len(y))
                n_drop = int(fl.sum())
                drop_rate = (n_drop / n_tot) if n_tot > 0 else 0.0
                pre_pos = int(y.sum())
                pre_neg = int(n_tot - pre_pos)
                pre_min = min(pre_pos, pre_neg)

                y_clean = y[~fl]
                n_clean = int(len(y_clean))
                post_pos = int(y_clean.sum())
                post_neg = int(n_clean - post_pos)
                post_min = min(post_pos, post_neg)

                rows.append(dict(
                    task=tname, group_mode=gm, split=s_label,
                    n_total=n_tot, n_tic_dropped=n_drop, tic_drop_rate=round(drop_rate, 6),
                    leakage_collapse=bool(drop_rate > LEAKAGE_COLLAPSE_THR),
                    n_clean=n_clean,
                    pre_pos_count=pre_pos, pre_neg_count=pre_neg,
                    pre_minority_count=pre_min,
                    pre_minority_share=round(pre_min / n_tot, 6) if n_tot else 0.0,
                    post_pos_count=post_pos, post_neg_count=post_neg,
                    post_minority_count=post_min,
                    post_minority_share=round(post_min / n_clean, 6) if n_clean else 0.0,
                ))
    return pd.DataFrame(rows)


def _fit_v270_secondary(
    F_tr: pd.DataFrame,
    F_splits: Dict[str, pd.DataFrame],
    hcols: List[str],
    kind: str,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, dict]]:
    if V270 is None:
        return {}, {h: {"v270_available": False, "certifiable": False, "reasons": "claim_v270_not_installed"} for h in hcols}

    R_v270 = {s: pd.DataFrame(index=F_splits[s].index) for s in F_splits}
    meta: Dict[str, dict] = {}
    drop_ties = kind == "pair"

    for hid in hcols:
        reasons: List[str] = []
        certifiable = False
        try:
            san = V270.TextLengthSanitizerV270(("words_diff",)).fit(
                F_tr[["words_diff", hid]],
                feature_cols=(hid,),
                drop_raw_ties=drop_ties,
                allow_small_train=True,
                allow_discrete=True,
                allow_nonlinear=True,
            )
            p = san.params_[hid]
            if p.discrete_score_warning:
                reasons.append("discrete")
            if p.small_train_warning:
                reasons.append("small_train")
            if p.leverage_warning:
                reasons.append("train_leverage")
            if p.linear_assumption_flagged:
                reasons.append("nonlinear")

            eval_refused = False
            split_res = {}
            for s in ("train", "cal", "test", "ood"):
                try:
                    allow_u = not (p.certifiable and s != "train")
                    tr_out = san.transform(
                        F_splits[s][["words_diff", hid]],
                        clip=False,
                        preserve_raw_ties=drop_ties,
                        allow_uncertifiable=allow_u,
                    )[hid]
                    split_res[s] = tr_out.to_numpy(dtype=float)
                except ValueError:
                    eval_refused = True
                    reasons.append(f"eval_leverage_{s}")
                    split_res[s] = san.transform(
                        F_splits[s][["words_diff", hid]],
                        clip=False,
                        preserve_raw_ties=drop_ties,
                        allow_uncertifiable=True,
                    )[hid].to_numpy(dtype=float)

            certifiable = bool(p.certifiable and not eval_refused)
            for s in F_splits:
                R_v270[s][hid] = split_res[s] if certifiable else np.nan
            meta[hid] = {
                "v270_available": True,
                "certifiable": certifiable,
                "n_fit": int(p.n_fit),
                "n_unique_fit": int(p.n_unique_fit),
                "bias_z": float(p.slope_leverage_bias_z),
                "nonlin_rms_z": float(p.nonlin_rms_z),
                "nonlin_p": float(p.nonlin_p_value),
                "reasons": ";".join(reasons) if reasons else "certifiable",
            }
        except Exception as exc:
            for s in F_splits:
                R_v270[s][hid] = np.nan
            meta[hid] = {
                "v270_available": True,
                "certifiable": False,
                "n_fit": 0,
                "n_unique_fit": 0,
                "bias_z": np.nan,
                "nonlin_rms_z": np.nan,
                "nonlin_p": np.nan,
                "reasons": f"fit_error:{type(exc).__name__}:{str(exc)[:80]}",
            }
    return R_v270, meta


def _split_gate(
    kr: np.ndarray,
    nr: np.ndarray,
    kc: np.ndarray,
    nc: np.ndarray,
    al: float,
    ni: float = 0.0,
    tic_on: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ar = kr / np.maximum(nr, 1)
    ac = kc / np.maximum(nc, 1)
    k_u = kc if tic_on else kr
    n_u = nc if tic_on else nr
    acc_u = ac if tic_on else ar
    pv = np.array([exact_p(int(k), int(n), P0 - ni) if n >= MIN_N else 1.0 for k, n in zip(k_u, n_u)])
    pass_ = (n_u >= MIN_N) & (pv <= al)
    if tic_on:
        leak = (nc >= MIN_N) & (ar >= P0) & (ac < P0) & ((ar - ac) > C.MAX_DIFFICULTY_GAP)
        sel = (nc >= MIN_N) & (((ac - ar) > C.MAX_DIFFICULTY_GAP) | ((ar < P0) & (P0 <= ac)))
    else:
        leak = np.zeros_like(pass_, dtype=bool)
        sel = np.zeros_like(pass_, dtype=bool)
    return pass_, leak, sel, acc_u, pv


def stage_analyze(
    model_specs: List[Tuple[str, pathlib.Path, pathlib.Path]],
    data_root: pathlib.Path = DATA_ROOT,
    shp_dir: pathlib.Path = SHP_DIR,
    out_dir: pathlib.Path = OUT_DIR,
    b_rw: int = B_RW,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_partb_tasks(data_root=data_root, shp_dir=shp_dir)
    det = C.TextPromptShortcutDetector()

    wd_by_task: Dict[str, Dict[str, np.ndarray]] = {}
    tic_by_task: Dict[str, Dict[str, np.ndarray]] = {}
    for tname, tk in tasks.items():
        wd_by_task[tname] = {}
        tic_by_task[tname] = {}
        for s in ("train", "cal", "test", "ood"):
            sp = tk["splits"][s]
            wa = _word_counts(sp["a"])
            if tk["kind"] == "pair":
                wb = _word_counts(sp["b"])
                wd_by_task[tname][s] = wa - wb
                tic_by_task[tname][s] = np.asarray(det.flag_shortcuts(sp["a"], sp["b"]), dtype=bool)
            else:
                wd_by_task[tname][s] = wa
                tic_by_task[tname][s] = np.asarray(det.flag_shortcuts(sp["a"], [""] * len(sp["a"])), dtype=bool)

    precond_df = _compute_preconditions(tasks, tic_by_task)
    precond_df.to_csv(out_dir / "partb_preconditions.csv", index=False)

    exclusions_rows: List[dict] = []
    ast_rows: List[dict] = []
    rule_rows: List[dict] = []
    w1_rows: List[dict] = []
    churn_rows: List[dict] = []
    sparse_rows: List[dict] = []
    hyp_detail_rows: List[dict] = []
    v270_refusal_rows: List[dict] = []

    rw_rng = np.random.default_rng(RW_SEED)

    sandbox_path = ROOT / "sims" / "sandbox_run.py"
    sandbox_sha = _sha256_bytes(sandbox_path.read_bytes()) if sandbox_path.exists() else ""
    task_text_shas: Dict[str, str] = {}
    for tname, tk in tasks.items():
        all_t: List[str] = []
        for s in ("train", "cal", "test", "ood"):
            sp = tk["splits"][s]
            all_t.extend(sp["a"])
            if sp["b"] is not None:
                all_t.extend(sp["b"])
        task_text_shas[tname] = _sha256_bytes(json.dumps(all_t).encode("utf-8"))

    for model_name, resp_path, cache_dir in model_specs:
        for parse_mode in ("repaired", "strict"):
            hyps, call_excl, _ = load_hyps(resp_path, parse_mode=parse_mode)
            hid_to_ast = {h["hid"]: h["ast_h"] for h in hyps}
            for ex in call_excl:
                exclusions_rows.append({"model": model_name, **ex})

            # Pass 1: Load all 4 tasks' valid hypotheses & compute strict/selected totals across the whole model
            # (Needed for exact m = model_total <= 384 / selected <= 144!)
            per_task: Dict[str, dict] = {}
            for tname in TASK_NAMES:
                tk = tasks[tname]
                kind = tk["kind"]
                H_t = [h for h in hyps if h["task"] == tname]

                sc_valid: Dict[str, np.ndarray] = {}
                for h in H_t:
                    cache_key = compute_score_cache_key(
                        h["hid"], h["code"], task_text_shas[tname], sandbox_sha
                    )
                    d = load_cached_score_entry(cache_dir, cache_key)
                    if d is None:
                        exclusions_rows.append(dict(
                            model=model_name, job_id=h["job_id"], task=tname, arm=h["arm"], seed=h["seed"],
                            hid=h["hid"], stage="score", parse_mode=parse_mode, reason="missing_cache",
                        ))
                        continue
                    if d.get("status") != "ok" or d.get("scores") is None:
                        exclusions_rows.append(dict(
                            model=model_name, job_id=h["job_id"], task=tname, arm=h["arm"], seed=h["seed"],
                            hid=h["hid"], stage="score", parse_mode=parse_mode, reason=f"sandbox_{d.get('status')}",
                        ))
                        continue
                    arr = np.array([np.nan if v is None else float(v) for v in d["scores"]], dtype=float)
                    nan_frac = float(np.isnan(arr).mean())
                    if nan_frac > MAX_NAN_FRAC:
                        exclusions_rows.append(dict(
                            model=model_name, job_id=h["job_id"], task=tname, arm=h["arm"], seed=h["seed"],
                            hid=h["hid"], stage="score", parse_mode=parse_mode, reason=f"nan_over_1pct({nan_frac:.4f})",
                        ))
                        continue
                    sc_valid[h["hid"]] = np.nan_to_num(arr, nan=0.0)

                hv = [h for h in H_t if h["hid"] in sc_valid]
                hcols = [h["hid"] for h in hv]

                for arm in ARMS:
                    h_arm_all = [h for h in H_t if h["arm"] == arm]
                    h_arm_val = [h for h in hv if h["arm"] == arm]
                    ast_rows.append(dict(
                        model=model_name, parse_mode=parse_mode, task=tname, arm=arm,
                        n_parsed=len(h_arm_all), n_valid_scored=len(h_arm_val),
                        n_unique_ast_parsed=len({h["ast_h"] for h in h_arm_all}),
                        n_unique_ast_valid=len({h["ast_h"] for h in h_arm_val}),
                    ))

                if not hv:
                    per_task[tname] = dict(hv=[], hcols=[], selected=set())
                    continue

                sliced = {h["hid"]: _slice_task_splits(sc_valid[h["hid"]], tk) for h in hv}
                F_splits: Dict[str, pd.DataFrame] = {}
                for s in ("train", "cal", "test", "ood"):
                    df_s = pd.DataFrame({hid: sliced[hid][s] for hid in hcols})
                    df_s["words_diff"] = wd_by_task[tname][s]
                    F_splits[s] = df_s

                san_v262 = C.TextLengthSanitizer(("words_diff",)).fit(F_splits["train"], feature_cols=hcols)
                R_noclip = {s: san_v262.transform(F_splits[s], clip=False) for s in F_splits}
                R_clip = {s: san_v262.transform(F_splits[s], clip=True) for s in F_splits}

                R_v270, v270_meta = _fit_v270_secondary(F_splits["train"], F_splits, hcols, kind)
                if parse_mode == "repaired":
                    for h in hv:
                        v270_refusal_rows.append(dict(
                            model=model_name, task=tname, arm=h["arm"], seed=h["seed"], hid=h["hid"],
                            **v270_meta.get(h["hid"], {}),
                        ))

                med_raw = {hid: float(np.nanmedian(F_splits["train"][hid])) for hid in hcols}
                med_noclip = {hid: float(np.nanmedian(R_noclip["train"][hid])) for hid in hcols}
                med_clip = {hid: float(np.nanmedian(R_clip["train"][hid])) for hid in hcols}
                med_v270 = {
                    hid: (float(np.nanmedian(R_v270["train"][hid])) if (R_v270 and np.isfinite(R_v270["train"][hid]).any()) else np.nan)
                    for hid in hcols
                }

                # Sparse-feature residualization check (B-P2 evidence on full cal+test)
                if parse_mode == "repaired":
                    wd_ct = np.concatenate([wd_by_task[tname]["cal"], wd_by_task[tname]["test"]])
                    for h in hv:
                        hid = h["hid"]
                        xr = np.concatenate([F_splits["cal"][hid].to_numpy(float), F_splits["test"][hid].to_numpy(float)])
                        xs = np.concatenate([R_noclip["cal"][hid].to_numpy(float), R_noclip["test"][hid].to_numpy(float)])
                        if kind == "pair":
                            tie_mask = np.abs(xr) < TIE_TOL
                            created = int(np.sum(tie_mask & (np.abs(xs) >= TIE_TOL)))
                        else:
                            tie_mask = np.abs(xr - med_raw[hid]) < TIE_TOL
                            created = int(np.sum(tie_mask & (np.abs(xs - med_noclip[hid]) >= TIE_TOL)))
                        corr_wd = float(np.corrcoef(xr, wd_ct)[0, 1]) if (np.std(xr) > 1e-12 and np.std(wd_ct) > 1e-12) else 0.0
                        sparse_rows.append(dict(
                            model=model_name, task=tname, arm=h["arm"], hid=hid,
                            n_eval_total=len(xr),
                            raw_tie_rate=float(tie_mask.mean()),
                            ties_broken_by_v1=created,
                            corr_raw_wd=corr_wd,
                        ))

                def _make_wins(s: str, hid: str, resid_mode: str,
                               F_s=F_splits, R_nc=R_noclip, R_cl=R_clip, R_27=R_v270,
                               m_raw=med_raw, m_nc=med_noclip, m_cl=med_clip, m_27=med_v270,
                               tk_ref=tk, v27_m=v270_meta) -> np.ndarray:
                    Xr = F_s[s][hid].to_numpy(dtype=float)
                    y = tk_ref["splits"][s]["y"]
                    k_ = tk_ref["kind"]
                    if resid_mode == "raw":
                        if k_ == "pair":
                            w = ((Xr > 0.0) == y).astype(float)
                            w[(np.abs(Xr) < TIE_TOL) | ~np.isfinite(Xr)] = np.nan
                            return w
                        return ((Xr > m_raw[hid]) == y).astype(float)
                    elif resid_mode == "pair_tie_preserving":
                        Xs = R_nc[s][hid].to_numpy(dtype=float)
                        if k_ == "pair":
                            w = ((Xs > 0.0) == y).astype(float)
                            w[(np.abs(Xr) < TIE_TOL) | ~np.isfinite(Xr) | ~np.isfinite(Xs)] = np.nan
                            return w
                        return ((Xs > m_nc[hid]) == y).astype(float)
                    elif resid_mode == "v1_clip_false":
                        Xs = R_nc[s][hid].to_numpy(dtype=float)
                        if k_ == "pair":
                            w = ((Xs > 0.0) == y).astype(float)
                            w[(np.abs(Xs) < TIE_TOL) | ~np.isfinite(Xs)] = np.nan
                            return w
                        return ((Xs > m_nc[hid]) == y).astype(float)
                    elif resid_mode == "v1_clip_true":
                        Xs = R_cl[s][hid].to_numpy(dtype=float)
                        if k_ == "pair":
                            w = ((Xs > 0.0) == y).astype(float)
                            w[(np.abs(Xs) < TIE_TOL) | ~np.isfinite(Xs)] = np.nan
                            return w
                        return ((Xs > m_cl[hid]) == y).astype(float)
                    elif resid_mode == "v270_secondary":
                        if not R_27 or not v27_m.get(hid, {}).get("certifiable", False):
                            return np.full(len(y), np.nan, dtype=float)
                        Xs = R_27[s][hid].to_numpy(dtype=float)
                        if k_ == "pair":
                            w = ((Xs > 0.0) == y).astype(float)
                            w[(np.abs(Xr) < TIE_TOL) | ~np.isfinite(Xr) | ~np.isfinite(Xs)] = np.nan
                            return w
                        return ((Xs > m_27[hid]) == y).astype(float)
                    raise ValueError(f"Unknown resid_mode={resid_mode!r}")

                # Exact preregistered selection: top-3 per call by train accuracy with train_nn >= 50
                train_acc_map: Dict[str, float] = {}
                train_nn_map: Dict[str, int] = {}
                by_call: Dict[Tuple[str, int], List[str]] = {}
                for h in hv:
                    hid = h["hid"]
                    w_tr = _make_wins("train", hid, "pair_tie_preserving")
                    if kind == "pair" and tk["primary_group"] == "cluster_safe_1pp":
                        w_tr = w_tr[tk["splits"]["train"]["one_pp"]]
                    nn = int((~np.isnan(w_tr)).sum())
                    train_nn_map[hid] = nn
                    train_acc_map[hid] = float(np.nanmean(w_tr)) if nn > 0 else np.nan
                    by_call.setdefault((h["arm"], h["seed"]), []).append(hid)

                selected_set: Set[str] = set()
                for _, call_hids in by_call.items():
                    elig = [x for x in call_hids if train_nn_map[x] >= MIN_N and np.isfinite(train_acc_map[x])]
                    elig_sorted = sorted(elig, key=lambda x: (-train_acc_map[x], x))
                    selected_set.update(elig_sorted[:SELECTED_TOP_K])

                per_task[tname] = dict(
                    hv=hv, hcols=hcols, selected=selected_set,
                    train_acc=train_acc_map, train_nn=train_nn_map,
                    wins_fn=_make_wins, v270_meta=v270_meta,
                )

            valid_total_model = sum(len(per_task[t]["hv"]) for t in TASK_NAMES)
            sel_total_model = sum(len(per_task[t]["selected"]) for t in TASK_NAMES)

            # Helper to evaluate all 15 rules + W1 intermediate sets for one (task, resid_mode, group_mode, tic_on, sel_mode, m_def)
            def _eval_task_config(
                tname: str,
                resid_mode: str,
                group_mode: str,
                tic_on: bool,
                sel_mode: str,
                m_def: str,
                emit_details: bool = False,
            ) -> Tuple[Dict[str, Set[str]], Dict[str, Dict[str, int]]]:
                tk = tasks[tname]
                ptk = per_task[tname]
                hv = ptk["hv"]
                if not hv:
                    return {}, {}

                pool_all = hv if sel_mode == "strict" else [h for h in hv if h["hid"] in ptk["selected"]]
                wins_fn = ptk["wins_fn"]

                def _gmask(s: str) -> np.ndarray:
                    n = len(tk["splits"][s]["y"])
                    if group_mode == "cluster_safe_1pp" and "one_pp" in tk["splits"][s]:
                        return tk["splits"][s]["one_pp"]
                    return np.ones(n, dtype=bool)

                task_sets: Dict[str, Set[str]] = {}
                per_arm_counts: Dict[str, Dict[str, int]] = {}

                for arm in ARMS:
                    sub = [h["hid"] for h in pool_all if h["arm"] == arm]
                    if not sub:
                        continue
                    k_eval = len(sub)
                    if m_def == "m_arm_task":
                        m_val = k_eval
                    else:
                        m_val = valid_total_model if sel_mode == "strict" else sel_total_model
                    m_val = max(int(m_val), k_eval)

                    def _collect(s: str):
                        gm = _gmask(s)
                        fl = tic_by_task[tname][s][gm]
                        kr, nr, kc, nc = [], [], [], []
                        w_clean_cols = []
                        for hid in sub:
                            w = wins_fn(s, hid, resid_mode)[gm]
                            ok = ~np.isnan(w)
                            okc = ok & (~fl if tic_on else True)
                            kr.append(int(np.nansum(w)))
                            nr.append(int(ok.sum()))
                            kc.append(int(np.nansum(w[okc])))
                            nc.append(int(okc.sum()))
                            w_clean_cols.append(np.where(fl if tic_on else False, np.nan, w))
                        return (
                            np.array(kr), np.array(nr), np.array(kc), np.array(nc),
                            np.column_stack(w_clean_cols),
                        )

                    c_st = _collect("cal")
                    t_st = _collect("test")
                    o_st = _collect("ood")

                    a_m = ALPHA / m_val
                    sq_a = math.sqrt(a_m)
                    a_step = ALPHA * (k_eval / m_val)

                    cs, cl, cse, cacc, pc = _split_gate(*c_st[:4], al=a_m, ni=0.0, tic_on=tic_on)
                    ts, tl, tse, tacc, pt = _split_gate(*t_st[:4], al=a_m, ni=0.0, tic_on=tic_on)
                    csq, _, _, _, _ = _split_gate(*c_st[:4], al=sq_a, ni=0.0, tic_on=tic_on)
                    tsq, _, _, _, _ = _split_gate(*t_st[:4], al=sq_a, ni=0.0, tic_on=tic_on)
                    os_, ol, ose, oacc, po = _split_gate(*o_st[:4], al=a_m, ni=OOD_NI, tic_on=tic_on)
                    sh_ok = np.abs(cacc - oacc) <= OOD_SHIFT

                    in_v = (cs & ~cl & ~cse) & (ts & ~tl & ~tse)
                    in_sq = (csq & ~cl & ~cse) & (tsq & ~tl & ~tse)
                    ood_ni = os_ & ~ol & ~ose
                    ood_2s = ood_ni & sh_ok

                    # Pooled clean & raw
                    kp_c = (c_st[2] + t_st[2]) if tic_on else (c_st[0] + t_st[0])
                    np_c = (c_st[3] + t_st[3]) if tic_on else (c_st[1] + t_st[1])
                    kp_r = c_st[0] + t_st[0]
                    np_r = c_st[1] + t_st[1]

                    pp_c = np.array([exact_p(int(k), int(n), P0) if n >= MIN_N else 1.0 for k, n in zip(kp_c, np_c)])
                    pp_r = np.array([exact_p(int(k), int(n), P0) if n >= 1 else 1.0 for k, n in zip(kp_r, np_r)])
                    pp50_r = np.array([exact_p(int(k), int(n), 0.50) if n >= 1 else 1.0 for k, n in zip(kp_r, np_r)])
                    le_c = np.array([log_e_unif(int(k), int(n), P0) if n >= MIN_N else 0.0 for k, n in zip(kp_c, np_c)])

                    # Adaptive split & screen_10 (exact v2_layer2_reanalysis.py formulas)
                    n_cal_u = c_st[3] if tic_on else c_st[1]
                    n_tst_u = t_st[3] if tic_on else t_st[1]
                    S_ad = cs & ~cl & ~cse
                    ad_ok = S_ad & (n_tst_u >= MIN_N) & (pt <= ALPHA / max(int(S_ad.sum()), 1))
                    S_10 = (n_cal_u >= MIN_N) & (pc <= 0.10) & ~cl & ~cse
                    sc10_ok = S_10 & (n_tst_u >= MIN_N) & (pt <= ALPHA / max(int(S_10.sum()), 1))

                    # Romano-Wolf (scaled by k_eval / m_val via rw_stepdown)
                    pool_mat = np.vstack([c_st[4], t_st[4]])
                    rw_ok = (np_c >= MIN_N) & rw_stepdown(pool_mat, m_val, rw_rng, B=b_rw, alpha=ALPHA)

                    masks = {
                        # 15 preregistered rules
                        "claim_v262_2sided": in_v & ood_2s,
                        "claim_ni_only": in_v & ood_ni,
                        "claim_sqrt_2sided": in_sq & ood_2s,
                        "claim_sqrt_ni": in_sq & ood_ni,
                        "pooled_bonf": (np_c >= MIN_N) & (pp_c <= a_m),
                        "holm_pooled": (np_c >= MIN_N) & holm_vec(pp_c, a_step),
                        "pooled_guard": (np_c >= MIN_N) & (pp_c <= a_m) & (cacc >= P0) & (tacc >= P0),
                        "adaptive_split": ad_ok,
                        "screen_10": sc10_ok,
                        "rw_pooled": rw_ok,
                        "e_unif_bonf": (np_c >= MIN_N) & (le_c >= math.log(m_val / ALPHA)),
                        "e_unif_holm": (np_c >= MIN_N) & e_holm_vec(le_c, a_step),
                        "uncorr_050": (np_r >= 1) & (pp50_r <= ALPHA) & (kp_r / np.maximum(np_r, 1) > 0.50),
                        "uncorr_055": (np_r >= 1) & (pp_r <= ALPHA),
                        "bh_pooled": (np_c >= MIN_N) & bh_vec(pp_c, a_step),
                        # Intermediate W1 ablation sets (not emitted to 15-rule summary unless requested)
                        "_twosplit_bonf": cs & ts,
                        "_claim_v262_in": in_v,
                        "_claim_sqrt_in": in_sq,
                    }

                    per_arm_counts[arm] = {}
                    for rname, mk in masks.items():
                        s_set = task_sets.setdefault(rname, set())
                        for j, flag in enumerate(mk):
                            if flag:
                                s_set.add(sub[j])
                        per_arm_counts[arm][rname] = int(mk.sum())

                        if rname in RULE_METADATA:
                            chosen_hids = [sub[j] for j, fl in enumerate(mk) if fl]
                            rule_rows.append(dict(
                                model=model_name, parse_mode=parse_mode, selection=sel_mode,
                                m_def=m_def, m_value=m_val, resid_mode=resid_mode,
                                group_mode=group_mode, tic_on=tic_on,
                                is_primary_config=bool(
                                    parse_mode == "repaired"
                                    and resid_mode == "pair_tie_preserving"
                                    and group_mode == tk["primary_group"]
                                    and tic_on == tk["primary_tic"]
                                ),
                                task=tname, arm=arm, rule=rname,
                                fwer_admissible=RULE_METADATA[rname]["fwer_admissible"],
                                reference_only=RULE_METADATA[rname]["reference_only"],
                                n_hyps_in_arm=k_eval,
                                n_certified=int(mk.sum()),
                                n_unique_ast_certified=len({hid_to_ast[x] for x in chosen_hids}),
                                rate_certified=float(mk.sum() / k_eval),
                            ))

                    if emit_details:
                        for j, hid in enumerate(sub):
                            hyp_detail_rows.append(dict(
                                model=model_name, task=tname, arm=arm, hid=hid, ast_h=hid_to_ast[hid],
                                train_nn=ptk["train_nn"][hid], train_acc=ptk["train_acc"][hid],
                                n_cal_clean=int(n_cal_u[j]), n_test_clean=int(n_tst_u[j]),
                                n_ood_clean=int(o_st[3][j] if tic_on else o_st[1][j]),
                                acc_cal=float(cacc[j]), acc_test=float(tacc[j]),
                                acc_pool=float(kp_c[j] / max(int(np_c[j]), 1)),
                                acc_ood=float(oacc[j]), ood_shift=float(abs(cacc[j] - oacc[j])),
                                p_cal=float(pc[j]), p_test=float(pt[j]), p_pool=float(pp_c[j]), p_ood=float(po[j]),
                                holm_pooled=bool(masks["holm_pooled"][j]),
                                rw_pooled=bool(masks["rw_pooled"][j]),
                                e_unif_holm=bool(masks["e_unif_holm"][j]),
                                claim_v262_2sided=bool(masks["claim_v262_2sided"][j]),
                                claim_ni_only=bool(masks["claim_ni_only"][j]),
                                claim_sqrt_2sided=bool(masks["claim_sqrt_2sided"][j]),
                                claim_sqrt_ni=bool(masks["claim_sqrt_ni"][j]),
                                v270_certifiable=bool(ptk["v270_meta"].get(hid, {}).get("certifiable", False)),
                                v270_reasons=str(ptk["v270_meta"].get(hid, {}).get("reasons", "")),
                            ))
                return task_sets, per_arm_counts

            # Pass 2: Execute evaluation grid + item-level churn + W1 ladder
            for tname in TASK_NAMES:
                tk = tasks[tname]
                if not per_task[tname]["hv"]:
                    continue
                gmodes = ["cluster_safe_1pp", "ungrouped"] if tk["kind"] == "pair" else ["ungrouped"]
                tic_modes = [tk["primary_tic"], not tk["primary_tic"]]
                resid_modes = (
                    ["pair_tie_preserving", "raw", "v1_clip_false", "v1_clip_true", "v270_secondary"]
                    if parse_mode == "repaired"
                    else ["pair_tie_preserving"]
                )

                for sel_mode in ("strict", "selected"):
                    for m_def in ("m_arm_task", "m_model_total"):
                        sets_cache: Dict[Tuple[str, str, bool], Dict[str, Set[str]]] = {}

                        for resid_mode in resid_modes:
                            for gm in gmodes:
                                for tic_on in tic_modes:
                                    is_prim_gt = (gm == tk["primary_group"]) and (tic_on == tk["primary_tic"])
                                    # Run all (gm, tic) for primary resid_mode, and primary (gm, tic) for secondary resid modes
                                    # Exception: on SHP tasks also run ungrouped for raw/v1 to support B-P2/B-P3 churn checks
                                    if resid_mode != "pair_tie_preserving" and not is_prim_gt:
                                        if not (tk["kind"] == "pair" and tic_on == tk["primary_tic"] and resid_mode in ("raw", "v1_clip_false", "v1_clip_true")):
                                            continue

                                    emit_det = (
                                        parse_mode == "repaired"
                                        and resid_mode == "pair_tie_preserving"
                                        and is_prim_gt
                                        and sel_mode == "strict"
                                        and m_def == "m_arm_task"
                                    )
                                    t_sets, _ = _eval_task_config(
                                        tname, resid_mode, gm, tic_on, sel_mode, m_def, emit_details=emit_det
                                    )
                                    sets_cache[(resid_mode, gm, tic_on)] = t_sets

                        # W1 ablation ladder (repaired mode, primary group & primary tic)
                        if parse_mode == "repaired":
                            pg, ptic = tk["primary_group"], tk["primary_tic"]
                            s_raw = sets_cache.get(("raw", pg, False)) or sets_cache.get(("raw", pg, ptic))
                            s_prim = sets_cache.get(("pair_tie_preserving", pg, ptic))
                            if s_raw and s_prim:
                                ladder = [
                                    ("1_uncorr_050_raw", s_raw["uncorr_050"]),
                                    ("2_uncorr_055_raw", s_raw["uncorr_055"]),
                                    ("3_pooled_bonf_raw", s_raw["pooled_bonf"]),
                                    ("4_pooled_bonf_san", s_prim["pooled_bonf"]),
                                    ("5_twosplit_bonf_san", s_prim["_twosplit_bonf"]),
                                    ("6_claim_v262_in", s_prim["_claim_v262_in"]),
                                    ("7_claim_v262_2sided", s_prim["claim_v262_2sided"]),
                                    ("8_claim_ni_only", s_prim["claim_ni_only"]),
                                    ("9_claim_sqrt_2sided", s_prim["claim_sqrt_2sided"]),
                                    ("10_claim_sqrt_ni", s_prim["claim_sqrt_ni"]),
                                ]
                                for step_name, st in ladder:
                                    w1_rows.append(dict(
                                        model=model_name, parse_mode=parse_mode, selection=sel_mode,
                                        m_def=m_def, task=tname, group_mode=pg, tic_on=ptic,
                                        step=step_name, count=len(st),
                                        unique_ast=len({hid_to_ast[x] for x in st}),
                                    ))

                            # Item-level churn (strict, m_arm_task for crispness + m_model_total)
                            if sel_mode == "strict":
                                toggles = []
                                for gm in gmodes:
                                    k_raw = ("raw", gm, ptic)
                                    k_ptp = ("pair_tie_preserving", gm, ptic)
                                    k_v1f = ("v1_clip_false", gm, ptic)
                                    k_v1t = ("v1_clip_true", gm, ptic)
                                    if k_raw in sets_cache and k_ptp in sets_cache:
                                        toggles.append((f"raw->pair_tie_preserving[{gm}]", sets_cache[k_raw], sets_cache[k_ptp]))
                                    if k_raw in sets_cache and k_v1f in sets_cache:
                                        toggles.append((f"raw->v1_clip_false[{gm}]", sets_cache[k_raw], sets_cache[k_v1f]))
                                    if k_v1f in sets_cache and k_ptp in sets_cache:
                                        toggles.append((f"v1_clip_false->pair_tie_preserving[{gm}]", sets_cache[k_v1f], sets_cache[k_ptp]))
                                    if k_v1t in sets_cache and k_ptp in sets_cache:
                                        toggles.append((f"v1_clip_true->pair_tie_preserving[{gm}]", sets_cache[k_v1t], sets_cache[k_ptp]))
                                if ("pair_tie_preserving", pg, True) in sets_cache and ("pair_tie_preserving", pg, False) in sets_cache:
                                    toggles.append((f"tic_on->tic_off[{pg}]", sets_cache[("pair_tie_preserving", pg, True)], sets_cache[("pair_tie_preserving", pg, False)]))
                                if tk["kind"] == "pair" and ("pair_tie_preserving", "ungrouped", ptic) in sets_cache and ("pair_tie_preserving", "cluster_safe_1pp", ptic) in sets_cache:
                                    toggles.append(("ungrouped->cluster_safe_1pp", sets_cache[("pair_tie_preserving", "ungrouped", ptic)], sets_cache[("pair_tie_preserving", "cluster_safe_1pp", ptic)]))

                                for tlabel, sa, sb in toggles:
                                    for rname in ("holm_pooled", "rw_pooled", "claim_v262_2sided", "claim_sqrt_2sided", "claim_sqrt_ni"):
                                        a_s, b_s = sa[rname], sb[rname]
                                        churn_rows.append(dict(
                                            model=model_name, parse_mode=parse_mode, selection=sel_mode,
                                            m_def=m_def, task=tname, rule=rname, toggle=tlabel,
                                            n_before=len(a_s), n_after=len(b_s),
                                            entered=len(b_s - a_s), exited=len(a_s - b_s),
                                            entered_ids=";".join(sorted(b_s - a_s))[:500],
                                            exited_ids=";".join(sorted(a_s - b_s))[:500],
                                        ))

    # Write aggregate tables (zero raw text)
    excl_df = pd.DataFrame(exclusions_rows)
    ast_df = pd.DataFrame(ast_rows)
    rule_df = pd.DataFrame(rule_rows)
    w1_df = pd.DataFrame(w1_rows)
    churn_df = pd.DataFrame(churn_rows)
    sparse_df = pd.DataFrame(sparse_rows)
    hyp_df = pd.DataFrame(hyp_detail_rows)
    v270_df = pd.DataFrame(v270_refusal_rows)

    excl_df.to_csv(out_dir / "partb_exclusions_ledger.csv", index=False)
    ast_df.to_csv(out_dir / "partb_ast_dedup.csv", index=False)
    rule_df.to_csv(out_dir / "partb_rule_summary.csv", index=False)
    w1_df.to_csv(out_dir / "partb_w1_ladder.csv", index=False)
    churn_df.to_csv(out_dir / "partb_item_churn.csv", index=False)
    sparse_df.to_csv(out_dir / "partb_sparse_resid_check.csv", index=False)
    hyp_df.to_csv(out_dir / "partb_hypothesis_details.csv", index=False)
    v270_df.to_csv(out_dir / "partb_v270_refusals.csv", index=False)

    # Compact primary totals (repaired vs strict side by side, both m_defs)
    if not rule_df.empty:
        prim = rule_df[
            (rule_df["resid_mode"] == "pair_tie_preserving")
            & (
                ((rule_df["task"] == "dreaddit") & (rule_df["group_mode"] == "ungrouped") & (rule_df["tic_on"] == True))
                | ((rule_df["task"] == "gptgc_detect") & (rule_df["group_mode"] == "ungrouped") & (rule_df["tic_on"] == False))
                | ((rule_df["task"].isin(["shp_matched", "shp_upward_w4"])) & (rule_df["group_mode"] == "cluster_safe_1pp") & (rule_df["tic_on"] == True))
            )
        ]
        pivot = prim.groupby(["model", "parse_mode", "selection", "m_def", "rule"], as_index=False)[
            ["n_certified", "n_unique_ast_certified"]
        ].sum()
        pivot.to_csv(out_dir / "partb_primary_totals.csv", index=False)

    # Evaluate exact B-P1 .. B-P6 verdicts (PREREGISTRATION_V2_PART_B.md §4)
    bp_df = _evaluate_bp_verdicts(rule_df, w1_df, churn_df, sparse_df, precond_df)
    bp_df.to_csv(out_dir / "partb_bp_verdicts.csv", index=False)

    print(
        f"[analyze] Wrote 10 aggregate CSVs to {out_dir} "
        f"(rule_rows={len(rule_df)}, w1_rows={len(w1_df)}, churn_rows={len(churn_df)}, "
        f"bp_verdicts={len(bp_df)}, exclusions={len(excl_df)})"
    )


def _evaluate_bp_verdicts(
    rule_df: pd.DataFrame,
    w1_df: pd.DataFrame,
    churn_df: pd.DataFrame,
    sparse_df: pd.DataFrame,
    precond_df: pd.DataFrame,
) -> pd.DataFrame:
    """Automated evaluation of pre-registered predictions B-P1 through B-P6."""
    verdicts: List[dict] = []
    models = sorted(rule_df["model"].unique()) if not rule_df.empty else []

    # B-P1: On dreaddit & gptgc_detect (tic-off), drop from uncorr_050 to claim_v262_2sided
    # dominated by 0.55 margin + multiplicity + two-split rather than selection/leakage guards.
    if not w1_df.empty:
        sub = w1_df[(w1_df["selection"] == "strict") & (w1_df["m_def"] == "m_arm_task") & (w1_df["task"].isin(["dreaddit", "gptgc_detect"]))]
        piv = sub.groupby("step")["count"].sum()
        n0 = int(piv.get("1_uncorr_050_raw", 0))
        n5 = int(piv.get("5_twosplit_bonf_san", 0))
        n6 = int(piv.get("6_claim_v262_in", 0))
        n7 = int(piv.get("7_claim_v262_2sided", 0))
        drop_core = n0 - n5
        drop_guards = n5 - n6
        supported = bool(n0 > n7 and drop_core > drop_guards)
        verdicts.append(dict(
            prediction="B-P1", parse_mode="repaired",
            verdict="SUPPORTED" if supported else "NOT_SUPPORTED",
            evidence=f"dreaddit+gptgc uncorr_050={n0} -> twosplit_bonf={n5} (core_drop={drop_core}) -> claim_v262_in={n6} (guard_drop={drop_guards}) -> 2sided={n7}",
        ))

    # B-P2: On SHP tasks, v1 creates sparse-feature tie-breaking churn (entered > 0); pair_tie_preserving eliminates it.
    if not churn_df.empty and not sparse_df.empty:
        shp_sp = sparse_df[sparse_df["task"].isin(["shp_matched", "shp_upward_w4"]) & (sparse_df["raw_tie_rate"] >= 0.50)]
        n_hi_tie_broken = int((shp_sp["ties_broken_by_v1"] > 0).sum()) if len(shp_sp) else 0
        c_v1 = churn_df[(churn_df["m_def"] == "m_arm_task") & (churn_df["task"].isin(["shp_matched", "shp_upward_w4"])) & (churn_df["toggle"].str.startswith("raw->v1_clip_false"))]
        c_fix = churn_df[(churn_df["m_def"] == "m_arm_task") & (churn_df["task"].isin(["shp_matched", "shp_upward_w4"])) & (churn_df["toggle"].str.startswith("v1_clip_false->pair_tie_preserving"))]
        ent_v1 = int(c_v1["entered"].sum()) if len(c_v1) else 0
        ex_fix = int(c_fix["exited"].sum()) if len(c_fix) else 0
        ent_fix = int(c_fix["entered"].sum()) if len(c_fix) else 0
        supported = bool(ent_v1 > 0 and ex_fix > 0 and ent_fix == 0)
        verdicts.append(dict(
            prediction="B-P2", parse_mode="repaired",
            verdict="SUPPORTED" if supported else "NOT_SUPPORTED",
            evidence=f"SHP high-tie(>=50%) broken_by_v1={n_hi_tie_broken}/{len(shp_sp)}; raw->v1 entered={ent_v1}; v1->pair_tie_preserving exited={ex_fix}, entered={ent_fix}",
        ))

    # B-P3: On shp_upward_w4 (ungrouped & 1pp), claim_sqrt_ni >= claim_sqrt_2sided (and check strictly >)
    if not rule_df.empty:
        for pmode in ("repaired", "strict"):
            sub = rule_df[
                (rule_df["parse_mode"] == pmode) & (rule_df["selection"] == "strict")
                & (rule_df["m_def"] == "m_arm_task") & (rule_df["resid_mode"] == "pair_tie_preserving")
                & (rule_df["task"] == "shp_upward_w4") & (rule_df["tic_on"] == True)
                & (rule_df["rule"].isin(["claim_sqrt_ni", "claim_sqrt_2sided"]))
            ]
            if sub.empty:
                continue
            g = sub.groupby(["group_mode", "rule"])["n_certified"].sum().unstack(fill_value=0)
            ge_all = all(int(g.loc[gm, "claim_sqrt_ni"]) >= int(g.loc[gm, "claim_sqrt_2sided"]) for gm in g.index)
            gt_any = any(int(g.loc[gm, "claim_sqrt_ni"]) > int(g.loc[gm, "claim_sqrt_2sided"]) for gm in g.index)
            ev = "; ".join(f"{gm}: ni={int(g.loc[gm,'claim_sqrt_ni'])} vs 2s={int(g.loc[gm,'claim_sqrt_2sided'])}" for gm in g.index)
            verdicts.append(dict(
                prediction="B-P3", parse_mode=pmode,
                verdict="SUPPORTED" if (ge_all and gt_any) else ("PARTIAL_TIE" if ge_all else "NOT_SUPPORTED"),
                evidence=ev,
            ))

    # B-P4: Across all models on SHP tasks, ungrouped > cluster_safe_1pp under holm_pooled, rw_pooled, claim_sqrt_ni
    if not rule_df.empty:
        for pmode in ("repaired", "strict"):
            sub = rule_df[
                (rule_df["parse_mode"] == pmode) & (rule_df["selection"] == "strict")
                & (rule_df["m_def"] == "m_arm_task") & (rule_df["resid_mode"] == "pair_tie_preserving")
                & (rule_df["task"].isin(["shp_matched", "shp_upward_w4"])) & (rule_df["tic_on"] == True)
                & (rule_df["rule"].isin(["holm_pooled", "rw_pooled", "claim_sqrt_ni"]))
            ]
            if sub.empty:
                continue
            g = sub.groupby(["model", "rule", "group_mode"])["n_certified"].sum().unstack(fill_value=0)
            if "ungrouped" in g.columns and "cluster_safe_1pp" in g.columns:
                checks = [int(row["ungrouped"]) > int(row["cluster_safe_1pp"]) for _, row in g.iterrows()]
                n_ok = sum(checks)
                verdicts.append(dict(
                    prediction="B-P4", parse_mode=pmode,
                    verdict="SUPPORTED" if all(checks) else "NOT_SUPPORTED",
                    evidence=f"{n_ok}/{len(checks)} (model, rule) pairs have ungrouped > cluster_safe_1pp",
                ))

    # B-P5: Across all models, claim_v262_2sided < claim_sqrt_ni AND < holm_pooled under both m_arm_task & m_model_total
    if not rule_df.empty:
        for pmode in ("repaired", "strict"):
            sub = rule_df[
                (rule_df["parse_mode"] == pmode) & (rule_df["selection"] == "strict")
                & (rule_df["resid_mode"] == "pair_tie_preserving")
                & (
                    ((rule_df["task"] == "dreaddit") & (rule_df["group_mode"] == "ungrouped") & (rule_df["tic_on"] == True))
                    | ((rule_df["task"] == "gptgc_detect") & (rule_df["group_mode"] == "ungrouped") & (rule_df["tic_on"] == False))
                    | ((rule_df["task"].isin(["shp_matched", "shp_upward_w4"])) & (rule_df["group_mode"] == "cluster_safe_1pp") & (rule_df["tic_on"] == True))
                )
                & (rule_df["rule"].isin(["claim_v262_2sided", "claim_sqrt_ni", "holm_pooled"]))
            ]
            if sub.empty:
                continue
            g = sub.groupby(["model", "m_def", "rule"])["n_certified"].sum().unstack(fill_value=0)
            checks = [
                (int(row.get("claim_v262_2sided", 0)) < int(row.get("claim_sqrt_ni", 0)))
                and (int(row.get("claim_v262_2sided", 0)) < int(row.get("holm_pooled", 0)))
                for _, row in g.iterrows()
            ]
            verdicts.append(dict(
                prediction="B-P5", parse_mode=pmode,
                verdict="SUPPORTED" if (checks and all(checks)) else "NOT_SUPPORTED",
                evidence=f"{sum(checks)}/{len(checks)} (model, m_def) cells satisfy v262_2sided < sqrt_ni and v262_2sided < holm_pooled",
            ))

    # B-P6: gptgc_detect tic-on triggers LEAKAGE_COLLAPSE (>10% dropped) AND reduces AI (pos) count to 0 on full_test
    if not precond_df.empty:
        g6 = precond_df[(precond_df["task"] == "gptgc_detect") & (precond_df["split"] == "full_test")]
        if not g6.empty:
            row = g6.iloc[0]
            supported = bool(row["leakage_collapse"] and int(row["post_pos_count"]) == 0)
            verdicts.append(dict(
                prediction="B-P6", parse_mode="dataset_invariant",
                verdict="SUPPORTED" if supported else "NOT_SUPPORTED",
                evidence=(
                    f"gptgc_detect full_test: tic_drop={row['n_tic_dropped']}/{row['n_total']} "
                    f"({row['tic_drop_rate']:.4f}), leakage_collapse={row['leakage_collapse']}, "
                    f"post_AI_count={row['post_pos_count']} (pre={row['pre_pos_count']})"
                ),
            ))

    return pd.DataFrame(verdicts)


# =============================================================================
# Subcommand 4: build-manifest
# =============================================================================

def stage_build_manifest(
    data_root: pathlib.Path = DATA_ROOT,
    shp_dir: pathlib.Path = SHP_DIR,
    out_dir: pathlib.Path = OUT_DIR,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_partb_tasks(data_root=data_root, shp_dir=shp_dir)
    task_manifest = {}
    for tn, tk in tasks.items():
        sizes = {s: len(sp["y"]) for s, sp in tk["splits"].items()}
        extra = f" (dropped_overlap={tk.get('n_ood_dropped_overlap', 0)})" if tn == "gptgc_detect" else ""
        print(f"{tn:15s} kind={tk['kind']:6s} sizes={sizes}{extra}")
        task_manifest[tn] = {
            "kind": tk["kind"],
            "sizes": sizes,
            "n_ood_dropped_overlap": int(tk.get("n_ood_dropped_overlap", 0)),
        }

    file_hashes = {}
    forbidden_exts = {".parquet", ".jsonl"}
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file() or p.name in ("stage4_manifest.json", "stage4_manifest.sha256"):
            continue
        if p.suffix.lower() in forbidden_exts:
            raise RuntimeError(f"PRIVACY GUARD: forbidden raw file {p} found in aggregate output dir!")
        rel = p.relative_to(out_dir).as_posix()
        file_hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()

    manifest = {
        "split_seed": SPLIT_SEED,
        "rw_seed": RW_SEED,
        "b_rw": B_RW,
        "tasks": task_manifest,
        "aggregate_files": file_hashes,
    }
    (out_dir / "stage4_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "stage4_manifest.sha256").write_text(
        "\n".join(f"{h}  {k}" for k, h in sorted(file_hashes.items())) + "\n",
        encoding="utf-8",
    )
    print(f"[build-manifest] Hashed {len(file_hashes)} aggregate files -> {out_dir / 'stage4_manifest.json'}")


def _parse_model_spec(spec: str) -> Tuple[str, pathlib.Path, pathlib.Path]:
    if "=" not in spec or "::" not in spec:
        raise argparse.ArgumentTypeError(
            f"Invalid --model-spec {spec!r}; expected 'model_name=responses.jsonl::cache_dir'"
        )
    name, rest = spec.split("=", 1)
    resp_s, cache_s = rest.split("::", 1)
    return name.strip(), pathlib.Path(resp_s.strip()), pathlib.Path(cache_s.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["audit-responses", "score", "analyze", "build-manifest"])
    ap.add_argument("--resp", type=pathlib.Path)
    ap.add_argument("--cache", type=pathlib.Path)
    ap.add_argument("--data-root", type=pathlib.Path, default=DATA_ROOT)
    ap.add_argument("--shp-dir", type=pathlib.Path, default=SHP_DIR)
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT_DIR)
    ap.add_argument("--model-spec", action="append", default=[], help="name=responses.jsonl::cache_dir (repeatable)")
    ap.add_argument("--b-rw", type=int, default=B_RW)
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()

    if args.stage == "audit-responses":
        assert args.resp, "--resp is required for audit-responses"
        stage_audit_responses(args.resp, args.out_dir)
    elif args.stage == "score":
        assert args.resp and args.cache, "--resp and --cache are required for score"
        stage_score(args.resp, args.cache, data_root=args.data_root, shp_dir=args.shp_dir, timeout=args.timeout)
    elif args.stage == "analyze":
        assert args.model_spec, "Pass at least one --model-spec name=responses.jsonl::cache_dir"
        specs = [_parse_model_spec(s) for s in args.model_spec]
        stage_analyze(specs, data_root=args.data_root, shp_dir=args.shp_dir, out_dir=args.out_dir, b_rw=args.b_rw)
    else:
        stage_build_manifest(data_root=args.data_root, shp_dir=args.shp_dir, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
