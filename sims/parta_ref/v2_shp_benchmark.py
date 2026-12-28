#!/usr/bin/env python3
"""
Confirmatory Part A zero-LLM benchmark on stanfordnlp/SHP (PREREGISTRATION_V2.md, FROZEN).
Seed: 20261224 | HF SHA: e94b5f326027 | m = 20 pre-registered lexical/structural rules.

Never redistributes raw Reddit text; writes aggregate CSVs only to work/v2_shp/.
"""
from __future__ import annotations

import hashlib
import math
import pathlib
import re
import sys
import time
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.special import betaln
from scipy.stats import beta, binom, norm

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import claim_core as C  # frozen v2.6.2

SEED = 20261224
P0 = C.THR          # 0.55
ALPHA = C.ALPHA     # 0.05
MIN_N = C.MIN_CLEAN_N
OOD_NI = C.OOD_NI_MARGIN
OOD_SHIFT = C.OOD_MAX_SHIFT
B_RW = 2000

SHP_DIR = ROOT / "work" / "shp"
OUT_DIR = ROOT / "work" / "v2_shp"

RE_WORD = re.compile(r"\b[a-zA-Z']+\b")
RE_SENT = re.compile(r"[.!?]+")
RE_BULLET = re.compile(r"(?m)^\s*(?:[-*+]|\d+[.)])\s+")
RE_NUM = re.compile(r"\d+")
RE_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
RE_QUOTE = re.compile(r'(?:"|(?m:^>))')
RE_1SG = re.compile(r"\b(?:i|me|my|mine|myself)\b", re.IGNORECASE)
RE_1PL = re.compile(r"\b(?:we|us|our|ours)\b", re.IGNORECASE)
RE_2P = re.compile(r"\b(?:you|your|yours)\b", re.IGNORECASE)
RE_HEDGE = re.compile(r"\b(?:maybe|perhaps|might|could|probably|possibly|seems|generally|usually|often)\b", re.IGNORECASE)
RE_DISC = re.compile(r"\b(?:however|therefore|because|although|whereas|moreover|furthermore|instead|finally)\b", re.IGNORECASE)
RE_NEG = re.compile(r"\b(?:not|no|never|none|nothing|neither)\b|n't\b", re.IGNORECASE)


def _features_for_text(t: str) -> List[float]:
    s = t if isinstance(t, str) else ""
    words = RE_WORD.findall(s)
    nw = len(words)
    nc = len(s)
    avg_wl = (sum(len(w) for w in words) / nw) if nw > 0 else 0.0
    ttr = (len(set(w.lower() for w in words)) / nw) if nw > 0 else 0.0
    n_para = len([p for p in s.splitlines() if p.strip()])
    caps = (sum(1 for ch in s if ch.isupper()) / nc) if nc > 0 else 0.0
    return [
        float(nw),
        float(nc),
        avg_wl,
        float(len(RE_SENT.findall(s))),
        float(n_para),
        ttr,
        float(s.count("?")),
        float(s.count("!")),
        float(s.count(":") + s.count(";")),
        float(len(RE_BULLET.findall(s))),
        float(len(RE_NUM.findall(s))),
        float(len(RE_URL.findall(s))),
        float(len(RE_QUOTE.findall(s))),
        float(len(RE_1SG.findall(s))),
        float(len(RE_1PL.findall(s))),
        float(len(RE_2P.findall(s))),
        float(len(RE_HEDGE.findall(s))),
        float(len(RE_DISC.findall(s))),
        caps,
        float(len(RE_NEG.findall(s))),
    ]


FEATURE_NAMES = [
    "word_count", "char_count", "avg_word_len", "sentence_count", "paragraph_count",
    "unique_word_ratio", "question_marks", "exclamation_marks", "colon_semicolon_count",
    "bullet_or_list_markers", "number_count", "url_or_cite_count", "quote_count",
    "first_person_sg", "first_person_pl", "second_person", "hedge_words",
    "discourse_markers", "caps_ratio", "negation_count",
]

SPLITS_SPEC = {
    "matched_transfer": (["askengineers", "askculinary"], ["askscience", "askphilosophy"]),
    "upward_w4_shift": (["askengineers"], ["asksciencefiction"]),
    "near_boundary": (["askbaking", "askphysics"], ["askdocs", "askcarguys"]),
}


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


def bh_vec(pvals: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    sp = pvals[order]
    ok = sp <= alpha * (np.arange(1, m + 1) / m)
    rej = np.zeros(m, dtype=bool)
    if ok.any():
        max_k = int(np.where(ok)[0][-1])
        rej[order[:max_k + 1]] = True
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


def rw_stepdown(W_list: List[np.ndarray], rng: np.random.Generator, B: int = B_RW, alpha: float = ALPHA) -> np.ndarray:
    """Romano-Wolf on per-feature variable-length binary win vectors (ties dropped per feature).
    Uses pairwise-complete empirical correlation across shared non-tie rows."""
    m = len(W_list)
    if m == 0:
        return np.zeros(0, dtype=bool)
    # W_list elements are float arrays with NaN for ties (aligned to same rows!)
    mat = np.column_stack(W_list)
    ns = np.sum(~np.isnan(mat), axis=0)
    ks = np.nansum(mat, axis=0)
    valid = ns >= MIN_N
    t_obs = np.full(m, -1e9)
    for j in range(m):
        if valid[j]:
            se0 = math.sqrt(P0 * (1.0 - P0) / ns[j])
            t_obs[j] = (ks[j] / ns[j] - P0) / se0

    # Pairwise correlation matrix (centered per column ignoring NaN)
    df_tmp = pd.DataFrame(mat)
    R = df_tmp.corr(min_periods=20).to_numpy()
    R = np.nan_to_num(R, nan=0.0)
    np.fill_diagonal(R, 1.0)
    ev, evec = np.linalg.eigh(R)
    ev = np.maximum(ev, 0.0)
    sr = evec * np.sqrt(ev)[None, :]
    T_star = rng.standard_normal((B, m)) @ sr.T

    order = np.argsort(-t_obs)
    T_ord = T_star[:, order]
    suf_max = np.maximum.accumulate(T_ord[:, ::-1], axis=1)[:, ::-1]
    rej = np.zeros(m, dtype=bool)
    for r in range(m):
        idx = order[r]
        if not valid[idx]:
            break
        p_r = (1.0 + np.sum(suf_max[:, r] >= t_obs[idx])) / (B + 1.0)
        if p_r <= alpha:
            rej[idx] = True
        else:
            break
    return rej


def extract_diff_matrix(df: pd.DataFrame) -> np.ndarray:
    a_feats = np.array([_features_for_text(t) for t in df["human_ref_A"].tolist()], dtype=float)
    b_feats = np.array([_features_for_text(t) for t in df["human_ref_B"].tolist()], dtype=float)
    return a_feats - b_feats


def dedup_one_per_post(df: pd.DataFrame) -> np.ndarray:
    """Deterministic SHA-256 selection of exactly 1 pair per post_id."""
    keys = [
        hashlib.sha256(f"{SEED}|{p}|{ca}|{cb}".encode("utf-8")).hexdigest()
        for p, ca, cb in zip(df["post_id"], df["c_root_id_A"], df["c_root_id_B"])
    ]
    tmp = pd.DataFrame({"post_id": df["post_id"].to_numpy(), "h": keys, "idx": np.arange(len(df))})
    chosen = tmp.sort_values("h").groupby("post_id", sort=False)["idx"].first().to_numpy()
    mask = np.zeros(len(df), dtype=bool)
    mask[chosen] = True
    return mask


def eval_feature_wins(diff: np.ndarray, y: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Returns float (n, m) matrix with 1.0=win, 0.0=loss, NaN=tie."""
    oriented = diff * signs[None, :]
    y_sgn = np.where(y == 1, 1.0, -1.0)[:, None]
    margin = oriented * y_sgn
    return np.where(np.abs(margin) < 1e-12, np.nan, (margin > 0).astype(float))


def sanitize_diffs(d_val: np.ndarray, d_cal: np.ndarray, d_test: np.ndarray, d_ood: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use exact frozen claim_core.TextLengthSanitizer on continuous diff matrix (col 0 = words_diff)."""
    san = C.TextLengthSanitizer(confounder_cols=("words_diff",))
    feat_cols = [f"f_{j}" for j in range(1, d_val.shape[1])]

    def mk_df(arr: np.ndarray) -> pd.DataFrame:
        out = pd.DataFrame({"words_diff": arr[:, 0]})
        for j in range(1, arr.shape[1]):
            out[f"f_{j}"] = arr[:, j]
        return out

    san.fit(mk_df(d_val), feature_cols=feat_cols)
    res_cal = d_cal.copy()
    res_test = d_test.copy()
    res_ood = d_ood.copy()
    res_cal[:, 1:] = san.transform(mk_df(d_cal))[feat_cols].to_numpy()
    res_test[:, 1:] = san.transform(mk_df(d_test))[feat_cols].to_numpy()
    res_ood[:, 1:] = san.transform(mk_df(d_ood))[feat_cols].to_numpy()
    # Note: word_count itself (col 0) stays unsanitized in-place so length-only baseline stays visible
    return res_cal, res_test, res_ood


def required_n_80(p0: float, p1: float, alpha_m: float, power: float = 0.80) -> int:
    if p1 <= p0:
        return -1
    za, zb = norm.ppf(1.0 - alpha_m), norm.ppf(power)
    return int(math.ceil(((za * math.sqrt(p0 * (1 - p0)) + zb * math.sqrt(p1 * (1 - p1))) / (p1 - p0)) ** 2))


def tost_p_chance(k: int, n: int, margin: float = 0.03) -> float:
    if n <= 0:
        return 1.0
    p_lo = float(binom.sf(k - 1, n, 0.50 - margin)) if k > 0 else 1.0
    p_hi = float(binom.cdf(k, n, 0.50 + margin))
    return max(p_lo, p_hi)


def eval_split_all_rules(
    wins_cal_raw: np.ndarray,
    wins_test_raw: np.ndarray,
    wins_ood_raw: np.ndarray,
    tic_cal: np.ndarray,
    tic_test: np.ndarray,
    tic_ood: np.ndarray,
    tic_on: bool,
    rng: np.random.Generator,
) -> Tuple[Dict[str, set], pd.DataFrame]:
    m = wins_cal_raw.shape[1]
    fc = ~tic_cal if tic_on else np.ones(len(tic_cal), dtype=bool)
    ft = ~tic_test if tic_on else np.ones(len(tic_test), dtype=bool)
    fo = ~tic_ood if tic_on else np.ones(len(tic_ood), dtype=bool)

    wc_c = wins_cal_raw[fc]
    wt_c = wins_test_raw[ft]
    wo_c = wins_ood_raw[fo]

    def stats_mat(W_raw: np.ndarray, W_cln: np.ndarray):
        kr = np.nansum(W_raw, axis=0).astype(int)
        nr = np.sum(~np.isnan(W_raw), axis=0).astype(int)
        kc = np.nansum(W_cln, axis=0).astype(int)
        nc = np.sum(~np.isnan(W_cln), axis=0).astype(int)
        return kr, nr, kc, nc

    cr = stats_mat(wins_cal_raw, wc_c)
    tr = stats_mat(wins_test_raw, wt_c)
    orr = stats_mat(wins_ood_raw, wo_c)

    def split_gate(st, a_lvl: float, ni: float = 0.0):
        kr, nr, kc, nc = st
        acc_r = kr / np.maximum(nr, 1)
        acc_c = kc / np.maximum(nc, 1)
        pvals = np.array([exact_p(int(k), int(n), P0 - ni) for k, n in zip(kc, nc)])
        sp = (nc >= MIN_N) & (pvals <= a_lvl)
        leak = (nc >= MIN_N) & (acc_r >= P0) & (acc_c < P0) & ((acc_r - acc_c) > C.MAX_DIFFICULTY_GAP)
        sel = (nc >= MIN_N) & (((acc_c - acc_r) > C.MAX_DIFFICULTY_GAP) | ((acc_r < P0) & (P0 <= acc_c)))
        return sp, leak, sel, acc_c, pvals

    a_m = ALPHA / m
    sq_a = math.sqrt(ALPHA / m)

    cs, cl, cse, cacc, pc = split_gate(cr, a_m)
    ts, tl, tse, tacc, pt = split_gate(tr, a_m)
    os_, ol, ose, oacc, po = split_gate(orr, a_m, OOD_NI)
    shift_ok = np.abs(cacc - oacc) <= OOD_SHIFT

    cs_sq, _, _, _, _ = split_gate(cr, sq_a)
    ts_sq, _, _, _, _ = split_gate(tr, sq_a)

    # Pooled stats (clean)
    kp = cr[2] + tr[2]
    np_ = cr[3] + tr[3]
    pp = np.array([exact_p(int(k), int(n), P0) if n >= MIN_N else 1.0 for k, n in zip(kp, np_)])
    pp50 = np.array([exact_p(int(k), int(n), 0.50) if n >= MIN_N else 1.0 for k, n in zip(kp, np_)])
    le = np.array([log_e_unif(int(k), int(n), P0) if n >= MIN_N else 0.0 for k, n in zip(kp, np_)])

    cal_pass_v = cs & ~cl & ~cse
    test_pass_v = ts & ~tl & ~tse
    in_v = cal_pass_v & test_pass_v
    ood_ok_ni = os_ & ~ol & ~ose
    ood_ok_2s = ood_ok_ni & shift_ok

    cal_pass_sq = cs_sq & ~cl & ~cse
    test_pass_sq = ts_sq & ~tl & ~tse
    in_sq = cal_pass_sq & test_pass_sq

    # Adaptive & screen_10
    S_ad = cal_pass_v
    sz_ad = max(int(S_ad.sum()), 1)
    ad_ok = S_ad & (tr[3] >= MIN_N) & (np.array([exact_p(int(k), int(n), P0) for k, n in zip(tr[2], tr[3])]) <= ALPHA / sz_ad)

    S_10 = (cr[3] >= MIN_N) & (pc <= 0.10) & ~cl & ~cse
    sz_10 = max(int(S_10.sum()), 1)
    sc10_ok = S_10 & (tr[3] >= MIN_N) & (np.array([exact_p(int(k), int(n), P0) for k, n in zip(tr[2], tr[3])]) <= ALPHA / sz_10)

    # Romano-Wolf (pooled and screen_10)
    Wp = np.vstack([wc_c, wt_c])
    rw_p = rw_stepdown([Wp[:, j] for j in range(m)], rng, B=B_RW, alpha=ALPHA)
    rw_s = np.zeros(m, dtype=bool)
    if S_10.any():
        idxs = np.where(S_10)[0]
        sub_r = rw_stepdown([wt_c[:, j] for j in idxs], rng, B=B_RW, alpha=ALPHA)
        rw_s[idxs] = sub_r

    rule_masks = {
        "uncorr_050": (np_ >= MIN_N) & (pp50 <= ALPHA),
        "uncorr_055": (np_ >= MIN_N) & (pp <= ALPHA),
        "bh_pooled": (np_ >= MIN_N) & bh_vec(pp, ALPHA),
        "pooled_bonf": (np_ >= MIN_N) & (pp <= a_m),
        "holm_pooled": (np_ >= MIN_N) & holm_vec(pp, ALPHA),
        "pooled_guard": (np_ >= MIN_N) & (pp <= a_m) & (cacc >= P0) & (tacc >= P0),
        "adaptive_split": ad_ok,
        "screen_10": sc10_ok,
        "rw_pooled": rw_p,
        "rw_screen": rw_s,
        "e_unif_bonf": (np_ >= MIN_N) & (le >= math.log(m / ALPHA)),
        "e_unif_holm": (np_ >= MIN_N) & e_holm_vec(le, ALPHA),
        "claim_v262_in": in_v,
        "claim_v262_2sided": in_v & ood_ok_2s,
        "claim_ni_only": in_v & ood_ok_ni,
        "claim_sqrt_in": in_sq,
        "claim_sqrt_2sided": in_sq & ood_ok_2s,
        "claim_sqrt_ni": in_sq & ood_ok_ni,
    }
    cert_sets = {nm: {FEATURE_NAMES[j] for j in np.where(mask)[0]} for nm, mask in rule_masks.items()}

    # Per-feature diagnostic table (RCLAIM power deficit + TOST)
    req_n_62 = required_n_80(P0, 0.62, a_m, 0.80)
    f_rows = []
    for j, fn in enumerate(FEATURE_NAMES):
        f_rows.append(dict(
            feature=fn,
            n_cal=int(cr[3][j]), acc_cal=float(cacc[j]),
            n_test=int(tr[3][j]), acc_test=float(tacc[j]),
            n_ood=int(orr[3][j]), acc_ood=float(oacc[j]),
            ood_shift=float(abs(cacc[j] - oacc[j])),
            n_pooled=int(np_[j]), acc_pooled=float(kp[j] / max(np_[j], 1)),
            p_pooled_055=float(pp[j]),
            req_n_80_p62=req_n_62,
            n_deficit_pooled=max(0, req_n_62 - int(np_[j])),
            tost_p_chance=tost_p_chance(int(kp[j]), int(np_[j]), 0.03),
            claim_v262=bool(in_v[j] and ood_ok_2s[j]),
            claim_sqrt_2s=bool(in_sq[j] and ood_ok_2s[j]),
            claim_sqrt_ni=bool(in_sq[j] and ood_ok_ni[j]),
            holm_pooled=bool(rule_masks["holm_pooled"][j]),
            rw_pooled=bool(rw_p[j]),
            e_unif_holm=bool(rule_masks["e_unif_holm"][j]),
        ))
    return cert_sets, pd.DataFrame(f_rows)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    det = C.TextPromptShortcutDetector()

    print("Loading SHP validation + test parquets ...")
    df_val = pd.read_parquet(SHP_DIR / "validation.parquet")
    df_te = pd.read_parquet(SHP_DIR / "test.parquet")
    df_val["subreddit"] = df_val["domain"].str.replace("_validation$", "", regex=True)
    df_te["subreddit"] = df_te["domain"].str.replace("_test$", "", regex=True)

    print("Extracting 20 lexical/structural features ...")
    X_val_all = extract_diff_matrix(df_val)
    X_te_all = extract_diff_matrix(df_te)
    y_val_all = df_val["labels"].astype(int).to_numpy()
    y_te_all = df_te["labels"].astype(int).to_numpy()
    tic_te_all = np.asarray(det.flag_shortcuts(df_te["human_ref_A"].tolist(), df_te["human_ref_B"].tolist()), bool)

    summary_rows: List[dict] = []
    churn_rows: List[dict] = []
    detail_frames: List[pd.DataFrame] = []

    for sp_name, (id_subs, ood_subs) in SPLITS_SPEC.items():
        m_val_id = df_val["subreddit"].isin(id_subs).to_numpy()
        m_te_id = df_te["subreddit"].isin(id_subs).to_numpy()
        m_te_ood = df_te["subreddit"].isin(ood_subs).to_numpy()

        # Split ID test 50/50 by post_id (zero post_id leak across cal/test)
        id_posts = sorted(df_te.loc[m_te_id, "post_id"].unique())
        perm = rng.permutation(len(id_posts))
        cal_posts = set(id_posts[i] for i in perm[:len(id_posts) // 2])
        test_posts = set(id_posts[i] for i in perm[len(id_posts) // 2:])
        assert len(cal_posts & test_posts) == 0

        idx_cal = m_te_id & df_te["post_id"].isin(cal_posts).to_numpy()
        idx_test = m_te_id & df_te["post_id"].isin(test_posts).to_numpy()

        # Fit feature directions strictly on validation ID
        yv = y_val_all[m_val_id]
        Xv = X_val_all[m_val_id]
        signs = np.ones(len(FEATURE_NAMES))
        for j in range(len(FEATURE_NAMES)):
            w_pos = eval_feature_wins(Xv[:, j:j+1], yv, np.array([1.0]))[:, 0]
            if np.nanmean(w_pos) < 0.50:
                signs[j] = -1.0

        # Sanitized continuous diffs (fitted strictly on validation ID)
        Xc_s, Xt_s, Xo_s = sanitize_diffs(Xv, X_te_all[idx_cal], X_te_all[idx_test], X_te_all[m_te_ood])
        # Re-orient sanitized? Keep validation-fitted sign for raw; fit sign for sanitized on val sanitized too!
        Xv_s, _, _ = sanitize_diffs(Xv, Xv, Xv, Xv)
        signs_s = np.ones(len(FEATURE_NAMES))
        for j in range(len(FEATURE_NAMES)):
            w_pos = eval_feature_wins(Xv_s[:, j:j+1], yv, np.array([1.0]))[:, 0]
            if np.nanmean(w_pos) < 0.50:
                signs_s[j] = -1.0

        one_cal = dedup_one_per_post(df_te.loc[idx_cal])
        one_test = dedup_one_per_post(df_te.loc[idx_test])
        one_ood = dedup_one_per_post(df_te.loc[m_te_ood])

        cert_store: Dict[tuple, Dict[str, set]] = {}
        for grouping in ("ungrouped", "cluster_safe_1pp"):
            gc = np.ones(idx_cal.sum(), bool) if grouping == "ungrouped" else one_cal
            gt = np.ones(idx_test.sum(), bool) if grouping == "ungrouped" else one_test
            go = np.ones(m_te_ood.sum(), bool) if grouping == "ungrouped" else one_ood

            for feat_mode, (Xc, Xt, Xo, sgn) in [
                ("raw", (X_te_all[idx_cal], X_te_all[idx_test], X_te_all[m_te_ood], signs)),
                ("sanitized", (Xc_s, Xt_s, Xo_s, signs_s)),
            ]:
                Wc = eval_feature_wins(Xc[gc], y_te_all[idx_cal][gc], sgn)
                Wt = eval_feature_wins(Xt[gt], y_te_all[idx_test][gt], sgn)
                Wo = eval_feature_wins(Xo[go], y_te_all[m_te_ood][go], sgn)
                tc = tic_te_all[idx_cal][gc]
                tt = tic_te_all[idx_test][gt]
                to = tic_te_all[m_te_ood][go]

                for tic_on in (True, False):
                    cs_dict, fdf = eval_split_all_rules(Wc, Wt, Wo, tc, tt, to, tic_on, rng)
                    cert_store[(grouping, feat_mode, tic_on)] = cs_dict
                    for rname, sset in cs_dict.items():
                        summary_rows.append(dict(
                            split=sp_name, grouping=grouping, feat_mode=feat_mode, tic_on=tic_on,
                            n_cal_raw=int(gc.sum()), n_test_raw=int(gt.sum()), n_ood_raw=int(go.sum()),
                            rule=rname, n_certified=len(sset),
                            features=";".join(sorted(sset)),
                        ))
                    if grouping == "ungrouped" and feat_mode == "raw" and tic_on:
                        fdf.insert(0, "split", sp_name)
                        fdf.insert(1, "config", "ungrouped_raw_ticon")
                        detail_frames.append(fdf)
                    if grouping == "cluster_safe_1pp" and feat_mode == "raw" and tic_on:
                        fdf.insert(0, "split", sp_name)
                        fdf.insert(1, "config", "1pp_raw_ticon")
                        detail_frames.append(fdf)

        # Item-level churn for residualization (raw -> sanitized) and tic filter (tic_on -> tic_off)
        for grouping in ("ungrouped", "cluster_safe_1pp"):
            for rname in ("pooled_bonf", "holm_pooled", "rw_pooled", "e_unif_holm", "claim_v262_2sided", "claim_sqrt_2sided", "claim_sqrt_ni"):
                a = cert_store[(grouping, "raw", True)][rname]
                b = cert_store[(grouping, "sanitized", True)][rname]
                c = cert_store[(grouping, "raw", False)][rname]
                churn_rows.append(dict(
                    split=sp_name, grouping=grouping, toggle="raw->sanitized (tic_on)", rule=rname,
                    n_before=len(a), n_after=len(b), entered=len(b - a), exited=len(a - b),
                    entered_feats=";".join(sorted(b - a)), exited_feats=";".join(sorted(a - b)),
                ))
                churn_rows.append(dict(
                    split=sp_name, grouping=grouping, toggle="ticon->ticoff (raw)", rule=rname,
                    n_before=len(a), n_after=len(c), entered=len(c - a), exited=len(a - c),
                    entered_feats=";".join(sorted(c - a)), exited_feats=";".join(sorted(a - c)),
                ))

    sdf = pd.DataFrame(summary_rows)
    cdf = pd.DataFrame(churn_rows)
    ddf = pd.concat(detail_frames, ignore_index=True)

    sdf.to_csv(OUT_DIR / "shp_rule_summary.csv", index=False)
    cdf.to_csv(OUT_DIR / "shp_item_churn.csv", index=False)
    ddf.to_csv(OUT_DIR / "shp_feature_details.csv", index=False)

    print("\n=== SHP CERTIFIED COUNTS (out of m=20, raw, tic_on) ===")
    pv = sdf[(sdf.feat_mode == "raw") & (sdf.tic_on)].pivot_table(
        index="rule", columns=["split", "grouping"], values="n_certified"
    )
    pd.set_option("display.width", 220)
    print(pv.to_string())

    print("\n=== SHP ITEM-LEVEL CHURN (nonzero only, ungrouped) ===")
    ch = cdf[(cdf.grouping == "ungrouped") & ((cdf.entered > 0) | (cdf.exited > 0))]
    print(ch[["split", "toggle", "rule", "n_before", "n_after", "entered", "exited"]].to_string(index=False))

    print(f"\nDone in {time.time() - t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
