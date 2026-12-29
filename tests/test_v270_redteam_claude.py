"""Regression and behavioral tests from Claude's 2026-12-28/29 red-team & Step 2 handoff.

Null locked 2026-12-29 (post-attack spec change):
  "pairwise win share of length-adjusted scores <= 0.55, conditional on the
   train-fitted linear term, among raw non-ties."

Frozen v2.6.2 (`src/claim_core.py`, `src/claim_fast.py`, `src/claim_cli.py`) stays untouched.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta, norm

from claim_v270 import TextLengthSanitizerV270

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _certifies(out: np.ndarray) -> bool:
    x = out[np.isfinite(out) & (np.abs(out) > 1e-12)]
    k, n = int((x > 0).sum()), len(x)
    return bool(n >= 50 and beta.ppf(0.05, k, n - k + 1) >= 0.55)


def _zero_skew_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    u = rng.random(n)
    e = np.where(u < 0.4029, 0.3, np.where(u < 0.62, 1.1935, -1.0))
    return e + rng.normal(0.0, 0.02, n)


def _calibrate_shift_for_share(draw_fn, target_share: float = 0.55) -> float:
    """Return constant shift c so P(draw_fn() + c > 0) == target_share."""
    sample = draw_fn(np.random.default_rng(20261229), 500_000)
    return float(-np.quantile(sample, 1.0 - target_share))


@pytest.mark.parametrize(
    "label,draw_fn",
    [
        ("normal", lambda r, n: r.normal(0.0, 1.0, n)),
        ("zero_skew", _zero_skew_noise),
        ("exponential", lambda r, n: 1.0 - r.exponential(1.0, n)),
    ],
)
def test_boundary_type1_win_share_055(label: str, draw_fn):
    """Exact boundary type-I check for the locked win-share null (true share == 0.55)."""
    shift = _calibrate_shift_for_share(draw_fn, 0.55)
    # Verify true conditional win share is 0.55 under the oracle slope (0.5).
    check = draw_fn(np.random.default_rng(12345), 200_000) + shift
    assert abs(float(np.mean(check > 0.0)) - 0.55) < 0.004

    # Use a fixed large train fit so the conditional-on-train-fitted-slope share is 0.55
    # (disjoint train and eval, independent eval pairs).
    tr_rng = np.random.default_rng(9001)
    wtr = tr_rng.normal(10.0, 5.0, 4000)
    ytr = 0.5 * wtr + draw_fn(tr_rng, 4000) + shift
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        san = TextLengthSanitizerV270(("words_diff",)).fit(
            pd.DataFrame({"words_diff": wtr, "s": ytr}),
            feature_cols=("s",),
            allow_heavy_tails=(label == "exponential"),
        )
    # Check the actual true share of this fitted linear rule on a huge independent sample.
    big_rng = np.random.default_rng(9002)
    wb = big_rng.normal(10.0, 5.0, 300_000)
    yb = 0.5 * wb + draw_fn(big_rng, 300_000) + shift
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rb = san.transform(
            pd.DataFrame({"words_diff": wb, "s": yb}),
            allow_uncertifiable=(label == "exponential"),
        )["s"].to_numpy()
    # Adjust eval shift slightly to hit exact 0.550 for the fitted rule (avoids tiny O(1/sqrt(n_tr)) slope drift).
    exact_delta = float(-np.quantile(rb[np.isfinite(rb)], 1.0 - 0.55))
    eval_shift = shift + exact_delta

    reps = 400
    false_certs = 0
    for r in range(reps):
        er = np.random.default_rng([77, r])
        wev = er.normal(10.0, 5.0, 5000)
        yev = 0.5 * wev + draw_fn(er, 5000) + eval_shift
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = san.transform(
                pd.DataFrame({"words_diff": wev, "s": yev}),
                allow_uncertifiable=(label == "exponential"),
            )["s"].to_numpy()
        false_certs += int(_certifies(out))

    # Nominal alpha = 0.05; allow 3.5 Monte Carlo SE (~0.011 * 3.5 = 0.038 -> 0.088).
    se = float(np.sqrt(0.05 * 0.95 / reps))
    assert false_certs / reps <= 0.05 + 3.5 * se, (
        f"Boundary type-I failed for {label}: {false_certs}/{reps} = {false_certs/reps:.4f}"
    )


def test_v1_eval_shift_warns_and_matches_fitted_rule_share():
    """V1 under the win-share null: warn on eval shift and match true share of fitted rule."""
    r = np.random.default_rng(11)
    wtr = r.normal(0.0, 5.0, 2000)
    ytr = 0.5 * wtr + 0.0014 * wtr**2 - 0.0014 * 25.0 + r.normal(0.0, 1.0, 2000)
    san = TextLengthSanitizerV270(("words_diff",)).fit(
        pd.DataFrame({"words_diff": wtr, "s": ytr}), feature_cols=("s",)
    )

    wev = r.normal(10.0, 5.0, 20_000)
    yev = 0.5 * wev + 0.0014 * wev**2 - 0.0014 * 25.0 + r.normal(0.0, 1.0, 20_000)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = san.transform(pd.DataFrame({"words_diff": wev, "s": yev}))["s"].to_numpy()

    assert san.last_transform_warnings_["s"], "Expected V1 eval_confounder_shift warning"
    assert any("interpretation warning" in str(w.message).lower() for w in caught)

    # Compare empirical eval share to true conditional share of this fitted linear rule.
    br = np.random.default_rng(12)
    wb = br.normal(10.0, 5.0, 200_000)
    yb = 0.5 * wb + 0.0014 * wb**2 - 0.0014 * 25.0 + br.normal(0.0, 1.0, 200_000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rb = san.transform(pd.DataFrame({"words_diff": wb, "s": yb}))["s"].to_numpy()
    emp_share = float(np.mean(out[np.isfinite(out)] > 0.0))
    true_share = float(np.mean(rb[np.isfinite(rb)] > 0.0))
    assert abs(emp_share - true_share) <= 0.015


def test_v2_zero_skew_and_exp_match_true_fitted_win_share():
    """V2 under the win-share null: certified shares match the true share of the fitted rule."""
    for label, draw_fn, nt in [
        ("zero_skew", _zero_skew_noise, 2000),
        ("exponential", lambda r, n: 1.0 - r.exponential(1.0, n), 6000),
    ]:
        r = np.random.default_rng(99)
        wt = r.normal(10.0, 5.0, nt)
        yt = 0.5 * wt + draw_fn(r, nt)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            san = TextLengthSanitizerV270(("words_diff",)).fit(
                pd.DataFrame({"words_diff": wt, "s": yt}), feature_cols=("s",)
            )
        wb = r.normal(10.0, 5.0, 200_000)
        yb = 0.5 * wb + draw_fn(r, 200_000)
        rb = san.transform(pd.DataFrame({"words_diff": wb, "s": yb}))["s"].to_numpy()
        true_share = float(np.mean(rb[np.isfinite(rb)] > 0.0))
        assert true_share > 0.60, f"Sanity check failed for {label}: true_share={true_share}"

        we = r.normal(10.0, 5.0, 5000)
        ye = 0.5 * we + draw_fn(r, 5000)
        out = san.transform(pd.DataFrame({"words_diff": we, "s": ye}))["s"].to_numpy()
        assert _certifies(out) is True
        assert abs(float(np.mean(out[np.isfinite(out)] > 0.0)) - true_share) <= 0.025


def test_v3_half_integer_count_lattice_refused():
    """V3 (deliberately conservative refusal): scaled Poisson count diffs (step = 0.5)."""
    rng = np.random.default_rng([11, 0])
    d = rng.integers(2, 30, 2000).astype(float)
    y = (rng.poisson(3.0 + 0.4 * d) - rng.poisson(3.0, 2000)) * 0.5
    with pytest.raises(ValueError, match="discrete|lattice|ordinal"):
        TextLengthSanitizerV270(("words_diff",)).fit(
            pd.DataFrame({"words_diff": d, "s": y}), feature_cols=("s",)
        )


def test_v3b_half_integer_lattice_one_jittered_row_refused():
    """V3b (proposed_guards.py): ONE jittered row must not defeat coarse-lattice detection."""
    rng = np.random.default_rng(0)
    d = rng.integers(2, 30, 4000).astype(float)
    y = (rng.poisson(3.0 + 0.4 * d) - rng.poisson(3.0, 4000)) * 0.5
    y[0] += 0.000137
    with pytest.raises(ValueError, match="discrete|lattice|ordinal"):
        TextLengthSanitizerV270(("words_diff",)).fit(
            pd.DataFrame({"words_diff": d, "s": y}), feature_cols=("s",)
        )


def test_v4_missing_eval_lengths_refused():
    """V4 (fail closed): missing eval confounders must not be silently imputed by default."""
    w = np.random.default_rng(0).normal(10.0, 5.0, 3000)
    y = 0.5 * w + np.random.default_rng(1).normal(0.0, 1.0, 3000)
    san = TextLengthSanitizerV270(("words_diff",)).fit(
        pd.DataFrame({"words_diff": w, "s": y}), feature_cols=("s",)
    )
    w2 = w.copy()
    w2[:1500] = np.nan
    with pytest.raises(ValueError, match="missing|non-finite"):
        san.transform(pd.DataFrame({"words_diff": w2, "s": y}))


def test_c1_score_cache_invalidates_behaviorally(tmp_path: pathlib.Path, monkeypatch):
    """C1 (behavioral): changing code, texts hash, or sandbox hash must miss cache."""
    import types

    # partb_json_parser.py is staged separately for Kaggle; stub it only to import cache helpers.
    if "partb_json_parser" not in sys.modules:
        monkeypatch.setitem(sys.modules, "partb_json_parser", types.ModuleType("partb_json_parser"))
    mod = _load_module("v2_partb_analyze_c1", "sims/v2_partb_analyze.py")
    k_base = mod.compute_score_cache_key("h1", "def score(t): return 1.0", "txt_v1", "sb_v1")
    k_code = mod.compute_score_cache_key("h1", "def score(t): return 2.0", "txt_v1", "sb_v1")
    k_text = mod.compute_score_cache_key("h1", "def score(t): return 1.0", "txt_v2", "sb_v1")
    k_sand = mod.compute_score_cache_key("h1", "def score(t): return 1.0", "txt_v1", "sb_v2")

    assert len({k_base, k_code, k_text, k_sand}) == 4

    entry = {"cache_key": k_base, "hid": "h1", "status": "ok", "scores": [1.0, 2.0]}
    (tmp_path / f"{k_base}.json").write_text(json.dumps(entry), encoding="utf-8")

    assert mod.load_cached_score_entry(tmp_path, k_base) == entry
    assert mod.load_cached_score_entry(tmp_path, k_code) is None
    assert mod.load_cached_score_entry(tmp_path, k_text) is None
    assert mod.load_cached_score_entry(tmp_path, k_sand) is None

    # Tampered cache_key inside file must also be rejected.
    (tmp_path / f"{k_code}.json").write_text(json.dumps(entry), encoding="utf-8")
    assert mod.load_cached_score_entry(tmp_path, k_code) is None


def test_s1_sandbox_escape_fails_and_output_validated(tmp_path: pathlib.Path):
    """S1 (behavioral): escape probe must not read canary; validator rejects bad outputs."""
    canary = tmp_path / "canary.txt"
    canary.write_text("31337\n", encoding="utf-8")
    code = tmp_path / "escape.py"
    code.write_text(
        "import collections\n"
        "def score(text):\n"
        "    os = collections._sys.modules['os']\n"
        f"    fd = os.open({str(canary)!r}, os.O_RDONLY)\n"
        "    val = float(os.read(fd, 16))\n"
        "    os.close(fd)\n"
        "    return val\n",
        encoding="utf-8",
    )
    texts = tmp_path / "texts.json"
    texts.write_text(json.dumps(["hello"]), encoding="utf-8")

    sandbox_py = REPO_ROOT / "sims" / "sandbox_run.py"
    proc = subprocess.run(
        [sys.executable, str(sandbox_py), str(code), str(texts)],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert "31337" not in proc.stdout, f"Canary leaked! stdout={proc.stdout!r}"
    if proc.returncode == 0:
        # Real container backends (e.g. Docker on ubuntu-latest) block /tmp/canary.txt;
        # the inner runner catches FileNotFoundError per row and emits [null].
        assert json.loads(proc.stdout) == [None], (
            f"Escape probe unexpectedly returned non-null output: stdout={proc.stdout!r}"
        )

    sb = _load_module("sandbox_run_s1", "sims/sandbox_run.py")
    assert sb.validate_output("[1.0, null, -2]", 3) == [1.0, None, -2.0]
    for bad in ('{"a": 1}', "[1.0]", "[true, 1.0]", '["bad", 1.0]'):
        with pytest.raises(ValueError):
            sb.validate_output(bad, 2)
