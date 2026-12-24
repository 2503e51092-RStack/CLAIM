# CLAIM v2.7.0 Changelog & v2.6.2 Sanitizer Erratum

**Date:** 2026-12-24  
**Branch:** `v2-paper`  
**Frozen baseline status:** `src/claim_core.py`, `src/claim_fast.py`, and `src/claim_cli.py` remain strictly untouched at `v2.6.2` (`claim-gate verify` passes verbatim). `src/claim_v270.py` is added as an independent, **fail-closed secondary diagnostic module** without rewiring `claim_cli.py`.

---

## 1. Erratum on Frozen `v2.6.2` `TextLengthSanitizer` (Two Distinct Bugs)

Auditing `v2.6.2` (`src/claim_core.py`) on real LLM hypothesis evaluations and unequal-length stress tests uncovered **two distinct bugs** in centered OLS length residualization:

1. **Bug A — Sparse-feature pairwise tie-breaking (`|raw_diff| == 0`):**  
   In `v2.6.2`, `TextLengthSanitizer.transform` subtracts `intercept + slope * words_diff` from every row, including raw pairwise ties (`score_A == score_B`, i.e., `raw_diff == 0`). When a sparse regex/keyword feature ties on >= 50% of pairs and has a non-zero fitted length slope, residualization converts every raw tie into `-intercept - slope * words_diff`, injecting a pure length signal into rows where the hypothesis abstained.
   - **Impact on Layer 2 HypoBench strict `claim_v262_2sided` counts (`m = arm * task`):**
     - **Muse Spark 1.3:** `24/384` (legacy `v1` tie-breaking) -> **`18/384`** (pair-only raw-tie preservation, `clip=False`).
     - **Gemini 3.5 Flash:** `8/384` (legacy `v1` tie-breaking) -> **`1/384`** (pair-only raw-tie preservation, `clip=False`).
   - **Manuscript rule:** The legacy `24/384` and `8/384` numbers are retired as headline counts and reported strictly side-by-side with corrected `18/384` and `1/384` in the erratum/ablation table.

2. **Bug B — Centered residualization erases real quality edges under equal or unequal lengths (and attenuates slopes when ties remain in the fit):**  
   Subtracting the fitted `intercept` (`score - (intercept + slope * words_diff)`) re-centers the residual mean to `0` on `train`, collapsing a true constant quality advantage (`score = 0.4 + 0.5 * wd + eps`, true win share Phi(0.4) ~= 0.6554) down to chance (`~0.500`, `0.00` power in `stage3_length_stress.csv` Regimes 2 and 4). Furthermore, retaining 50% raw ties in the OLS fit halves the fitted slope, leaving `0.9415` false-positive win share under `pair_tie_preserving` alone (Regime 5).

---

## 2. `v2.7.0` (Option A Hardening) Changes & Red-Team Results

`src/claim_v270.py` implements uncentered slope-only residualization (`score - C @ slope`) with pairwise raw-tie exclusion in `fit()` and preservation (`NaN`) in `transform(..., clip=False)`, hardened via Option A after red-teaming commit `d8532ac` (`sims/redteam_v270_probe.py`):

- **Guard #1 (Discrete / Ordinal / Integer-Lattice Refusal):** Upgraded beyond `n_unique < 3` to refuse `n_unique_fit < 20`, point-mass dominance (`top1 >= 0.25` or `top2 >= 0.50`, defeating binary + 1 jittered point), and coarse integer lattices (`>= 99%` exact integers with `1 / scale_eff >= 0.15`, refusing Poisson/Skellam count-diffs and 5-point Likert diffs).
- **Guard #4 (Heavy-Tail / Outlier Scale Guard):** Computes `mad_sd = 1.4826 * MAD(resid_lin)` and `tail_scale_ratio = resid_sd / mad_sd`, refusing continuous features with `tail_scale_ratio > 1.50` and normalizing leverage/nonlinearity bounds by `min(resid_sd, mad_sd)`. Eliminates 1% outlier contamination (`20.6% -> 0.0%` FWER on linear; `100% -> 0.0%` on `log1p`) and tail heteroskedasticity (`22.4% -> 0.0%`).
- **Code Bug 8 Fix (Constant / Unidentifiable Confounder):** Zero-variance confounder columns are excluded from `lstsq` (slope fixed to `0.0`) so constant non-zero confounders cannot steal the intercept; constant non-zero `train` confounders (or constant-zero `train` confounders that become non-zero in `eval`) fail closed (`certifiable=False`).
- **Code Bug 9 Fix (`transform()` Type Guard):** Enforces `_is_valid_numeric_series` in `transform()`, rejecting boolean score series with `TypeError`.
- **Ridge Shrinkage Guard:** Refuses `ridge_alpha > 0.0` for certification (`certifiable=False`, raising `ValueError` unless `allow_ridge=True`), eliminating L2 slope-attenuation bias (`42.7% -> 0.0%` FWER at `ridge_alpha=1500`).

---

## 3. Side-by-Side Length Stress-Test Summary (`stage3_length_stress.csv`, 100 reps, H0: p <= 0.55)

| Regime | Null? | `raw` Rej (Share) | `v262_legacy` Rej (Share) | `pair_tie_preserving` Rej (Share) | `v270_optA` Accept / Rej (Share) |
|---|:---:|---:|---:|---:|---:|
| `1_equal_len_null` | Yes | 0.00 (0.500) | 0.00 (0.501) | 0.00 (0.501) | **1.00 / 0.00** (0.501) |
| `2_equal_len_edge04` | No | 0.41 (0.560) | 0.00 (0.502) | 0.00 (0.502) | **0.99 / 0.99** (0.656) |
| `3_unequal_len_null` | Yes | 1.00 (0.968) | 0.00 (0.500) | 0.00 (0.500) | **1.00 / 0.00** (0.502) |
| `4_unequal_len_edge04` | No | 1.00 (0.977) | 0.00 (0.499) | 0.00 (0.499) | **1.00 / 1.00** (0.654) |
| `5_sparse_50pct_ties_null` | Yes | 1.00 (0.969) | 0.00 (0.483) | 1.00 (0.942) | **1.00 / 0.00** (0.501) |
| `6_nonlinear_log1p_null` | Yes | 1.00 (0.959) | 0.00 (0.506) | 0.00 (0.506) | **0.00 / 0.00** *(refused)* |
| `7_poisson_count_null` | Yes | 1.00 (0.643) | 0.00 (0.497) | 0.99 (0.590) | **0.00 / 0.00** *(refused)* |
| `8_outliers_1pct_linear_null` | Yes | 1.00 (0.964) | 0.11 (0.506) | 0.11 (0.506) | **0.00 / 0.00** *(refused)* |

---

## 4. Explicit Scope & Non-Claims (Mandatory for Manuscript)

- **Length bias is NOT solved in general.** Linear residualization cannot debias discrete count-difference features (which suffer MNAR `y == 0` truncation), ordinal Likert scales, nonlinear length curves, or small-sample training splits (`HypoBench` train `n = 200 < MIN_FIT_N = 1000`).
- **`claim_v270` is strictly a fail-closed secondary diagnostic** restricted to continuous, light-tailed, homoskedastic, i.i.d. linear features with `n_fit >= 1000` and bounded length leverage (`bias_z <= 0.05`).
- **Known out-of-scope residual assumptions (documented transparently):**
  1. Clustered training splits (e.g., high-ICC shared `post_id`s without deduplicating train to 1 pair/post) underestimate homoskedastic OLS slope SE (`15.4%` cond. FWER in `redteam_v270_probe.py` Attack 4b).
  2. High-noise nonlinearities below the `NONLIN_ALPHA = 0.001` F-test power floor (`log1p` with `noise = 4.0` at `n_train = 2000`, Attack 5).
  3. Zero-mean heavily skewed evaluation confounders (`mean(C_eval) == 0` with asymmetric tails, Attack 6).
