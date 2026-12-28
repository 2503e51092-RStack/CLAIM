# Stage 6: Red-Team & Methodology Audit Report (`v2.7.0` + Part A)

- **Date:** 2026-12-28
- **Repo / Branch / Base Commit:** `G:\CLAIM-v2-paper`, branch `v2-paper`, HEAD `d8532ac`
- **Model Disclosure:** Executed in Antigravity (Gemini). External cross-family (e.g., Claude / OpenAI) adversarial review remains optional if strict multi-vendor independence is required.
- **Test Verification:** `.venv\Scripts\python.exe -m pytest -q` → **`48 passed in 14.47s`** (including `T1`–`T11` in `tests/test_v270_sanitizer.py`).

---

## 1. Analytical `R6` Binary ICC Verification (`sims/r6_analytical_bin_icc.py`)

We computed the exact bivariate-normal binary ICC `bin_icc = (P(Z_1 < thr, Z_2 < thr) - p0^2) / (p0*(1-p0))` (`p0 = 0.55`, `thr = norm.ppf(0.55)`) and compared it against the 2,000-draw MC probe in `work/stage2_repro/v2_confirmatory/r6_clustering.csv`:

| `cs` | `latent_rho` | `mc_bin_icc` | `exact_bin_icc` | Diff (`mc - exact`) | `mc_adj` | `exact_n_eff` |
|---:|---:|---:|---:|---:|---|---:|
| `5` | `0.00` | `0.001103` | `0.000000` | `+0.001103` | `deff_n249` | `250` |
| `5` | `0.11` | `0.074574` | `0.069825` | `+0.004749` | `deff_n193` | `195` |
| `5` | `0.25` | `0.163865` | `0.160213` | `+0.003651` | `deff_n151` | `152` |
| `5` | `0.50` | `0.329428` | `0.332436` | `-0.003008` | `deff_n108` | **`107`** |
| `10` | `0.00` | `0.006356` | `0.000000` | `+0.006356` | `deff_n236` | `250` |
| `10` | `0.11` | `0.067491` | `0.069825` | `-0.002334` | `deff_n156` | `154` |
| `10` | `0.25` | `0.161939` | `0.160213` | `+0.001726` | `deff_n102` | `102` |
| `10` | `0.50` | `0.331826` | `0.332436` | `-0.000610` | `deff_n63` | `63` |

**Finding:** At `cs=5, latent_rho=0.50`, the exact analytical `n_eff` is **`107`** (not `108`), which is the exact cell where `holm_pooled` FWER jumps to `0.0540` (`> 0.05`) due to `np.rint(k / deff)` discretization. DEFF deflation is therefore genuinely anti-conservative in that cell and should not be marketed as strict finite-sample FWER control (prefer `1 pair/post_id` deduplication or cluster-level bootstrap).

---

## 2. Red-Team Findings on `src/claim_v270.py` & `Part A`

1. **`min_fit_n = 1000` vs. HypoBench `N = 250` splits (Usability / Scope):**
   `TextLengthSanitizerV270` defaults to `min_fit_n = 1000` (`src/claim_v270.py:60`). On HypoBench-sized splits (`N = 250`), `fit()` raises `ValueError` unless `allow_small_train=True` (marking `certifiable=False`) or `min_fit_n` is overridden. This is an intentional fail-closed guard against finite-sample slope error, but manuscripts using `v2.7.0` must state clearly that `v2.7.0` refuses small-sample residualization rather than silently certifying it.
2. **`binarize_pairwise_v270` `wins` when `non_tie=False` (Caller Contract Risk):**
   In `src/claim_v270.py:515`, `wins = ((san > 0.0) == first).astype(int)` evaluates `(NaN > 0.0)` as `False`, producing `0` or `1` depending on `first_is_a` for dropped ties. Downstream callers **must** mask by `non_tie` before counting `k` and `n`; failing to mask by `non_tie` would silently treat dropped ties as losses (`first=True`) or wins (`first=False`).
3. **`claim_sqrt_ni_only` Exchangeability Assumption (Methodological):**
   As noted in `reports/stage2.md` §3, `claim_sqrt_ni_only` (`p_cal <= sqrt(alpha/m)` and `p_test <= sqrt(alpha/m)`) controls FWER only under `cal`/`test` exchangeability (`p_cal = p_test <= 0.55`). Under adversarial non-exchangeability (`p_cal = 0.55, p_test = 1.0`), FWER inflates to `1 - (1 - sqrt(alpha/m))^m` (`~0.67` at `m=24`). Any paper recommending `claim_sqrt_ni_only` must scope it strictly to randomized/exchangeable `cal`/`test` splits.
4. **Raw-Tie Independence Assumption (`src/claim_v270.py:44`):**
   `fit(..., drop_raw_ties=True)` excludes `|raw| < tie_tol` from OLS estimation, which prevents sparse-feature slope attenuation (`B2`) but assumes tie occurrence is independent of `words_diff`. If ties correlate strongly with length differences, excluded-tie OLS estimates the conditional slope on non-ties only.
5. **Part B POSIX Scoring Blocker (Unchanged):**
   `sims/sandbox_run.py` requires POSIX `resource` (`RLIMIT_AS`, `RLIMIT_CPU`). On this Windows host (`WSL_E_DEFAULT_DISTRO_NOT_FOUND`, no Docker), Part B hypothesis scoring remains blocked until run on Linux/Ubuntu CI or WSL.

---

## 3. Verdict

- **Code & Part A Integrity:** **PASS (with disclosed caveats above)**. All `48` unit/hardening tests pass, `R6` sawtooth is mathematically explained via `sims/r6_analytical_bin_icc.py`, and frozen `v2.6.2` core modules remain untouched.
- **Remaining External Dependencies:** POSIX execution for Part B scoring (`G:\CLAIM\sims\sandbox_run.py`) and Layer 2 (`work/cache_muse/`, `work/cache_gemini/`).
