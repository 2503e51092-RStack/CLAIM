# CLAIM v2.7.0 Changelog & v2.6.2 Sanitizer Erratum

**Date:** 2026-12-24 (amended 2026-12-29 after red-team review)  
**Branch:** `v2-paper`  
**Frozen baseline status:** `src/claim_core.py`, `src/claim_fast.py`, and `src/claim_cli.py` remain strictly untouched at `v2.6.2` (`claim-gate verify` passes verbatim):
- `src/claim_core.py`: `c630e0b948ba47a310edd088229f85805b3b4ee7ab7c7000d140cc136d914c28` (`v2.6.2`)
- `src/claim_fast.py`: `ebe2a67ef6e0d33ab8365763df3e87673bb8e9983f056d7286ac8cbbc616c8b4` (**`v2.6.2.post2`**; note DOI `10.5281/zenodo.25418579` `post1` holds `e104800b...`)
- `src/claim_cli.py`: untouched.

> **Warning (all v2.6.x): length adjustment.** `TextLengthSanitizer`, used by `claim-gate audit --score-col`, removes slope x (length difference - training mean), not slope x length difference. If one side is systematically longer, part or all of that length advantage survives and can be certified. Do not rely on length-adjusted verdicts from v2.6.x unless the training mean length difference is close to zero; recheck earlier results. A fix is planned as v2.7.0.

---

## 0. Post-Attack Specification Change (2026-12-29)

After Claude's 2026-12-28/29 red-team demonstrated that zero-mean skewed noise and zero-mean zero-skew asymmetric noise (`P(>0) = 0.62`) pass OLS residualization and certify `100/100` under the downstream exact binomial sign test, the `v2.7.0` null hypothesis was **explicitly changed post-attack** (author-confirmed 2026-12-29):

- **Locked `v2.7.0` null:** `"pairwise win share of length-adjusted scores <= 0.55, conditional on the train-fitted linear term, among raw non-ties."`
- **Price / non-claim:** The sign test certifies a **win share**, NOT a mean "quality edge beyond length". Report the mean adjusted difference with an interval only as a secondary descriptive result.
- **Exactness assumptions:**
  1. Train split is disjoint from eval split (enforced by ledger).
  2. Eval pairs are independent.
  3. The raw-tie rule (`|raw| < tie_tol` excluded) is fixed in advance.
- **Guard roles under this null:** Curvature (`Guard #3`), heavy-tail/skew (`Guard #4`), and coarse-lattice (`Guard #1`, now mode-gap + mode-anchor) guards are **not required for type-I validity** of the win-share null conditional on the train-fitted linear term. They are kept as **deliberately conservative refusals / interpretation guards** (and `transform()` emits an explicit `eval_confounder_shift` warning when eval confounders shift materially in mean or exceed train `[q01, q99]` on `> 5%` of rows).
- **Stage 4 pre-registration:** If any Stage 4 / Part B pre-registration document states the old "quality edge beyond length" null, file a dated amendment BEFORE any scoring runs.

---

## 1. Erratum on Frozen `v2.6.2` `TextLengthSanitizer` (Two Distinct Bugs)

Auditing `v2.6.2` (`src/claim_core.py`) on real LLM hypothesis evaluations and unequal-length stress tests uncovered **two distinct bugs** in centered OLS length residualization:

1. **Bug A — Sparse-feature pairwise tie-breaking (`|raw_diff| == 0`):**  
   In `v2.6.2` (`src/claim_core.py:222,229`), `TextLengthSanitizer.transform` subtracts `Z_centered @ slope` from every row, including raw pairwise ties (`score_A == score_B`, i.e., `raw_diff == 0`), where `Z_centered = Z - mean(Z_train)` using train-standardized confounders. When a sparse regex/keyword feature ties on >= 50% of pairs and has a non-zero fitted length slope, residualization converts every raw tie into `-(Z_centered @ slope)`, injecting a pure length signal into rows where the hypothesis abstained.
   - **Impact on Layer 2 HypoBench strict `claim_v262_2sided` counts (`m = arm * task`, independently reproduced `2026-12-29` against `D:\CLAIM-git\work\cache_muse` and `cache_gemini` under both `clip=True` and `clip=False`, byte-for-byte identical CSVs):**
     - **Muse Spark 1.3:** `24/384` (legacy `v1` tie-breaking) -> **`18/384`** (`persuasive_pairs`: `9 -> 3`; `deceptive_reviews`: `15 -> 15`; `headline_binary`/`retweet`: `0 -> 0`).
     - **Gemini 3.5 Flash:** `8/384` (legacy `v1` tie-breaking) -> **`1/384`** (`persuasive_pairs`: `7 -> 0`; `deceptive_reviews`: `1 -> 1`; `headline_binary`/`retweet`: `0 -> 0`).
     - **Verified hashes:** `v2_pair_tie_preserving.py` (`DCF31AF2ED97`), `pair_tie_preserving_summary.csv` (`8C6F96D477EF`), `pair_tie_preserving_by_task.csv` (`6DB68DE08424`).
   - **Layer-2 & UltraFeedback `mean_words_diff` balance check (`2026-12-29`, for Bug B impact):**
     - `persuasive_pairs` `train` (`n=200`): `mean_wd=-0.435`, `sd=5.601` (`abs_z=0.078`); `test` `-0.098` (`0.015`); `ood` `+0.062` (`0.008`).
     - `headline_binary` `train` (`n=200`): `mean_wd=+0.675`, `sd=3.351` (`abs_z=0.201`, stayed `0/384` certified); `test` `-0.132` (`0.036`); `ood` `-0.254` (`0.064`).
     - `retweet` `train` (`n=200`): `mean_wd=-0.335`, `sd=5.572` (`abs_z=0.060`); `test` `-0.104` (`0.018`); `ood` `-0.368` (`0.059`).
     - `ultrafeedback_ledger.jsonl.gz` (`n=2000`): `ALL` `mean_diff=5.617`, `sd=140.859` (`0.040 SD`, `mean_y=0.0`); `IND` (`n=1344`) `6.175`, `sd=149.033`; `OOD` (`n=656`) `4.476`, `sd=122.41`.
   - **Manuscript rule:** Retire legacy `24/384` and `8/384` as headline counts; report them strictly side-by-side with `18/384` and `1/384` in the erratum/ablation table.

2. **Bug B — Centered-confounder subtraction leaves `E[Z_train] @ slope` under unequal lengths (and retaining raw ties biases the slope):**  
   In `src/claim_core.py:197,222,229`, `fit()` fits L2-penalized slopes (`RIDGE_ALPHA = 1.0`, line 46) against `Z_centered = Z - mean(Z_train)` and `vals - mean(vals)`, and `transform()` returns `vals - (Z_centered @ slope)` with default `clip=True` (no intercept subtraction). Under equal lengths (`E[words_diff] = 0`, Regime 2 `2_equal_len_edge04`), `v2.6.2` preserves the true quality edge (`1.00` rejection rate, mean win share `0.6574`). Under unequal lengths (`E[words_diff] = 10.0`, Regime 3 `3_unequal_len_null`), subtracting `Z_centered @ slope` leaves the full length-mean bias `E[Z_train] @ slope` inside every residual, producing `1.00` false rejections (mean win share `1.0000`). Measured sweep (`claude_step2_probe.py`, pure length score, no edge): `mu=0 -> 0.487`, `mu=2 -> 0.831` (certifies), `mu=5 -> 0.993` (certifies), `mu=10 -> 1.000` (certifies).

---

## 2. `v2.7.0` Changes & Red-Team Fixes (2026-12-24 & 2026-12-29)

`src/claim_v270.py` implements uncentered slope-only residualization (`score - C @ slope`) with pairwise raw-tie exclusion in `fit()` and preservation (`NaN`) in `transform(..., clip=False)`:

- **Guard #1 (Discrete / Ordinal / Coarse-Lattice Refusal, conservative):** Refuses `n_unique_fit < 20`, point-mass dominance (`top1 >= 0.25` or `top2 >= 0.50`), exact integers with `1 / scale_eff >= 0.15`, and (2026-12-29 fix for V3/V3b) any coarse uniform lattice anchored at the sample mode using the **mode positive gap** (`step / scale_eff >= 0.15`, `>= 99%` on-grid), blocking scaled/half-integer count diffs even with jittered outlier rows.
- **Guard #4 (Heavy-Tail / Outlier Scale Guard, conservative):** Computes `mad_sd = 1.4826 * MAD(resid_lin)` and `tail_scale_ratio = resid_sd / mad_sd`, refusing continuous features with `tail_scale_ratio > 1.50`.
- **V4 Fix (Fail-Closed Eval Confounders, 2026-12-29):** `transform()` refuses missing/non-finite eval confounders unless `allow_missing_confounders=True`.
- **V1 Warning (Eval Confounder Shift Interpretation Warning, 2026-12-29):** `transform()` emits a `UserWarning` and populates `last_transform_warnings_` if `eval_C` shifts in mean (`|z| > 0.50`) or falls outside train `[q01, q99]` on `> 5%` of rows.
- **Code Bug 8 & 9 & Ridge Guards:** Zero-variance confounders excluded from `lstsq` (constant non-zero train confounders fail closed); boolean feature series rejected in `transform()`; `ridge_alpha > 0.0` refused for certification.
- **C1 Fix (`sims/v2_partb_analyze.py`, 2026-12-29):** Score cache keyed on `sha256(hid, sha256(code), texts_sha256, sandbox_sha256)` with stored-key verification on read.
- **S1 Fix (`sims/sandbox_run.py`, 2026-12-29):** Replaced in-process AST denylist + `exec()` with a fail-closed OS-isolation wrapper requiring `docker`, `podman`, or Linux `bwrap` (no network, empty env, read-only input mounts, CPU/memory/timeout limits, output length and type validation), plus an explicit opt-in `--outer-container` / `CLAIM_OUTER_CONTAINER=1` mode for disposable offline Linux containers (child `python -I`, `env={}`, `start_new_session=True`, CPU/memory rlimits, timeout, output validation). Verified live on Kaggle CPU (`2026-12-29`):
  - Nested `bwrap` (`drpashamd4r/claim-s1-sandbox-verify`, `sha256=0c171460e732...`): `apt-get install bubblewrap` succeeded, but Kaggle blocks unprivileged user namespaces (`CapEff: 00000000a80425fb`); all 4 probes failed closed with `rc: 1` (zero leaks, `benign_ok: false`).
  - Outer-container mode (`drpashamd4r/claim-s1-outer-verify`, `enable_internet: false`, `sha256=c2b645ee6c44...`): `default_fails_closed: true` (`rc: 2`), `outer_benign_ok: true` (`[2.0, 4.0]`), `outer_env_leaked: false` (`[0.0, 0.0]`), `outer_net_allowed: false` (`[null, null]`), and `outer_same_uid_canary_readable: true` (`[31337.0, 31337.0]`). **Operational rule:** any Stage 4 scoring notebook using `CLAIM_OUTER_CONTAINER=1` must run with `enable_internet: false`, zero secrets/env vars, and only scoring inputs mounted (pre-fetch datasets in a separate notebook that runs zero model-written code).
  - **Stage 4 static OS/file-access audit (`2026-12-30`):** Because Kaggle's outer-container mode had `outer_same_uid_canary_readable: true`, both scored Stage 4 response JSONLs from private dataset `drpashamd4r/claim-v2-stage4-inputs` were downloaded and scanned in full (`open`, `open(`, `os`, `pathlib`, `read_`, `subprocess`, `importlib`, `__`, plus `sys|shutil|socket|urllib|requests|builtins|eval|exec|compile|getattr|globals|locals` and top-level `import`s):
    - `gemini-3.8-flash` (`48` jobs, `308,915` chars, `sha256=7f717bdbb4dffac5795ea997560f3ff4c334555e88718e6ff7c56722f62dd372`, matches `stage4_summary.md`): imports = `['collections', 'math']`; **`0` hits** for `open`, `os`, `pathlib`, `read_`, `subprocess`, `importlib`, and `__`; `2` benign secondary hits (`'math' in globals()` before `math.sqrt` in `dreaddit|A_zeroshot|2` and `shp_matched|C_data|3`).
    - `gpt-oss-120b` (`48` jobs, `184,733` chars, `sha256=e01ca1d6288a2293dff8f91bbf6a2d2746d0b185db0d5f9ca7e2a39f9b2ac5ca`, matches `stage4_summary.md`): imports = `['re']`; **`0` hits** for `open`, `os`, `pathlib`, `read_`, `subprocess`, `importlib`, and `__`; `9` benign secondary hits (all `re.compile(...)` calls in `dreaddit|C_data|1..3` and `dreaddit|D_lit_data|1..3`).
    - **Follow-up underscore/dynamic-execution scan (`2026-12-30`):** Both files (`96` jobs total) were re-scanned for `\._`, `\beval\b`, `\bexec\b`, `\bgetattr\b`, and `\bchr\s*\(` (closing the `collections._sys` escape-route gap): **`0` hits** across all 5 patterns for both `gemini-3.8-flash` and `gpt-oss-120b`.
    - **Caveat:** A clean static scan lowers the risk of label lookup in these 2 runs but does not replace true filesystem isolation (e.g., Docker with read-only scoring mounts on CI/Linux). The CI escape test (`a8973a3`, committed 8 minutes after `b69a667`) exercises the Docker path, not the Kaggle outer-container mode used for Stage 4.

---

## 3. Side-by-Side Length Stress-Test Summary (`stage3_length_stress.csv`, 100 reps, H0: p <= 0.55)

| Regime | Null? | `raw` Rej (Share) | `v262_legacy` Rej (Share) | `pair_tie_preserving` Rej (Share) | `v270_optA` Accept / Rej (Share) |
|---|:---:|---:|---:|---:|---:|
| `1_equal_len_null` | Yes | 0.00 (0.500) | 0.01 (0.502) | 0.01 (0.502) | **1.00 / 0.00** (0.501) |
| `2_equal_len_edge04` | No | 0.41 (0.560) | 1.00 (0.657) | 1.00 (0.657) | **0.99 / 0.99** (0.656) |
| `3_unequal_len_null` | Yes | 1.00 (0.968) | 1.00 (1.000) | 1.00 (1.000) | **1.00 / 0.00** (0.502) |
| `4_unequal_len_edge04` | No | 1.00 (0.977) | 1.00 (1.000) | 1.00 (1.000) | **1.00 / 1.00** (0.654) |
| `5_sparse_50pct_ties_null` | Yes | 1.00 (0.969) | 1.00 (0.750) | 1.00 (0.999) | **1.00 / 0.00** (0.501) |
| `6_nonlinear_log1p_null` | Yes | 1.00 (0.959) | 1.00 (0.981) | 1.00 (0.981) | **0.00 / 0.00** *(refused)* |
| `7_poisson_count_null` | Yes | 1.00 (0.643) | 1.00 (0.626) | 1.00 (0.644) | **0.00 / 0.00** *(refused)* |
| `8_outliers_1pct_linear_null` | Yes | 1.00 (0.964) | 1.00 (1.000) | 1.00 (0.995) | **0.00 / 0.00** *(refused)* |

---

## 4. Explicit Scope & Non-Claims

- **Length bias is NOT solved in general.** Linear residualization does not certify a mean quality edge beyond length, and does not cover discrete count-difference features, ordinal Likert scales, nonlinear length curves, or small-sample training splits (`HypoBench` train `n = 200 < MIN_FIT_N = 1000`).
- **Known out-of-scope residual assumptions:**
  1. Clustered training splits (e.g., high-ICC shared `post_id`s without deduplicating train to 1 pair/post) underestimate homoskedastic OLS slope SE (`15.3%` cond. FWER, `19/124` accepted, `9.5%` uncond. in `redteam_v270_probe.py` Attack 4b).
  2. High-noise nonlinearities below the `NONLIN_ALPHA = 0.001` F-test power floor (`log1p` with `noise = 4.0` at `n_train = 2000`, Attack 5).
  3. Zero-mean heavily skewed evaluation confounders (`mean(C_eval) == 0` with asymmetric tails, Attack 6).
