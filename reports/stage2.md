# Stage 2: Part A Reproduction & Code Audit Report

- **Date:** 2026-12-24
- **Repo / Branch / Commit:** `g:\CLAIM-v2-paper`, branch `v2-paper`, base commit `1482f4e` (`v2.6.2.post2`)
- **Independence disclosure:** Original Part A was executed in a prior Antigravity session; this reproduction was also executed in Antigravity (Gemini Helium), in a clean clone with a fresh `.venv` (Python `3.12.5`, NumPy `2.5.5`, SciPy `1.18.1`, pandas `3.1.2`). A cross-family AI audit in Stage 6 remains recommended for strict "different AI from the author" independence.
- **Untouched reference scripts (`sims/parta_ref/`):** copied verbatim from `CLAIM_v2_PartA_results_2026-12-23.zip` (SHA-256 `c85cfd670d90236d46e1b33dbfb3b6282c81b172b04c980eb64b6b6a2a822b4b`), executed via wrapper `sims/run_stage2_repro.py` that redirects only `OUT_DIR` / `SHP_DIR` into `work/stage2_repro/`.
  - `v2_head_to_head.py`: `3d51e07ddc601d7999a3bc96fb1cb3f19de3f406bbf7b810dd1185e204682e1d`
  - `v2_head_to_head_r2_r7.py`: `7b47fa388c8965648e6dffeae68156ec924c31002c7084d377baa1304dc58a6f`
  - `v2_shp_benchmark.py`: `beecd448b295164eb9288e4190c1b408ed5c573f1ae5aedee99cf69484dc3c03`
  - `v2_layer2_reanalysis.py`: `3607daff2d485c1c2291943a62ac50e73142a2ff51f67392de9239cc3c8b362e`
  - `v2_pair_tie_preserving.py`: `dcf31af2ed97267c9a35a49ff32d22a9252a648cefa73b499fa1353df35b72d6`

## 1. Commands & Output SHA-256s

- `SHP` fetch & run (`stanfordnlp/SHP`, pinned revision `e94b5f326027`, 18 val JSONs -> `18,436` rows, 18 test JSONs -> `18,409` rows, `0` `post_id` overlap; zero raw text committed/uploaded):
  - `g:\CLAIM-v2-paper\.venv\Scripts\python.exe -u g:\CLAIM-v2-paper\sims\run_stage2_repro.py shp` (`28.5s`, exit `0`)
  - *(Note: initial fetch script looked for `.parquet` at `e94b5f326027`; fixed to download the 18 subreddit `.json` files per split at exact `e94b5f326027` and save local gitignored parquets.)*
- `R1`–`R7` run (`R1` seed `20261223`, `R2`–`R7` seed `20261224`, `reps=20,000`, `B_RW=400`):
  - `g:\CLAIM-v2-paper\.venv\Scripts\python.exe -u g:\CLAIM-v2-paper\sims\run_stage2_repro.py sims` (`R1`: `157.5s`, `R2`–`R7`: `1172.4s`, exit `0`)
- Diff command:
  - `g:\CLAIM-v2-paper\.venv\Scripts\python.exe g:\CLAIM-v2-paper\sims\compare_stage2_csvs.py <golden_work_dir> g:\CLAIM-v2-paper\work\stage2_repro` (exit `1`, `GAPS/MISMATCHES`: `48` `deff_n*` rows had unmatched keys and were never compared, plus `12` diagnostic flags on `realized_bin_icc`, explained in §2 below).

| Reproduced CSV (`work/stage2_repro/`) | SHA-256 | Diff Status vs Golden |
|---|---|---|
| `v2_confirmatory/r1_clean_null.csv` | `5dd7a72e57dc738adee1493955cf26d8488d115fcc4b709724c10bdc8c47910a` | `reps` `624/624` exact; `FWER`/`mean_FDP` `over_3se=0` (`max_z_diff=2.24`, `max_z_single=4.00`) |
| `v2_confirmatory/r1_clean_mixed.csv` | `2159d65f8592f5e0e58512e5cd9dce4e1a573335c4f31ee10d8ed3ee12535b06` | `reps` `780/780` exact; `FWER` `max_z_diff=2.68`, `power` `1.47`, `mean_FDP` `1.95` (`over_3se=0`) |
| `v2_confirmatory/r2_correlated_rw.csv` | `646b8a6c4c184b3c92ca1501a84389145b588ea7cd44e8f3857c98f538cdcf89` | `reps` `405/405` exact; exact rules 100% exact; `rw_*` `401/405` FWER exact (`max_abs_diff=5e-5`), `259/270` power exact (`3.75e-5`) |
| `v2_confirmatory/r3_length_confound.csv` | `abd81737fb9f596a856ed27531915f4cd5316bdbab07a2953e3413b65bb92431` | **BIT-EXACT** (`30/30` on `is_false`, `mean_cal_acc`, `pass_rate`) |
| `v2_confirmatory/r4_tic_leakage.csv` | `f2360cd4b09d23091094496d4d4408bdb6e31e61f5c68e6a6e9e5ea6fb9e74a9` | `n_clean` `36/36` exact; `mean_raw_acc` max diff `4.08e-7`; `FWER` `24/36` exact (`max_z_diff=1.00`) |
| `v2_confirmatory/r5_ood_shift.csv` | `4295fcd063c3ad85890536818264df3a0c488a3bc88bcd4175b70a50cec8a85e` | `over_3se=0` (`max_abs_diff=0.000823`, `max_z_diff=0.47`) |
| `v2_confirmatory/r6_clustering.csv` | `a6d79a2337b5ee1cb434aeff93bad47286cde72915fae0847865906127b22951` | `naive_iid` `over_3se=0` (`max_z_diff=2.30`); `deff_n*` labels drifted (`48` unmatched keys — **explained in §2**) |
| `v2_confirmatory/r7_winners_curse.csv` | `ac5ef52512ac51a5c8687641d37e0d410bdd3a2323dee52215c17da4467f6c13` | `over_3se=0` (`max_abs_diff=0.0024`, `max_z_diff=1.52`) |
| `v2_confirmatory/admissibility_summary.csv` | `cf9b6d03379198d2ae9eebf1454155162f265fedb3768990d61db929839d55a3` | `15/15` exact on `n_null_cells`, `admissible`, `n_cells_rejected`; `max_FWER` `over_3se=0` (`max_z_diff=1.13`) |
| `v2_shp/shp_rule_summary.csv` | `e6ab654b914cb28046ae4233c06d0902e517e9b2ff7eb770796764e7366f19c3` | **BIT-EXACT** (`432/432` across counts and exact feature sets) |
| `v2_shp/shp_item_churn.csv` | `335c7b7d5ef993eea47f97d34a0a3569a3116ed812ad302f89b00e76abeee8ba` | **BIT-EXACT** (`84/84` across counts and entered/exited sets) |
| `v2_shp/shp_feature_details.csv` | `9b7e150711b3b299f7480f143cd18de847a55c04f732ab30cdd247f5def92c36` | **BIT-EXACT** (`120/120` across all counts and boolean decisions) |

## 2. Explained Discrepancies & New Findings

1. **`R2` `±1` replicate diff on `rw_pooled`/`rw_screen` only:** All exact-binomial rules matched 100%; only `rw_pooled`/`rw_screen` differed by `1` replicate (`±5e-5`) in 4 FWER rows and `<= 3.75e-5` in 11 power rows, consistent with BLAS / `np.linalg.eigh` floating-point tie rounding at `~1e-15`. Importantly, the mixed-world maximum for `rw_pooled` reproduced **verbatim** (`1018/20000 = 0.0509` at `rho_hyp=0.7, N=500, p_true=0.65`, `power=0.999912`).
2. **RNG stream drift on `R1` and `R4`–`R7`:** `R2` (`standard_normal`) and `R3` (`standard_normal` + `integers`) matched identically, and drift appeared starting at `R4` (`rng.binomial`, `mean_raw_acc` max diff `4.08e-7`) as well as `R1` (`rng.binomial`). Mean diffs on `R1` mixed are negligible (`power_r - power_g = -4.92e-6`, `FWER_r - FWER_g = -9.35e-5`), and zero cells exceed `3 * SE_diff`. (Note: comparator's initial `z_single` flagged rare `0` vs `4/20000` cells only because single-run `SE` was floored at `1/reps = 5e-5`; `z_diff` passed every cell.)
3. **NEW FINDING — `R6` DEFF discrete rounding sawtooth (`deff_n107` vs `deff_n108`):** `v2_head_to_head.py:502–505` estimates `bin_icc` from a 2000-draw MC probe, so minor stream drift shifted `bin_icc` by `~0.003–0.009` (e.g. `cs=5, rho=0.50`: `0.332105` -> `0.329428`, shifting `n_eff` from `107` to `108`; `cs=10, rho=0.00`: `-0.002222` -> `0.006356`, shifting `n_eff` from `250` to `236`). That single-unit change in `n_eff` jumped the discrete rejection threshold disproportionately:
   - `n_eff = 107` (`deff = 2.3284`, `2*n_eff = 214`): `kcrit = 139` (raw `kp ≈ 323`, `0.6460`) → `holm_pooled FWER = 0.05400`.
   - `n_eff = 108` (`deff = 2.3177`, `2*n_eff = 216`): `kcrit = 141` (raw `kp ≈ 326`, `0.6520`) → `holm_pooled FWER = 0.03060`.
   - Thus the `0.0517–0.0540` overshoot noted in `PART_A_RESULTS_2026-12-23.md` line 18 reflects a discrete `np.rint(k / deff)` rounding sawtooth (confirmed across 3 seeds in Claude's `r6_probe_out.txt`: `n_eff=107` gave `0.0538–0.0559` vs `n_eff=108` `0.0298–0.0301`). Because `0.054–0.056` exceeds `0.05`, **DEFF deflation is anti-conservative in that cell** (and `R6`'s `bin_icc` should be computed analytically or with a larger probe in future work).
4. **`realized_bin_icc` diagnostic flags (`12` rows in `R6`):** `realized_bin_icc` is an independent 2,000-draw MC probe (not a `reps=20,000` binary rate). `compare_stage2_csvs.py` applied `DEFAULT_REPS=20,000` `SE_diff` to that diagnostic column (producing `max_z_diff=374,141` near `0.0`), so those `12` flags are a comparator-assumption artifact rather than a simulation mismatch; the actual MC shift in `realized_bin_icc` is `<= 0.0086`.
5. **Minor rounding in `PART_A_RESULTS_2026-12-23.md`:** golden CSV prints `0.22905` (`0.2290` under banker's rounding vs text `0.2291`) and `bh_pooled` mixed min `0.0537` (vs text `0.0538`).

## 3. Code Audit vs Preregistered Definitions

- **`holm_reject` / `holm_vec`:** sorts p-values ascending, compares `p_(r) <= alpha / (m - r)`, stops at first failure. Exact Holm step-down.
- **`log_e_unif_table` / `e_holm_reject`:** exact closed-form uniform-mixture LR e-value over `q in (0.55, 1)` (`betaln(k+1, n-k+1) + beta.logsf(p0, k+1, n-k+1) - log(1-p0) - k*log(p0) - (n-k)*log(1-p0)`) with e-Holm threshold `log((m - r)/alpha)`. Exact.
- **`rw_batch_stepdown` & `rw_screen_batched`:** Gaussian multiplier Max-T step-down over empirical correlation `R_hat` with fixed null SE `sqrt(0.55*0.45/n)` and `(1 + count) / (B + 1)` correction. `rw_screen_batched` uses exact MVN marginalization onto survivor mask `S`. Caveats: asymptotic Gaussian approximation (not exact discrete Bernoulli resampling under `0.55`); `B = 400` granularity `1/401 = 0.00249`; `v2_shp_benchmark.py:169–173` clips negative eigenvalues from pairwise-complete NaN correlation matrices.
- **`claim_sqrt_split` / `claim_sqrt_ni`:** checks `p_cal <= sqrt(alpha/m)` and `p_test <= sqrt(alpha/m)`. **Critical assumption:** requires `cal` and `test` to be **exchangeable** i.i.d. draws sharing the same parameter `p_cal = p_test <= 0.55`. If non-exchangeable (e.g. `p_cal = 0.55`, `p_test = 1.0`), per-hypothesis error becomes `sqrt(alpha/m)` (`0.0456` at `m=24`), inflating `FWER` up to `0.674`. Also designed after observing `v2.6.2` failures.
- **Cluster grouping (`v2_shp_benchmark.py`):** splits `cal`/`test` strictly by `post_id` (`assert len(cal_posts & test_posts) == 0`); `dedup_one_per_post` uses deterministic SHA-256 tie-break independent of labels.
- **`bh_reject` / `bh_vec`:** standard BH (FDR). Excluded from FWER claims; passes global-null cells (`max_FWER=0.04940` repro / `0.04975` golden) but violates FWER in mixed `R2` worlds (`0.0537–0.1829`).
- **Residualization `clip` caveat:** `v2_shp_benchmark.py:235–237` and `v2_pair_tie_preserving.py:96` call `san.transform(...)` with default `clip=True` (despite `claim_core.py:211–213` warning to use `clip=False` when binarizing by sign). `sims/v2_partb_analyze.py:162` correctly uses `clip=False`.
- **`R7` winner's curse:** `naive_m3` stays `<= 0.0471` because train (`ktr`) is strictly independent of `cal`/`test` (`kc`/`kt`).

## 4. Recommendations Backed by Reproduced Rows

| Recommendation | Exact Supporting Table Rows (golden / repro) | Key Caveats |
|---|---|---|
| `holm_pooled` for independent hypotheses | `admissibility_summary.csv` (`admissible=True`, `max_FWER=0.04855` / `0.04850`); `r1_clean_mixed.csv` `m=24,N=250,p=0.60`: `power=0.2524` vs `claim_v262=0.0078` | Fails under clustering (`r6_clustering.csv` `cs=10,rho=0.11`: `0.22905`) |
| `rw_pooled` for correlated hypotheses sharing items | `r2_correlated_rw.csv` `rho=0.7`: `N=100,p=0.65` `0.5682` vs `holm_pooled=0.4713`; `N=250,p=0.60` `0.3250` vs `0.2530`; pure-null `max_FWER=0.04945` / `0.04945` | Mixed `R2` reached `0.0509` (`rho=0.7,N=500,p=0.65`, `+0.58 SE` above `0.05`); `B=400` asymptotic Gaussian multiplier |
| `claim_sqrt_ni_only` for two-split + OOD | `r1_clean_mixed.csv` `m=24,N=250,p=0.60`: `0.1820` vs `0.0078`; `r5_ood_shift.csv` `pos_W4 (0.70->0.82)`: `0.9985` vs `claim_sqrt_2sided=0.2998`; `shp_rule_summary.csv` `upward_w4_shift ungrouped raw tic_on`: `6` vs `4` | Requires exchangeable `cal`/`test`; post-hoc design after observing `v2.6.2` failures |
| `e_unif_holm` for anytime / sequential validity | `admissibility_summary.csv` (`max_FWER=0.00105` / `0.00095`); `r1_clean_mixed.csv` `m=24,N=250,p=0.60`: `0.0375` vs `0.0078` | Much lower power than `holm_pooled` (`0.2524`) |
| Cluster handling for shared sources | `r6_clustering.csv` `cs=10,rho=0.11` naive `0.2290` vs DEFF `0.0420`/`0.0301`; `shp_rule_summary.csv` `matched_transfer raw tic_on`: `holm_pooled` `11 -> 2` (`ungrouped -> 1pp`) | Discrete `np.rint(k/deff)` causes sawtooth jumps (`n_eff=107` `0.0540` vs `n_eff=108` `0.0306`); prefer `1 pair/post_id` or cluster bootstrap |
| Legacy `claim_v262` not default | `r1_clean_mixed.csv` `m=24,N=250,p=0.60`: `0.0078`; `r5_ood_shift.csv` `pos_W4 (0.70->0.82)`: `0.2927`; `r6_clustering.csv` `cs=10,rho=0.50` naive `0.1148` | Severe conservatism + two-sided OOD rejection + fails under high ICC |

## 5. Layer 2 & Stage 4 Status

- **`sims/v2_layer2_reanalysis.py` and `sims/v2_pair_tie_preserving.py`:** Not rerun in this Antigravity session (`work/cache_muse/` and `work/cache_gemini/` are absent on this host). However, `stage2_layer2.md` (Claude session, 2026-12-24, Drive ID `10HR_wPHzs4Rv9zREdg-jr1FZ_TOpYMx2`) reports Layer 2 reproduced (`7` CSVs identical, `2` differ by `<= 5e-16`; not independently rerun here).
- **Stage 4 POSIX sandbox:** `sims/sandbox_run.py` cannot run natively on Windows because `wsl --list --all` reports `WSL_E_DEFAULT_DISTRO_NOT_FOUND` under user `mohdp`.

## GATE

- **R1–R7 & SHP:** **MET** (all `SHP` tables and `R3` bit-exact; `R2` exact rules exact; zero **matched** rate cells over `3 * SE_diff`, excluding the `48` unmatched `deff_n*` rows that were not compared and `12` diagnostic `realized_bin_icc` flags; comparator exited `1`).
- **Layer 2 (`cache_muse`/`cache_gemini`):** **Reproduced by Claude session** (`stage2_layer2.md`, Drive `10HR_wPHzs4Rv9zREdg-jr1FZ_TOpYMx2`); not rerun in this Antigravity session.
- **Cross-family AI check:** **OPEN** (recommended for Stage 6 red team).
