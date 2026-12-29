# Stage 4 Part B Offline Run Summary (2-Model Batch)

- **Date:** 2026-12-29
- **Branch:** `v2-paper` (does not modify `main`, `v2.6.2`, `v2.6.2.post2`, or any frozen files)
- **Kaggle dataset (private):** `drpashamd4r/claim-v2-stage4-inputs` (`29` files, `24.5 MB`, zero `.env` files)
- **Kaggle kernel (private, offline):** `drpashamd4r/claim-stage-4-part-b-offline` (`enable_internet: false`, `CLAIM_OUTER_CONTAINER=1`, `env={}`, CPU/memory rlimits, `timeout=60`)
- **Runner hashes:**
  - `src/claim_core.py`: `c630e0b948ba47a310edd088229f85805b3b4ee7ab7c7000d140cc136d914c28`
  - `src/claim_fast.py`: `ebe2a67ef6e0d33ab8365763df3e87673bb8e9983f056d7286ac8cbbc616c8b4` (`v2.6.2.post2`)
  - `src/claim_cli.py`: `030b6aa56d6df62adc257a0b477c268be789c1fd8171068474547cfdd3cc124a`
  - `sims/partb_json_parser.py`: `b23d7aaf30ac02794b70ac991097515bc5de1fbfe94a306b3c6e655bbef76b03`
  - `sims/sandbox_run.py`: `c2b645ee6c4405ac57b7b76c0df7f9e6190e8a1aab0382b83092196d3e341181`
- **Model responses (`D:\CLAIM-git\work\responses_v2\claim-v2-partb-gen-priv\1\`):**
  - `gemini-3.8-flash` (`run_id=10400319`): `7f717bdbb4dffac5795ea997560f3ff4c334555e88718e6ff7c56722f62dd372`
  - `gpt-oss-120b` (`run_id=10400411`): `e01ca1d6288a2293dff8f91bbf6a2d2746d0b185db0d5f9ca7e2a39f9b2ac5ca`
- **Note on batch scope:** This run covers the 2 Kaggle Benchmarks models present on disk (`gemini-3.8-flash`, `gpt-oss-120b`). It does not cover the missing 3-model batch (`0394e508...`, `5683f0a4...`, `f87be8e5...`).
- **Seeds:** `split_seed=20261225`, `rw_seed=20261226`, `b_rw=2000`.
- **Privacy check:** Aggregate CSV/JSON outputs only (`stage4_manifest.json`). No `.parquet`, `.jsonl`, or raw SHP text exported.

## 1. Pre-Registered Predictions (`partb_bp_verdicts.csv`)

| Prediction | Parse mode | Verdict | Evidence |
|---|---|---|---|
| `B-P1` | `repaired` | `SUPPORTED` | `dreaddit+gptgc uncorr_050=184 -> twosplit_bonf=42 (core_drop=142) -> claim_v262_in=42 (guard_drop=0) -> 2sided=17` |
| `B-P2` | `repaired` | `NOT_SUPPORTED` | `SHP high-tie(>=50%) broken_by_v1=240/240; raw->v1 entered=94; v1->pair_tie_preserving exited=94, entered=72` |
| `B-P3` | `repaired`, `strict` | `SUPPORTED` | `cluster_safe_1pp: ni=0 vs 2s=0; ungrouped: ni=4 vs 2s=3` |
| `B-P4` | `repaired`, `strict` | `SUPPORTED` | `6/6 (model, rule) pairs have ungrouped > cluster_safe_1pp` |
| `B-P5` | `repaired`, `strict` | `SUPPORTED` | `4/4 (model, m_def) cells satisfy v262_2sided < sqrt_ni and v262_2sided < holm_pooled` |
| `B-P6` | `dataset_invariant` | `SUPPORTED` | `gptgc_detect full_test: tic_drop=229/300 (0.7633), leakage_collapse=True, post_AI_count=0 (pre=150)` |

## 2. Primary Totals (`strict`, `repaired`, `m_arm_task`)

| Rule | `gemini-3.8-flash` | `gpt-oss-120b` |
|---|---:|---:|
| `uncorr_050` | `134` | `90` |
| `uncorr_055` | `70` | `39` |
| `rw_pooled` | `46` | `25` |
| `holm_pooled` / `pooled_bonf` / `pooled_guard` | `35` | `23` |
| `e_unif_holm` / `e_unif_bonf` | `28` | `22` |
| `adaptive_split` | `26` | `18` |
| `screen_10` | `33` | `18` |
| `claim_sqrt_ni` | `13` | `15` |
| `claim_sqrt_2sided` | `11` | `13` |
| `claim_ni_only` | `9` | `12` |
| `claim_v262_2sided` | `7` | `10` |

## 3. `v2.7.0` Real-Data Certifiability (`partb_v270_refusals.csv`)

- `gemini-3.8-flash`: `1/372` certifiable (`dreaddit` `0/96`, `gptgc_detect` `0/85`, `shp_matched` `1/95`, `shp_upward_w4` `0/96`).
- `gpt-oss-120b`: `27/344` certifiable (`dreaddit` `0/96`, `gptgc_detect` `0/96`, `shp_matched` `21/96`, `shp_upward_w4` `6/56`).
