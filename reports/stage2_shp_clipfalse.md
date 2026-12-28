# Stage 2 Addendum: SHP Benchmark with `clip=False`

- **Date:** 2026-12-24
- **Repo / Branch / Commit:** `g:\CLAIM-v2-paper`, branch `v2-paper`, base commit `1482f4e`
- **Wrapper:** `sims/run_shp_clipfalse.py` (imports untouched `sims/parta_ref/v2_shp_benchmark.py` and forces `clip=False` on every `TextLengthSanitizer.transform` call: `18` calls forced, runtime `26.4s`).
- **Output folder:** `work/stage2_repro/v2_shp_clipfalse/` (kept separate from `work/stage2_repro/v2_shp/`).

## CSV Comparison (`clip=True` vs `clip=False`)

All three CSVs are **byte-identical**:

| File | `clip=True` SHA-256 | `clip=False` SHA-256 | Diff Rows |
|---|---|---|---:|
| `shp_rule_summary.csv` | `e6ab654b914cb28046ae4233c06d0902e517e9b2ff7eb770796764e7366f19c3` | `e6ab654b914cb28046ae4233c06d0902e517e9b2ff7eb770796764e7366f19c3` | `0` |
| `shp_item_churn.csv` | `335c7b7d5ef993eea47f97d34a0a3569a3116ed812ad302f89b00e76abeee8ba` | `335c7b7d5ef993eea47f97d34a0a3569a3116ed812ad302f89b00e76abeee8ba` | `0` |
| `shp_feature_details.csv` | `9b7e150711b3b299f7480f143cd18de847a55c04f732ab30cdd247f5def92c36` | `9b7e150711b3b299f7480f143cd18de847a55c04f732ab30cdd247f5def92c36` | `0` |

## Item-Level Residual Sign Flips (`clip=True` vs `clip=False`, 19 sanitized features)

Clipping *did* change individual residual values and flipped `29` residual signs total across all 6 split/role matrices (`0.0108%` of `14,183 x 19 = 269,477` cells), with **zero** impact on any rule's certified count or feature set:

| Split | Role | Rows (`n`) | Clipped Cells | Sign Flips |
|---|---|---:|---:|---:|
| `matched_transfer` | `id_test` | `5,201` | `1,851` | `6` |
| `matched_transfer` | `ood_test` | `1,654` | `1,274` | `10` |
| `upward_w4_shift` | `id_test` | `2,638` | `1,033` | `6` |
| `upward_w4_shift` | `ood_test` | `1,987` | `693` | `3` |
| `near_boundary` | `id_test` | `2,131` | `650` | `3` |
| `near_boundary` | `ood_test` | `572` | `205` | `1` |
