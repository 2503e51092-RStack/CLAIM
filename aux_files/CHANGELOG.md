# Changelog

> **Warning (all v2.6.x): length adjustment.** `TextLengthSanitizer`, used by `claim-gate audit --score-col`, removes slope x (length difference - training mean), not slope x length difference. If one side is systematically longer, part or all of that length advantage survives and can be certified. Do not rely on length-adjusted verdicts from v2.6.x unless the training mean length difference is close to zero; recheck earlier results. A fix is planned as v2.7.0.

## 2.6.2.post2 (2026-12-23) - TMLR 2027 alignment & docstring header fix

- **Docstring fix:** Updated line 2 of `src/claim_fast.py` from `v2.6.1` to `v2.6.2` (no code or statistical rule changed; SHA-256 updated to `ebe2a67ef6e0d33ab8365763df3e87673bb8e9983f056d7286ac8cbbc616c8b4` in `src/claim_cli.py` and `aux_files/FREEZE.md`). `src/claim_core.py` (`c630e0b9...`) remains byte-identical.
- **UltraFeedback audit correction:** Previously mislabeled as pre-registered (`public_audit/ultrafeedback_prereg.json` in `e8b6259`); corrected to `post-hoc` (`public_audit/ultrafeedback_config.json`) in `9cd06ac`, pinned to dataset revision `770076f077c4c5e298498fa32f804857f46d5134` and explicit filename `data/train-00000-of-00001.parquet`.

## 2.6.2.post1 (2026-12-19) - Documentation-only post-release

- **Scope:** metadata cleanup on top of `v2.6.2`. No code, statistical rule, test or result changed. The `v2.6.2` tag stays at the archived commit; this entry tracks the docs-only follow-up on `main`.
- **Changes:** aligned package, citation, specification, quickstart, reproducibility, profile and notebook labels to `2.6.2`; marked the public leaderboard audit as a post-hoc `v2.6.1` cut; recorded the alignment in this changelog.
- **Frozen files unchanged:** `src/claim_core.py` (SHA-256 `c630e0b948ba47a310edd088229f85805b3b4ee7ab7c7000d140cc136d914c28`) and `src/claim_fast.py` (SHA-256 `e104800b6ea704ce03e325a5b25015512c32626942cac11a867558d3428ffde4`) are byte-identical to the archived `v2.6.2`. `claim-gate verify` passes.
- **Verification:** `37 passed`.
- **Citation:** cite `v2.6.2` for the method; `2.6.2.post1` identifies this documentation-only release. Both commits carry the same frozen-file hashes, so either archive supports the same scientific claim.

## 2.6.2 (2026-12-19) — Bug-fix-only release
- **Kept fixes:** `cross_domain_confirmed` is always `False` when no OOD split is evaluated (even with `require_ood=False`); explicit `ValidationLedger` required with `save()`/`load()` persistence; `family_size` and gate metadata recorded per row; stricter input validation; protected ID/label columns in `TextLengthSanitizer`.
- **Pinned v2.6.1 behaviors (unchanged):** selection-guard straddle clause, OOD leakage threshold at `thr`, two-sided OOD `"SHIFT"` check, tic detector pattern (no en-dash false positives), output rounding, and unrounded LCB decision rule.
- **Verification:** `47 passed, 2 deselected` (including 11 pin tests in `tests/test_v262_bugfix.py` and `test_fast_equals_core.py`).

## 2.6.1 (2026-12-12)
- Integrated reviewer patches R1 (small n is not reported as leakage), R2 (leakage needs acc_raw - acc_clean > 0.05), R4 (ledger token safe for NumPy ood_ids) into `claim_core.py`. No change to the statistical gate, sanitizer, tic detector or constants.
- Added `claim_fast.py` (vectorised decision rule, tested equal to the core), 13 core tests, golden verdict cases.
- Added the reproduction pipeline (`reproduce.sh`, pinned `requirements.txt`, `expected/` tables), the simulation study (A to I), the known-truth validation, and the LLM-hypothesis audit scripts.
- Added `profiles/` (client profile template, planner and validator, guide) and `sims/extension_screen.py` (post-hoc two-stage designs); 5 further tests.
- v2.6 (notebook cell 0) outputs are reproduced exactly by v2.6.1.
