# Changelog

## 2.6.2 (2026-12-19) — Bug-fix-only release
- **Kept fixes:** `cross_domain_confirmed` is always `False` when no OOD split is evaluated (even with `require_ood=False`); explicit `ValidationLedger` required with `save()`/`load()` persistence; `family_size` and gate metadata recorded per row; stricter input validation; protected ID/label columns in `TextLengthSanitizer`.
- **Pinned v2.6.1 behaviors (unchanged):** selection-guard straddle clause, OOD leakage threshold at `thr`, two-sided OOD `"SHIFT"` check, tic detector pattern (no en-dash false positives), output rounding, and unrounded LCB decision rule.
- **Verification:** `47 passed, 2 deselected` (including 11 pin tests in `tests/test_v262_bugfix.py` and `test_fast_equals_core.py`).
- **Docs/metadata:** aligned package, citation, spec, quickstart, reproducibility and profile version labels to `2.6.2`; historical public-audit results remain explicitly labelled as post-hoc `v2.6.1`.

## 2.6.1 (2026-12-12)
- Integrated reviewer patches R1 (small n is not reported as leakage), R2 (leakage needs acc_raw - acc_clean > 0.05), R4 (ledger token safe for NumPy ood_ids) into `claim_core.py`. No change to the statistical gate, sanitizer, tic detector or constants.
- Added `claim_fast.py` (vectorised decision rule, tested equal to the core), 13 core tests, golden verdict cases.
- Added the reproduction pipeline (`reproduce.sh`, pinned `requirements.txt`, `expected/` tables), the simulation study (A to I), the known-truth validation, and the LLM-hypothesis audit scripts.
- Added `profiles/` (client profile template, planner and validator, guide) and `sims/extension_screen.py` (post-hoc two-stage designs); 5 further tests.
- v2.6 (notebook cell 0) outputs are reproduced exactly by v2.6.1.
