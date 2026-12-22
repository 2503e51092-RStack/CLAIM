# CLAIM v2.6.2 freeze record (bug-fix-only)

Date: 2026-12-19. Status: frozen candidate for Target TMLR Jan 2027 submission.
Supersedes v2.6.1 (`2fc2fc1f249f...`) with bug fixes and validation hardening only;
no change to the statistical gate, sanitizer residualisation, tic detector pattern,
selection/leakage guards, two-sided OOD rule, output rounding, or constants.

## What is frozen
| file | sha256 |
|---|---|
| claim_core.py | `c630e0b948ba47a310edd088229f85805b3b4ee7ab7c7000d140cc136d914c28` |
| claim_fast.py | `e104800b6ea704ce03e325a5b25015512c32626942cac11a867558d3428ffde4` |

> **Docstring Erratum (`claim_core.py` lines 17–20):** To preserve the frozen `v2.6.2` SHA-256 above, the module header docstring in `src/claim_core.py` was left unmodified. Its summary notes ("see `FIXES.md`", "selection guard uses the same gap margin in both directions", "OOD shift is one-sided drop") are stale: `FIXES.md` was folded into `FREEZE.md`/`CHANGELOG.md`, `sel_blocked` retains the zero-margin straddle clause (`acc_raw < thr <= acc_clean`), and `ood_shift_abs` remains two-sided (`abs(acc_cal_c - acc_ood_c)`), as pinned in `tests/test_v262_bugfix.py` (`test_P1`, `test_P3`).

---

# CLAIM v2.6.1 freeze record

Date: 2026-12-05. Status: frozen for the paper. Do not edit `claim_core.py`; any change is a new version.

## What is frozen
| file | sha256 |
|---|---|
| claim_core.py | `2fc2fc1f249ffc5f2117320b954bede8ed9b7fa7d777a5e28f97aedfabc6b668` |
| claim_fast.py (vectorised copy of the decision rule, used for large simulations) | `70b1d15d456d13e79af0b508c14bc69f03d878508c53633fdb56534038606a5b` |

Constants: threshold 0.55 (H0: p <= 0.55), alpha 0.05, minimum clean pairs 50, ridge alpha 1.0,
selection-gap limit 0.05, OOD shift limit 0.10, OOD non-inferiority margin 0.05 (lower bound >= 0.50).

## Provenance
`CLAIM.ipynb` is a working history, not one file. It has four code cells:
1. cell 0: "CLAIM v2.6 (Frozen Text-Only Core)", the version all results so far were produced with;
2. cell 1: an older, different implementation (selection-gap constant 0.02, `build_critical_k_table`, `run_wired_text_benchmarks`). **Superseded; do not use.**
3. cell 2: reviewer patches R1, R2, R4 applied at run time;
4. cell 3: an independent cross-verification of the patched version.

v2.6.1 = cell 0 with the cell-2 patches integrated into the source (no monkey-patching):
- R1: fewer than 50 clean pairs is no longer reported as leakage (label only).
- R2: leakage needs a real drop, `acc_raw - acc_clean > 0.05`, not binomial jitter around the threshold.
- R4: the ledger token no longer fails when `ood_ids` is a NumPy array (a truth-value bug in v2.6).
The statistical gate, sanitizer, tic detector and constants are unchanged.
Integrated module vs the notebook's patched runtime: 1,200 random configurations, 0 differences.

## Decision on adaptive test alpha
Not part of the frozen core. The paper's pre-registered analyses use alpha/m on both splits, so changing the primary
procedure after seeing results would undermine the pre-registration. It ships as a clearly labelled extension
(`claim_fast.decide_adaptive`, cal survivors confirmed on test at alpha/|S|), reported as a post-hoc secondary analysis.
Tests: error control and power gain on 20,000 simulated families (`tests/test_extension.py`).

## Verification
- `python -m pytest tests` : 13 tests pass (frozen constants; LCB >= threshold iff exact p <= alpha/m; size never above alpha/m;
  ledger blocks re-split, role rotation and subset reuse; R1, R2, R4 behaviour; 40 golden verdict cases; confirmed,
  in-domain-only and OOD-rejected paths; sanitizer determinism; tic detector; fast rule equals core on 400 random cases).
- Rerun on v2.6.1 of every result table (simulations A to I, Layer 1, Layer 2 for both models): **all identical to the v2.6 outputs**.
  The patches only affect labels and edge cases that already fail the statistical gate.

Result-table fingerprints (sha256 prefix over sorted CSV contents):
- `results_v261/tables`: `0b10bf5463141d6d`
- `layer1_out_v261`: `0e2ba1be2e5a0eef`
- `layer2_out_v261`: `5b2bf6c64590412a`
- `layer2_out_gemini_v261`: `2531a2c35c894707`

## Known issues, deliberately not changed
1. The selection-bias guard still has the straddle clause `acc_raw < thr <= acc_clean` without a jitter margin
   (golden cases include a rejection at gap 0.007). This is asymmetric with R2. Fixing it would change verdicts; log it as v2.7 work.
2. The prompt-tic filter flags 8 to 15% of rows of human-written text (ellipses, em dashes, exclamation marks).
   It targets LLM prompt tics. For human-text tasks run it as a sensitivity analysis or replace it. Filter-off rerun of the Layer 2 audit
   (Muse): strict 24 -> 21 certified, selected 28 -> 32.
3. Binary wins only: no effect sizes. Independence of pairs is assumed (see simulation F for the clustered correction).
4. Licence: MIT for code (`LICENSE`); CC BY 4.0 for documentation and tables (`LICENSES.md`).
