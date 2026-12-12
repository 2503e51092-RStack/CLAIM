# Changelog
## 2.6.1 (2026-12-12)
- Integrated reviewer patches R1 (small n is not reported as leakage), R2 (leakage needs acc_raw - acc_clean > 0.05), R4 (ledger token safe for NumPy ood_ids) into `claim_core.py`. No change to the statistical gate, sanitizer, tic detector or constants.
- Added `claim_fast.py` (vectorised decision rule, tested equal to the core), 13 core tests, golden verdict cases.
- Added the reproduction pipeline (`reproduce.sh`, pinned `requirements.txt`, `expected/` tables), the simulation study (A to I), the known-truth validation, and the LLM-hypothesis audit scripts.
- Added `profiles/` (client profile template, planner and validator, guide) and `sims/extension_screen.py` (post-hoc two-stage designs); 5 further tests.
- v2.6 (notebook cell 0) outputs are reproduced exactly by v2.6.1.
