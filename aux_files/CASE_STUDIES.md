# CLAIM Case Studies (#1–#10)

All numbers below are computed deterministically from `claim_core.py`, `profiles/profile_check.py`, `profiles/case_*.json`, and `expected/layer2_*` via `python aux_files/reproduce_cases.py --simulate`.

> **Evidence Scope:** Cases **#2–#4 and #6–#10** are **Synthetic Scenarios** whose win vectors are generated from the stated `(n, k_clean, k_ood)` counts to demonstrate gate behaviour; they are not empirical measurements. Case **#5** computes yields directly from shipped `expected/layer2_*` CSVs; Case **#1** replays archived `hotel_deception` summary counts.

## Executive Summary

| # | Use Case & Scenario | Evidence Basis | Profile Fingerprint | $m$ | $n_{\text{clean}}$ | $k_{\text{crit}}$ | Raw % | Clean % | 1-Sided LCB | OOD % | MDE (1-split / 2-split) | CLAIM Verdict |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | Deception Detection (hotel_deception) | Empirical Dataset | `0e333679df673b2f` | 14 | 124 | 84 | 66.94% | 62.10% | 0.4966 | 61.00% | 71.00% / 72.50% | `REJECTED_CAL_STAT` |
| 2 | Support Distillation (v1 -> v2) | Synthetic Scenario | `ebf07e1f40be8776` | 2 | 220 | 136 | 63.64% | 62.73% | 0.5597 | 58.00% | 64.50% / 65.75% | `CONFIRMED_CROSS_DOMAIN` |
| 3 | LLM Judge Markdown/Length Bias | Synthetic Scenario | `060a4a247c5b0608` | 1 | 200 | 123 | 64.50% | 63.50% | 0.5753 | 47.50% | 64.25% / 65.50% | `REJECTED_OOD (SHIFT 0.160 > 0.1)` |
| 4 | Prompt Search (Two-Stage m=20->2) | Synthetic Scenario | `f08d780a0fcc0094` | 2 | 250 | 154 | 66.00% | 61.60% | 0.5526 | 57.00% | 64.00% / 65.25% | `CONFIRMED_CROSS_DOMAIN` |
| 5 | HypoBench 768-Hypothesis Audit | Empirical Dataset | `2425a4bcc0f031bb` | 14 | 250 | 160 | — | 66.60% (med) | > 0.55 | ≥ 50.0% | 66.50% / 67.75% | `AUDIT: 32 strict / 53 selected` |
| 6 | Multi-Turn Clustered Support (D_eff=1.75) | Synthetic Scenario | `6e00091773d31710` | 1 | 137 | 86 | 62.77% | 62.04% | 0.5471 | 55.00% | 66.00% / 67.50% | `REJECTED_CAL_STAT` |
| 7 | Legal Clause Review (35% Ties) | Synthetic Scenario | `b21c6f9eed8ed893` | 3 | 270 | 167 | 65.56% | 65.56% | 0.5905 | 59.00% | 64.25% / 65.50% | `CONFIRMED_CROSS_DOMAIN` |
| 8 | Hybrid Human/LLM Judge Budget | Synthetic Scenario | `1d9a11eff8dee4ad` | 4 | 600 | 358 | 65.17% | 62.17% | 0.5758 | 61.33% | 61.50% / 62.25% | `CONFIRMED_CROSS_DOMAIN` |
| 9 | Enterprise RAG Citation/Copy Leakage | Synthetic Scenario | `ddb5f6dc88cf35b6` | 2 | 242 | 149 | 65.70% | 59.50% | 0.5303 | 54.00% | 64.00% / 65.25% | `REJECTED_CAL_STAT` |
| 10 | Code/SQL Boilerplate Confounders | Synthetic Scenario | `48d46312bf10e06a` | 3 | 220 | 138 | 66.36% | 58.64% | 0.5125 | 52.00% | 65.25% / 66.50% | `REJECTED_CAL_STAT` |

> *Table Note:* Cases **#2–#4 and #6–#10** are synthetic scenarios: binary win vectors are generated from the stated $(n, k_{\text{clean}}, k_{\text{ood}})$ counts in `CASE_AUDIT_INPUTS` to demonstrate gate behavior under specific conditions, not empirical measurements. Case **#5** aggregates shipped `expected/layer2_*` outputs (reported as an `AUDIT` yield summary rather than a single-hypothesis verdict); Case **#1** replays archived `hotel_deception` summary counts.

## Case-by-Case Descriptions

- **Case #1 — Deception Detection (hotel_deception)** *([Empirical Dataset], fingerprint `0e333679df673b2f`, verdict `REJECTED_CAL_STAT`):* Replays archived hotel_deception summary counts across 14 deception cues; multiplicity (m=14, alpha_adj=0.00357) and text-length sanitization drop clean win rate to 62.10% (LCB=0.4966 < 0.55).
- **Case #2 — Support Distillation (v1 -> v2)** *([Synthetic Scenario], fingerprint `ebf07e1f40be8776`, verdict `CONFIRMED_CROSS_DOMAIN`):* Synthetic distillation scenario illustrating token-length parity and a shifted billing-escalation OOD holdout (LCB=0.5597, OOD=58.00%).
- **Case #3 — LLM Judge Markdown/Length Bias** *([Synthetic Scenario], fingerprint `060a4a247c5b0608`, verdict `REJECTED_OOD (SHIFT 0.160 > 0.1)`):* Synthetic formatting-confounder scenario: 63.50% in-domain clean win rate (LCB=0.5753) collapses to 47.50% (<50% NI floor, shift=0.160 > 0.10) on plain-text OOD.
- **Case #4 — Prompt Search (Two-Stage m=20->2)** *([Synthetic Scenario], fingerprint `f08d780a0fcc0094`, verdict `CONFIRMED_CROSS_DOMAIN`):* Synthetic two-split selection scenario: 20 candidate prompts screened on validation, locking only the top m=2 survivors for independent test & OOD confirmation (LCB=0.5526).
- **Case #5 — HypoBench 768-Hypothesis Audit** *([Empirical Dataset], fingerprint `2425a4bcc0f031bb`, verdict `AUDIT: 32 strict / 53 selected`):* Empirical audit of 768 executable LLM hypotheses (Muse & Gemini in expected/layer2_*); sandbox AST execution + Bonferroni gating certify 32 strict / 53 selected.
- **Case #6 — Multi-Turn Clustered Support (D_eff=1.75)** *([Synthetic Scenario], fingerprint `6e00091773d31710`, verdict `REJECTED_CAL_STAT`):* Synthetic clustered-session scenario (4 turns/chat, ICC=0.25): nominal N=240 deflates via D_eff=1.75 to n_eff=137, raising k_crit to 86 so 85/137 (LCB=0.5471) fails.
- **Case #7 — Legal Clause Review (35% Ties)** *([Synthetic Scenario], fingerprint `b21c6f9eed8ed893`, verdict `CONFIRMED_CROSS_DOMAIN`):* Synthetic high-tie legal adjudication scenario (35% ties) illustrating why dropping ties (tie_rule='drop', n_clean=270, LCB=0.5905) preserves power vs. coin-flipping ties.
- **Case #8 — Hybrid Human/LLM Judge Budget** *([Synthetic Scenario], fingerprint `1d9a11eff8dee4ad`, verdict `CONFIRMED_CROSS_DOMAIN`):* Synthetic proxy-judge deployment scenario pairing n=600 LLM proxy evaluations with 200 human gold-audit items and a 150-item OOD spot-check (LCB=0.5758).
- **Case #9 — Enterprise RAG Citation/Copy Leakage** *([Synthetic Scenario], fingerprint `ddb5f6dc88cf35b6`, verdict `REJECTED_CAL_STAT`):* Synthetic RAG leakage scenario where tic/verbatim-copy filtering strips inflated raw wins (65.70% -> 59.50% clean, LCB=0.5303 < 0.55) to block memorized regurgitation.
- **Case #10 — Code/SQL Boilerplate Confounders** *([Synthetic Scenario], fingerprint `48d46312bf10e06a`, verdict `REJECTED_CAL_STAT`):* Synthetic non-text Code/SQL scenario requiring domain ablations (ablations_for_changed_gates); AST-comment verbosity sanitization reduces 66.36% raw to 58.64% clean (LCB=0.5125).

## Reproducibility & Consistency Notes

- **Empirical vs. Synthetic Distinction:** Case `#5` (`HypoBench 768` via `expected/layer2_{muse,gemini}`) recomputes yields directly from shipped empirical CSVs and `#1` replays archived `hotel_deception` summary counts; `#2–#4, #6–#10` are synthetic scenarios demonstrating OOD shift, cluster deflation, tie handling, judge calibration, copy filtering, and non-text AST ablations.
- **1-Split vs. 2-Split Power Planning:** `mde_1split` and `power_1split` measure clearing `claim_core` on a single held-out split (`test`), whereas `profile_check.py` reports two-split (`cal` + `test`) joint power (`power_one ** 2`) and `mde_2split`.
- **Case #5 (HypoBench 768):** Aggregated from `expected/layer2_{muse,gemini}`: **32 strict** / **53 selected** cross-domain certified hypotheses (selected certified pooled accuracy median **66.60%**, range **64.40%–70.80%**).
- **Case #6 (Clustered Support):** At $n_{\text{eff}} = 137$ ($m = 1$), $k_{\text{crit}} = 86$ (`LCB = 0.5545 >= 0.55`). Using $k_{\text{eff}} = 85/137$ (`62.04%`) yields `LCB = 0.5471 < 0.55` (`REJECTED_CAL_STAT`).
- **OOD Sample Sizing (`#2`, `#4`, `#7`, `#8`):** Representative OOD counts use $n_{\text{ood}} \in \{150, 200, 300\}$ (matching `#8`'s 150-pair human audit spot-check) so `LCB_OOD >= 0.50` holds under Bonferroni $\alpha / m$.

## Reproduce Everything

```bash
python aux_files/reproduce_cases.py --simulate --reps 5000 --out aux_files/case_studies --fig aux_files/case_studies/fig1_case_studies.png --md aux_files/CASE_STUDIES.md --tex aux_files/case_studies/case_studies_table.tex --pdf aux_files/case_studies/CASE_STUDIES.pdf
```
