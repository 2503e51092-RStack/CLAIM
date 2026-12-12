# RCLAIM + CLAIM Case Studies (#1–#10)

All numbers below are computed deterministically from `claim_core.py`, `profiles/profile_check.py`, `profiles/case_*.json`, and `expected/layer2_*` via `python reproduce_cases.py --simulate`.

## Executive Summary

| # | Use Case & Scenario | Profile Fingerprint | $m$ | $n_{\text{clean}}$ | $k_{\text{crit}}$ | Raw % | Clean % | 1-Sided LCB | OOD % | MDE (1-split / 2-split) | CLAIM Verdict |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | Deception Detection (hotel_deception) | `0e333679df673b2f` | 14 | 124 | 84 | 66.94% | 62.10% | 0.4966 | 61.00% | 71.00% / 72.50% | `REJECTED_CAL_STAT` |
| 2 | Support Distillation (v1 -> v2) | `ebf07e1f40be8776` | 2 | 220 | 136 | 63.64% | 62.73% | 0.5597 | 58.00% | 64.50% / 65.75% | `CONFIRMED_CROSS_DOMAIN` |
| 3 | LLM Judge Markdown/Length Bias | `060a4a247c5b0608` | 1 | 200 | 123 | 64.50% | 63.50% | 0.5753 | 47.50% | 64.25% / 65.50% | `REJECTED_OOD (SHIFT 0.160 > 0.1)` |
| 4 | Prompt Search (Two-Stage m=20->2) | `f08d780a0fcc0094` | 2 | 250 | 154 | 66.00% | 61.60% | 0.5526 | 57.00% | 64.00% / 65.25% | `CONFIRMED_CROSS_DOMAIN` |
| 5 | HypoBench 768-Hypothesis Audit | `2425a4bcc0f031bb` | 14 | 250 | 160 | — | 66.60% (med) | > 0.55 | ≥ 50.0% | 66.50% / 67.75% | `32 strict / 53 selected` |
| 6 | Multi-Turn Clustered Support (D_eff=1.75) | `6e00091773d31710` | 1 | 137 | 86 | 62.77% | 62.04% | 0.5471 | 55.00% | 66.00% / 67.50% | `REJECTED_CAL_STAT` |
| 7 | Legal Clause Review (35% Ties) | `b21c6f9eed8ed893` | 3 | 270 | 167 | 65.56% | 65.56% | 0.5905 | 59.00% | 64.25% / 65.50% | `CONFIRMED_CROSS_DOMAIN` |
| 8 | Hybrid Human/LLM Judge Budget | `1d9a11eff8dee4ad` | 4 | 600 | 358 | 65.17% | 62.17% | 0.5758 | 61.33% | 61.50% / 62.25% | `CONFIRMED_CROSS_DOMAIN` |
| 9 | Enterprise RAG Citation/Copy Leakage | `ddb5f6dc88cf35b6` | 2 | 242 | 149 | 65.70% | 59.50% | 0.5303 | 54.00% | 64.00% / 65.25% | `REJECTED_CAL_STAT` |
| 10 | Code/SQL Boilerplate Confounders | `48d46312bf10e06a` | 3 | 220 | 138 | 66.36% | 58.64% | 0.5125 | 52.00% | 65.25% / 66.50% | `REJECTED_CAL_STAT` |

## Reproducibility & Consistency Notes

- **1-Split vs. 2-Split RCLAIM Planning:** `mde_1split` and `power_1split` measure clearing `claim_core` on a single held-out split (`test`), whereas `profile_check.py` reports two-split (`cal` + `test`) joint power (`power_one ** 2`) and `mde_2split`.
- **Case #5 (HypoBench 768):** Aggregated from `expected/layer2_{muse,gemini}`: **32 strict** / **53 selected** cross-domain certified hypotheses (selected certified pooled accuracy median **66.60%**, range **64.40%–70.80%**).
- **Case #6 (Clustered Support):** At $n_{\text{eff}} = 137$ ($m = 1$), $k_{\text{crit}} = 86$ (`LCB = 0.5545 >= 0.55`). Using $k_{\text{eff}} = 85/137$ (`62.04%`) yields `LCB = 0.5471 < 0.55` (`REJECTED_CAL_STAT`).
- **OOD Sample Sizing (`#2`, `#4`, `#7`, `#8`):** Representative OOD counts use $n_{\text{ood}} \in \{150, 200, 300\}$ (matching `#8`'s 150-pair human audit spot-check) so `LCB_OOD >= 0.50` holds under Bonferroni $\alpha / m$.

## Reproduce Everything

```bash
python reproduce_cases.py --simulate --reps 5000 --out work/cases_repro --fig work/cases_repro/fig1_case_studies.png --md CASE_STUDIES.md --tex work/cases_repro/case_studies_table.tex
```
