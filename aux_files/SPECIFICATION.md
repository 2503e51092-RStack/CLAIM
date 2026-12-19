# Frozen Gate Specification, Error Control & Stability (`v2.6.2 (bug-fix-only)`)

[← Back to README](../README.md)

## Error Control and Power

![Error control and cross-domain power](https://raw.githubusercontent.com/2503e51092-RStack/CLAIM/main/aux_files/docs/fig_error_vs_power.png)

Simulation results from [`expected/sims/tables/A_error_control.csv`](../expected/sims/tables/A_error_control.csv) and [`expected/sims/tables/B_power.csv`](../expected/sims/tables/B_power.csv) ($N = 250$ pairs per split). Family-wise false-claim rate stays at or below $\alpha = 0.05$ on the calibration split and drops below $0.003$ across the full `Cal + Test + OOD` stack, while cross-domain power rises with true win rate $p_{\text{true}}$ and falls as family size $m$ grows.

---

## What the Frozen Gate Enforces (`v2.6.1`)

| Gate Component | Frozen Rule (`claim_core.py`) | Failure Mode Blocked |
|---|---|---|
| **Composite Null & FWER** | Exact binomial test & Clopper-Pearson LCB &ge; 0.55 at &alpha; / m (`0.05 / m`), `n_clean >= 50` on both `cal` and `test` | False discoveries from $p_0 = 0.50$ jitter, small-$n$ noise, and multi-prompt fishing |
| **Confounder Hygiene** | Train-fitted `[1%, 99%]` Winsorization + ridge-regularized (`1.0`) linear length residualization (`TextLengthSanitizer`) | Verbosity / response-length shortcuts inflated by LLM judges |
| **Label-Free Leakage Guard** | `TextPromptShortcutDetector` + selection-bias guard (`sel_gap <= 0.05`, no `acc_raw < thr <= acc_clean` straddle) | Prompt-tic / boilerplate artifacts and post-filter cherry-picking |
| **Single-Shot Split Ledger** | `ValidationLedger` hashes `cal`, `test`, `train`, and `ood` IDs to block replay, subset reuse, and role rotation | Adaptive holdout peeking and split-fishing |
| **OOD Non-Inferiority** | `LCB_OOD >= 0.50` (`OOD_NI_MARGIN = 0.05`) and `&#124;acc_cal_clean - acc_ood_clean&#124; <= 0.10` (`require_ood=False` allowed for `IN_DOMAIN_ONLY`) | Domain-brittle heuristics that collapse under distribution shift |

For custom designs (different thresholds, clustered turns, high ties, proxy judges, or non-text domains), see [`profiles/CLIENT_PROFILE_GUIDE.md`](../profiles/CLIENT_PROFILE_GUIDE.md) for the Tier 0–3 validation protocol.

---

## Stability & Scope

| Tier | Contents | Stability Guarantee |
|---|---|---|
| **Frozen Core (`v2.6.1`)** | [`src/claim_core.py`](../src/claim_core.py), [`src/claim_fast.py`](../src/claim_fast.py) | **Semantically frozen** (SHA-256 locked in [`FREEZE.md`](FREEZE.md); verify with `claim-gate verify`). Safe to depend on directly. |
| **Paper Reproduction Archive** | [`aux_files/reproduce.sh`](reproduce.sh), [`sims/`](../sims/), [`llm_pack/`](../llm_pack/), [`responses/`](../responses/), [`expected/`](../expected/), [`tests/`](../tests/) | **Verified artifact** — matches all 29 tables in `expected/` (`1e-6` tolerance) and passes unit/equivalence tests. |
| **Practitioner Extensions** | [`profiles/`](../profiles/), [`aux_files/case_studies/`](case_studies/), [`src/claim_cli.py`](../src/claim_cli.py), [`aux_files/notebooks/CLAIM_Lite.ipynb`](notebooks/CLAIM_Lite.ipynb), [`aux_files/docs/`](docs/) | **Downstream tooling** — planning, CLI, interactive UI, and case-study portfolio built on top of the frozen core without altering it. |
