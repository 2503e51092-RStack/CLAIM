# CLAIM v2.6.1: release and reproduction package

[![Tests](https://github.com/2503e51092-RStack/CLAIM/actions/workflows/tests.yml/badge.svg)](https://github.com/2503e51092-RStack/CLAIM/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25120855.svg)](https://doi.org/10.5281/zenodo.25120855)

A pre-registered gate for pairwise win-rate claims (exact binomial gate with Bonferroni correction against a 0.55 margin, train-fitted confounder residualisation, label-free leakage filtering, single-shot split ledger, and OOD non-inferiority). The repository includes the frozen core (`claim_core.py`), the simulation study, the known-truth validation on HypoBench admission data, and the audit of 768 LLM-generated hypotheses.

## Install and quick example

Install the package locally via `pyproject.toml` (`claim-gate`), or install the exact pinned environment in `requirements.txt` for bit-for-bit reproduction:

```bash
pip install .
```

Run the frozen gate on calibration, test, and optional OOD win vectors:

```python
import numpy as np
from claim_core import ValidationLedger, evaluate_hypotheses

rng = np.random.default_rng(7)
n = 250
cal_wins = {"h1": (rng.random(n) < 0.72).astype(int)}
test_wins = {"h1": (rng.random(n) < 0.70).astype(int)}
ood_wins = {"h1": (rng.random(n) < 0.68).astype(int)}

res = evaluate_hypotheses(
    cal_wins=cal_wins,
    test_wins=test_wins,
    cal_ids=[f"c{i}" for i in range(n)],
    test_ids=[f"t{i}" for i in range(n)],
    ood_wins=ood_wins,
    ood_ids=[f"o{i}" for i in range(n)],
    ledger=ValidationLedger(),
    require_ood=True,
)
print(res[["hypothesis", "acc_cal_clean", "lcb_bonf_test", "scope_status"]].to_string(index=False))
```

## Error control and power

![Error control and cross-domain power](docs/fig_error_vs_power.png)

Simulation results from `expected/sims/tables/A_error_control.csv` and `expected/sims/tables/B_power.csv` ($N = 250$ pairs per split). Family-wise false-claim rate stays at or below $\alpha = 0.05$ on the calibration split and drops below $0.003$ across the full `Cal + Test + OOD` stack, while cross-domain power rises with true win rate $p_{\text{true}}$ and falls as family size $m$ grows.

## Validation scope

Empirical validation in CLAIM covers pairwise text tasks and executable text-feature hypotheses (`hotel_deception` summary counts and the 768-hypothesis HypoBench audit; Tier 0). In `case_studies/`, Cases `#2`–`#4` and `#6`–`#10` (including RAG copy leakage, Code/SQL confounders, clustered support sessions, legal ties, and hybrid judge budgets) are synthetic demonstrations (Tier 2/3) built to show gate behaviour and require domain-specific ablations before production use (see `profiles/CLIENT_PROFILE_GUIDE.md`).

## Reproduce everything

```bash
pip install -r requirements.txt          # pinned versions, Python 3.12
bash reproduce.sh                        # about 15 minutes on one CPU; needs git and github.com for the pinned data
```

Note: `layer2` uses Python's POSIX `resource` module (`sims/sandbox_run.py`) to sandbox LLM-generated code and requires Linux, macOS, or WSL.

Steps (also runnable one at a time: `bash reproduce.sh <step>`): `data` (HypoBench datasets pinned at commit `7e4bbc341ee90b7efaa607f67a81543cd68cdf2e`), `tests` (18 tests: 13 for the frozen core, 5 for the client-profile planner), `prompts` (regenerates the 48 prompts and checks they are byte-identical), `sims` (experiments A to I), `layer1` (known-truth validation), `layer2` (scores the 768 saved hypotheses in a restricted process and runs the audit, plus the tic-filter-off sensitivity run), `mech` (mechanism clustering), `extras` (recomputes every number quoted in the paper that is not in a main table), `check` (compares all 29 output tables with `expected/`, numeric tolerance `1e-6`).

## What is and is not reproducible bit for bit

- Reproducible: everything downstream of the saved model outputs (`responses/`), with fixed seeds. A fresh run in a new directory matched the earlier frozen outputs in all 29 tables.
- Not reproducible by rerunning: the LLM calls themselves. `responses/` holds the exact outputs of Meta AI Muse Spark 1.3 (temperature not recorded; chat interface) and gemini-3.5-flash (temperature 1.0). Regenerating hypotheses gives different text.
- Environment: results were produced with `numpy 2.5.4`, `scipy 1.18.1`, `pandas 3.0.6`, `matplotlib 3.11.2`. Other versions should match within the check tolerance but are untested.

## Layout

- `claim_core.py` the frozen core (v2.6.1; SHA-256 and changelog in `FREEZE.md`); `claim_fast.py` vectorised copy of the decision rule used for simulation (tested equal to the core); `tests/`.
- `sims/` experiment scripts; `llm_pack/` prompts, pre-registration (`PREREGISTRATION.md`), assembly and API helper scripts; `responses/` saved model outputs.
- `claims_register.md`, `prereg_scorecard.md`, `references.bib`, `pyproject.toml`.

## Running it for a client

`profiles/` holds a client profile template, a planner and validator (`profile_check.py`: constants, power plan, error-control simulation, fingerprint) and a guide with validation tiers and a report outline. These are additions; the frozen core is unchanged.

`case_studies/` holds 10 scenarios (`CASE_STUDIES.pdf`, `CASE_STUDIES.md`, `case_studies_table.tex`, `fig1_case_studies.png`, `cases_summary.csv`, `cases_summary.json`): 2 empirical cases (`hotel_deception` archived summary counts and the HypoBench 768-hypothesis audit aggregated from `expected/layer2_*`) and 8 synthetic scenarios demonstrating the gate under specific `(n, k, OOD)` conditions. Regenerate with `python reproduce_cases.py --simulate`.

## Interactive Demo & Practitioner Brief

- Launch Interactive UI (Zero Setup): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/2503e51092-RStack/CLAIM/blob/main/notebooks/CLAIM_Lite.ipynb)
- Practitioner & Client Brief (PDF): [Download `claim_practitioner_takeaway.pdf`](docs/claim_practitioner_takeaway.pdf)

## Cite

See `CITATION.cff` or cite the archived release directly:

```bibtex
@software{pasha_shaik_2026_claim,
  author       = {Pasha, Mohammad and Shaik, Mohammed Ali},
  title        = {{CLAIM v2.6.1: a pre-registered gate for defensible pairwise win-rate claims}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {2.6.1},
  doi          = {10.5281/zenodo.25120855},
  url          = {https://doi.org/10.5281/zenodo.25120855}
}
```

## Notes

- `hb_loader.py` reads HypoBench files by file name and never opens the `.pkl` files shipped with the data.
- Licences: code is licensed under the MIT License (`LICENSE`); documentation, tables, and the upstream MIT notice for the training excerpts in `llm_pack/` are detailed in `LICENSES.md`.
