# CLAIM — Pre-Registered Statistical Gate for LLM & Prompt Claims

[![PyPI version](https://img.shields.io/pypi/v/rstack-claim.svg)](https://pypi.org/project/rstack-claim/)
[![Tests](https://github.com/2503e51092-RStack/CLAIM/actions/workflows/tests.yml/badge.svg)](https://github.com/2503e51092-RStack/CLAIM/actions/workflows/tests.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25120855-blue)](https://doi.org/10.5281/zenodo.25120855)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/2503e51092-RStack/CLAIM/blob/main/notebooks/CLAIM_Lite.ipynb)
[![License: MIT / CC BY 4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-blue.svg)](aux_files/LICENSES.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Halo Science](https://img.shields.io/badge/Halo%20Science-Mohammad%20Pasha-0ea5e9?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmZmZmIiBzdHJva2Utd2lkdGg9IjIuMyI%2BPGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iOSIvPjxjaXJjbGUgY3g9IjEyIiBjeT0iMTIiIHI9IjMuNSIgZmlsbD0iI2ZmZmZmZiIvPjwvc3ZnPg%3D%3D)](https://www.halo.science/profile/mohammad-pasha--18453)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Mohammad%20Pasha-0A66C2?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZmZmZiI%2BPHBhdGggZD0iTTE5IDNhMiAyIDAgMCAxIDIgMnYxNGEyIDIgMCAwIDEtMiAySDVhMiAyIDAgMCAxLTItMlY1YTIgMiAwIDAgMSAyLTJoMTRtLS41IDE1LjV2LTUuM2EzLjI2IDMuMjYgMCAwIDAtMy4yNi0zLjI2Yy0uODUgMC0xLjg0LjUyLTIuMjggMS4zdi0xLjExaC0yLjc5djguMzdoMi43OXYtNC45M2MwLS43Ny42Mi0xLjQgMS4zOS0xLjRhMS40IDEuNCAwIDAgMSAxLjQgMS40djQuOTNoMi43NU02Ljg4IDguNTZhMS42OCAxLjY4IDAgMCAwIDEuNjgtMS42OGMwLS45My0uNzUtMS42OS0xLjY4LTEuNjlhMS42OSAxLjY5IDAgMCAwLTEuNjkgMS42OWMwIC45My43NiAxLjY4IDEuNjkgMS42OG0xLjM5IDkuOTR2LTguMzdINS41djguMzdoMi43N3oiLz48L3N2Zz4%3D)](https://www.linkedin.com/in/mohammad-pasha-603765275/)
[![Google Scholar](https://img.shields.io/badge/Google%20Scholar-C7X__X3wAAAAJ-4285F4?logo=googlescholar&logoColor=white)](https://scholar.google.com/citations?user=C7X_X3wAAAAJ&hl=en)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--0596--1682-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0002-0596-1682)
[![GitHub](https://img.shields.io/badge/GitHub-2503e51092--RStack-181717?logo=github&logoColor=white)](https://github.com/2503e51092-RStack)
[![Research Site](https://img.shields.io/badge/Research%20Site-pasha--cse2026-10b981?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmZmZmIiBzdHJva2Utd2lkdGg9IjIiPjxjaXJjbGUgY3g9IjEyIiBjeT0iMTIiIHI9IjkiLz48cGF0aCBkPSJNMy42IDloMTYuOE0zLjYgMTVoMTYuOE0xMiAzYTE0IDE0IDAgMCAxIDAgMThNMTIgM2ExNCAxNCAwIDAgMCAwIDE4Ii8%2BPC9zdmc%2B)](https://pasha-cse2026.page.gd/?i=2)

> **Channel:** `Stable (main / v2.6.1)` · [Switch to **Bleeding Edge (`bleeding`)**](https://github.com/2503e51092-RStack/CLAIM/tree/bleeding) · [Daily Experiment Book](#daily-experiment-book-compiled-notebooks)

**Stop shipping noisy A/B wins.** Most pairwise LLM evaluations report raw win rates against `50%`, ignore response-length confounders, reuse holdout splits across prompt iterations, and skip multiple-testing penalties—turning chance or formatting shortcuts into "improvements."

**CLAIM (`v2.6.1`, frozen core)** is a pre-registered statistical gate that certifies a pairwise win-rate claim **only** when a multiplicity-corrected exact Clopper-Pearson lower confidence bound clears a pre-registered margin (`0.55`) across two locked splits (`cal` and `test`), after train-fitted confounder residualization, label-free shortcut/tic filtering, a selection-bias guard, and an out-of-distribution (OOD) non-inferiority check.

> **Key Empirical Result (HypoBench Audit):** Across 768 executable LLM-generated hypotheses (`384` per model), strict-multiplicity CLAIM certified **32** (`24` Muse Spark 1.3 + `8` Gemini 3.5 Flash) and **53** under pre-specified top-3 selection (`28` + `25`)—whereas an uncorrected-against-chance baseline certified `122` and `133` ([`aux_files/claims_register.md`](aux_files/claims_register.md)).

<p align="center">
  <img src="https://raw.githubusercontent.com/2503e51092-RStack/CLAIM/main/case_studies/fig1_case_studies.png" alt="Raw vs. CLAIM Clean Win Rates and 1-Sided Exact Lower Bounds across Cases #1-#10" width="96%">
</p>

> **Validation & Portfolio Scope ([`aux_files/CASE_STUDIES.md`](aux_files/CASE_STUDIES.md) | [`CASE_STUDIES.pdf`](case_studies/CASE_STUDIES.pdf)):** Empirical validation in CLAIM covers pairwise text tasks and executable text-feature hypotheses: Cases **`#1` (`hotel_deception` summary counts)** and **`#5` (HypoBench 768-hypothesis audit from `expected/layer2_*`)** (`[E]`, Tier 0). Cases **`#2–#4` and `#6–#10`** (`[S]`, Tier 2/3) are synthetic gate-behavior scenarios generated from fixed `(n, k, OOD k)` counts to demonstrate multiplicity, OOD collapse, cluster design-effect deflation, tie handling, copy leakage, and non-text AST confounders, and require domain-specific ablations before production use (see [`profiles/CLIENT_PROFILE_GUIDE.md`](profiles/CLIENT_PROFILE_GUIDE.md)).

---

## Error Control and Power

![Error control and cross-domain power](https://raw.githubusercontent.com/2503e51092-RStack/CLAIM/main/docs/fig_error_vs_power.png)

Simulation results from [`expected/sims/tables/A_error_control.csv`](expected/sims/tables/A_error_control.csv) and [`expected/sims/tables/B_power.csv`](expected/sims/tables/B_power.csv) ($N = 250$ pairs per split). Family-wise false-claim rate stays at or below $\alpha = 0.05$ on the calibration split and drops below $0.003$ across the full `Cal + Test + OOD` stack, while cross-domain power rises with true win rate $p_{\text{true}}$ and falls as family size $m$ grows.

---

## Try It in 30 Seconds

### Option A: Zero-Setup Interactive Explorer & Practitioner Brief
* **Colab Interactive UI (presets, custom CSV audit, SHA-256 receipts):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/2503e51092-RStack/CLAIM/blob/main/notebooks/CLAIM_Lite.ipynb)
* **One-Page Practitioner & Client Brief (PDF):** [`docs/claim_practitioner_takeaway.pdf`](docs/claim_practitioner_takeaway.pdf)

### Option B: Install & Audit Your Own Pairwise Eval CSV
```bash
pip install rstack-claim
```

```bash
# Audit a CSV with columns: prompt, output_a, output_b, winner ('A' / 'B' / 'tie')
claim-gate audit eval.csv --m 4

# Plan sample size & run Monte Carlo error-control checks BEFORE touching test data
claim-gate plan profiles/client_profile_template.json --simulate

# Verify frozen v2.6.1 core checksums against aux_files/FREEZE.md
claim-gate verify
```

<details>
<summary><strong>Opt into Bleeding Edge (<code>bleeding</code> branch: unreleased tools &amp; daily experiments)</strong></summary>

```bash
# Install directly from the bleeding branch
pip install --upgrade "git+https://github.com/2503e51092-RStack/CLAIM.git@bleeding"

# Still verifies the frozen v2.6.1 core checksums
claim-gate verify
```

Or jump directly to the [Daily Experiment Book](#daily-experiment-book-compiled-notebooks) below (updates 1 compiled notebook spread per day).

</details>

### Option C: Python API (`claim_core.evaluate_hypotheses`)
```python
import claim_core as C

tic = C.TextPromptShortcutDetector()
cal_leak = tic.flag_shortcuts(cal_a, cal_b)
test_leak = tic.flag_shortcuts(test_a, test_b)

ledger = C.ValidationLedger()  # single-shot split lock (blocks replay & role rotation)
verdicts = C.evaluate_hypotheses(
    cal_wins={"H1": cal_wins},
    test_wins={"H1": test_wins},
    cal_ids=cal_ids,
    test_ids=test_ids,
    leakage_flag=cal_leak,
    test_leakage_flag=test_leak,
    ood_wins={"H1": ood_wins},
    ood_ids=ood_ids,
    ledger=ledger,  # defaults: thr=0.55, alpha=0.05, min_clean_n=50
)
print(verdicts[["hypothesis", "scope_status", "lcb_bonf_test", "cross_domain_confirmed"]])
```

---

## What the Frozen Gate Enforces (`v2.6.1`)

| Gate Component | Frozen Rule (`claim_core.py`) | Failure Mode Blocked |
|---|---|---|
| **Composite Null & FWER** | Exact binomial test & Clopper-Pearson LCB $\ge 0.55$ at $\alpha / m$ (`0.05 / m`), `n_clean >= 50` on both `cal` and `test` | False discoveries from $p_0 = 0.50$ jitter, small-$n$ noise, and multi-prompt fishing |
| **Confounder Hygiene** | Train-fitted `[1%, 99%]` Winsorization + ridge-regularized (`1.0`) linear length residualization (`TextLengthSanitizer`) | Verbosity / response-length shortcuts inflated by LLM judges |
| **Label-Free Leakage Guard** | `TextPromptShortcutDetector` + selection-bias guard (`sel_gap <= 0.05`, no `acc_raw < thr <= acc_clean` straddle) | Prompt-tic / boilerplate artifacts and post-filter cherry-picking |
| **Single-Shot Split Ledger** | `ValidationLedger` hashes `cal`, `test`, `train`, and `ood` IDs to block replay, subset reuse, and role rotation | Adaptive holdout peeking and split-fishing |
| **OOD Non-Inferiority** | `LCB_OOD >= 0.50` (`OOD_NI_MARGIN = 0.05`) and `|acc_cal_clean - acc_ood_clean| <= 0.10` (`require_ood=False` allowed for `IN_DOMAIN_ONLY`) | Domain-brittle heuristics that collapse under distribution shift |

For custom designs (different thresholds, clustered turns, high ties, proxy judges, or non-text domains), see [`profiles/CLIENT_PROFILE_GUIDE.md`](profiles/CLIENT_PROFILE_GUIDE.md) for the Tier 0–3 validation protocol.

---

<!-- EXPERIMENTS_BOOK_START -->
## Daily Experiment Book (Compiled Notebooks)

> **Published `1 / 17` chapters** • Adds **1 spread per day** (pull-only from pre-compiled local & Google Drive `.ipynb` outputs). Left frame: extracted method code. Right frame: compiled plot & explanation.

**Chapters:** [Ch. 01](#chapter-01--screened-romano-wolf-vs-claim-gate-matched-power-sample-savings)

### Chapter 01 — Screened Romano-Wolf vs. CLAIM Gate: Matched-Power Sample Savings
Published: `2026-12-15` · Source: `Optimized_Romano_Wolf_Screen_confirm.ipynb`

<table width="100%">
<tr>
<th width="48%" align="left">Left Page · Method (Code)</th>
<th width="52%" align="left">Right Page · Compiled Plot &amp; Explanation</th>
</tr>
<tr>
<td width="48%" valign="top">

```python
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10.2,
    "axes.spines.top": False, "axes.spines.right":
    False, "figure.dpi": 150})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8,
    5.2), gridspec_kw={"wspace": 0.25})

# Panel A: Matched-Power Sample Complexity (Transitive
    Signals)
for col, fmt, clr, lbl in [
    ("CP_Trans", "o--", "#4a5568", "CLAIM Gate
        (Analytical CP, m=90)"),
    ("SB_Trans", "v:", "#2563eb", "Cal-Screen +
        Bonferroni"),
    ("RW_Trans", "s-", "#d97706", "Cal-Screen +
        Romano-Wolf Max-T"),
]:
    ax1.plot(df_grid["N"], df_grid[col], fmt,
        color=clr, lw=2.2, ms=6, label=lbl)

ax1.axhline(0.70, color="#0f172a", ls=":", lw=1.1,
    alpha=0.7)
ax1.annotate("", xy=(n_rw_trans, 0.70),
    xytext=(n_cp_trans, 0.70),
# ... (more in source notebook)
```

</td>
<td width="52%" valign="top">

<img src="https://raw.githubusercontent.com/2503e51092-RStack/CLAIM/main/docs/experiments/ch01_romano_wolf_sample_savings.png" width="100%" alt="Chapter 01: Screened Romano-Wolf vs. CLAIM Gate: Matched-Power Sample Savings" />

**Explanation:** Cal-screen + Romano-Wolf Max-T reaches matched statistical power with 29.6% fewer prompts per split on transitive signals (176 vs. 250 at 70% recall) and 21.6% fewer prompts on cyclic RPS pairs compared to exact analytical Clopper-Pearson at m=90.

</td>
</tr>
</table>

<!-- EXPERIMENTS_BOOK_END -->

---

## Reproduce the Paper (`reproduce.sh`)

```bash
git clone https://github.com/2503e51092-RStack/CLAIM.git
cd CLAIM
pip install -r requirements.txt          # pinned versions, Python 3.12
bash reproduce.sh                        # ~15 minutes on one CPU; requires git and github.com for pinned data
```

> **Note:** `layer2` uses Python's POSIX `resource` module (`sims/sandbox_run.py`) to sandbox LLM-generated code and requires Linux, macOS, or WSL.

Steps (also runnable individually via `bash reproduce.sh <step>`):
* `data` — downloads HypoBench datasets pinned at commit `7e4bbc341ee90b7efaa607f67a81543cd68cdf2e`
* `tests` — runs all 22 unit and CLI verification tests (`13` core, `6` client-profile planner, `3` CLI)
* `prompts` — regenerates the 48 prompts and verifies byte-identity against `llm_pack/prompts.jsonl`
* `sims` & `extension` — simulation studies `A`–`I` and post-hoc two-stage adaptive extension
* `layer1` — known-truth validation on HypoBench admission variants
* `layer2` — sandboxed scoring and audit of 768 saved LLM hypotheses (+ tic-filter-off sensitivity run)
* `mech` & `extras` — mechanism clustering and auxiliary paper statistics
* `check` — compares all 29 generated output tables against [`expected/`](expected/) (`1e-6` tolerance)

To regenerate the 10-case portfolio ([`aux_files/CASE_STUDIES.md`](aux_files/CASE_STUDIES.md), `fig1_case_studies.png`, LaTeX table, and PDF):
```bash
python aux_files/reproduce_cases.py --simulate --reps 5000 --out case_studies \
  --fig case_studies/fig1_case_studies.png --md aux_files/CASE_STUDIES.md \
  --tex case_studies/case_studies_table.tex --pdf case_studies/CASE_STUDIES.pdf
```

### What Is and Is Not Reproducible Bit for Bit
* **Reproducible:** Everything downstream of [`responses/`](responses/) with fixed seeds. Fresh runs match [`expected/`](expected/) across all 29 tables.
* **Not reproducible by rerunning:** Live LLM sampling. [`responses/`](responses/) stores the exact outputs of Meta AI Muse Spark 1.3 (chat interface; temperature not recorded) and `gemini-3.5-flash` (temperature `1.0`).
* **Pinned paper environment:** `numpy==2.5.4`, `scipy==1.18.1`, `pandas==3.0.6`, `matplotlib==3.11.2`, `pytest==9.2.0` (`requirements.txt`). For general usage in existing ML environments, install via `pyproject.toml` (`pip install -e .`).

---

## Stability & Scope

| Tier | Contents | Stability Guarantee |
|---|---|---|
| **Frozen Core (`v2.6.1`)** | [`claim_core.py`](claim_core.py), [`claim_fast.py`](claim_fast.py) | **Semantically frozen** (SHA-256 locked in [`aux_files/FREEZE.md`](aux_files/FREEZE.md); verify with `claim-gate verify`). Safe to depend on directly. |
| **Paper Reproduction Archive** | [`reproduce.sh`](reproduce.sh), [`sims/`](sims/), [`llm_pack/`](llm_pack/), [`responses/`](responses/), [`expected/`](expected/), [`tests/`](tests/) | **Verified artifact** — matches all 29 tables in `expected/` (`1e-6` tolerance) and passes unit/equivalence tests. |
| **Practitioner Extensions** | [`profiles/`](profiles/), [`case_studies/`](case_studies/), [`claim_cli.py`](claim_cli.py), [`notebooks/CLAIM_Lite.ipynb`](notebooks/CLAIM_Lite.ipynb), [`docs/`](docs/) | **Downstream tooling** — planning, CLI, interactive UI, and case-study portfolio built on top of the frozen core without altering it. |

---

## Repository Layout

* [`claim_core.py`](claim_core.py), [`claim_fast.py`](claim_fast.py), [`claim_cli.py`](claim_cli.py), [`hb_loader.py`](hb_loader.py) — Frozen v2.6.1 core, vectorized gate, CLI (`audit`, `plan`, `verify`), and safe dataset loader
* [`profiles/`](profiles/) & [`case_studies/`](case_studies/) — Client profile validator/simulator, Tier 0–3 guide, and 10-scenario verification portfolio (`CASE_STUDIES.pdf`, Figure 1, LaTeX table)
* [`sims/`](sims/), [`llm_pack/`](llm_pack/), [`responses/`](responses/), [`expected/`](expected/) — Full simulation, pre-registration (`PREREGISTRATION.md`), saved LLM hypotheses, and reference tables
* [`scripts/`](scripts/), [`experiments/`](experiments/), [`docs/`](docs/), [`notebooks/`](notebooks/) — Pull-only Daily Experiment Book builder, interactive notebook, and published figures
* [`aux_files/`](aux_files/) — Auxiliary docs and registers ([`CASE_STUDIES.md`](aux_files/CASE_STUDIES.md), [`FREEZE.md`](aux_files/FREEZE.md), [`LICENSES.md`](aux_files/LICENSES.md), [`CHANGELOG.md`](aux_files/CHANGELOG.md), [`claims_register.md`](aux_files/claims_register.md), [`prereg_scorecard.md`](aux_files/prereg_scorecard.md), [`references.bib`](aux_files/references.bib), [`reproduce_cases.py`](aux_files/reproduce_cases.py))

---

## Author & Profiles

**Mohammad Pasha** — Postdoctoral Scientist, Shadan Women's College of Engineering and Technology (`22` publications indexed on Halo Science)

* [![Halo Science](https://img.shields.io/badge/Halo%20Science-0ea5e9?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmZmZmIiBzdHJva2Utd2lkdGg9IjIuMyI%2BPGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iOSIvPjxjaXJjbGUgY3g9IjEyIiBjeT0iMTIiIHI9IjMuNSIgZmlsbD0iI2ZmZmZmZiIvPjwvc3ZnPg%3D%3D)](https://www.halo.science/profile/mohammad-pasha--18453) [`mohammad-pasha--18453`](https://www.halo.science/profile/mohammad-pasha--18453) · [CLAIM Partnering Listing](https://www.halo.science/solution_listings/claim-v2-6-1-pre-registered-statistical-decision-gate-for-r-d-ai-evaluation)
* [![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZmZmZiI%2BPHBhdGggZD0iTTE5IDNhMiAyIDAgMCAxIDIgMnYxNGEyIDIgMCAwIDEtMiAySDVhMiAyIDAgMCAxLTItMlY1YTIgMiAwIDAgMSAyLTJoMTRtLS41IDE1LjV2LTUuM2EzLjI2IDMuMjYgMCAwIDAtMy4yNi0zLjI2Yy0uODUgMC0xLjg0LjUyLTIuMjggMS4zdi0xLjExaC0yLjc5djguMzdoMi43OXYtNC45M2MwLS43Ny42Mi0xLjQgMS4zOS0xLjRhMS40IDEuNCAwIDAgMSAxLjQgMS40djQuOTNoMi43NU02Ljg4IDguNTZhMS42OCAxLjY4IDAgMCAwIDEuNjgtMS42OGMwLS45My0uNzUtMS42OS0xLjY4LTEuNjlhMS42OSAxLjY5IDAgMCAwLTEuNjkgMS42OWMwIC45My43NiAxLjY4IDEuNjkgMS42OG0xLjM5IDkuOTR2LTguMzdINS41djguMzdoMi43N3oiLz48L3N2Zz4%3D)](https://www.linkedin.com/in/mohammad-pasha-603765275/) [`in/mohammad-pasha-603765275`](https://www.linkedin.com/in/mohammad-pasha-603765275/)
* [![Google Scholar](https://img.shields.io/badge/Google%20Scholar-4285F4?logo=googlescholar&logoColor=white)](https://scholar.google.com/citations?user=C7X_X3wAAAAJ&hl=en) [`user=C7X_X3wAAAAJ`](https://scholar.google.com/citations?user=C7X_X3wAAAAJ&hl=en)
* [![ORCID](https://img.shields.io/badge/ORCID-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0002-0596-1682) [`0000-0002-0596-1682`](https://orcid.org/0000-0002-0596-1682)
* [![GitHub](https://img.shields.io/badge/GitHub-181717?logo=github&logoColor=white)](https://github.com/2503e51092-RStack) [`2503e51092-RStack`](https://github.com/2503e51092-RStack)
* [![Research Site](https://img.shields.io/badge/Research%20Site-10b981?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmZmZmIiBzdHJva2Utd2lkdGg9IjIiPjxjaXJjbGUgY3g9IjEyIiBjeT0iMTIiIHI9IjkiLz48cGF0aCBkPSJNMy42IDloMTYuOE0zLjYgMTVoMTYuOE0xMiAzYTE0IDE0IDAgMCAxIDAgMThNMTIgM2ExNCAxNCAwIDAgMCAwIDE4Ii8%2BPC9zdmc%2B)](https://pasha-cse2026.page.gd/?i=2) [`pasha-cse2026.page.gd`](https://pasha-cse2026.page.gd/?i=2)

---

## Citation

See [`CITATION.cff`](CITATION.cff) or cite the archived Zenodo release:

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

## Notes & Licences
* [`hb_loader.py`](hb_loader.py) loads HypoBench files strictly by filename and never deserializes shipped `.pkl` files.
* **Code:** MIT License ([`LICENSE`](LICENSE)). **Documentation, tables, and upstream MIT notice for `llm_pack/` training excerpts:** [`aux_files/LICENSES.md`](aux_files/LICENSES.md) (CC BY 4.0).
