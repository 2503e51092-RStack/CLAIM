# Reproducibility & Repository Layout

[← Back to README](../README.md)

## Reproduce the Paper (`aux_files/reproduce.sh`)

```bash
git clone https://github.com/2503e51092-RStack/CLAIM.git
cd CLAIM
pip install -r aux_files/requirements.txt   # pinned versions, Python 3.12
bash aux_files/reproduce.sh                 # ~15 minutes on one CPU; requires git and github.com for pinned data
```

> **Note:** `layer2` uses Python's POSIX `resource` module (`sims/sandbox_run.py`) to sandbox LLM-generated code and requires Linux, macOS, or WSL.

Steps (also runnable individually via `bash aux_files/reproduce.sh <step>`):
* `data` — downloads HypoBench datasets pinned at commit `7e4bbc341ee90b7efaa607f67a81543cd68cdf2e`
* `tests` — runs all unit and CLI verification tests (`tests/`)
* `prompts` — regenerates the 48 prompts and verifies byte-identity against `llm_pack/prompts.jsonl`
* `sims` & `extension` — simulation studies `A`–`I` and post-hoc two-stage adaptive extension
* `layer1` — known-truth validation on HypoBench admission variants
* `layer2` — sandboxed scoring and audit of 768 saved LLM hypotheses (+ tic-filter-off sensitivity run)
* `mech` & `extras` — mechanism clustering and auxiliary paper statistics
* `check` — compares all 29 generated output tables against [`expected/`](../expected/) (`1e-6` tolerance)

To regenerate the 10-case portfolio ([`CASE_STUDIES.md`](CASE_STUDIES.md), `fig1_case_studies.png`, LaTeX table, and PDF):
```bash
python aux_files/reproduce_cases.py --simulate --reps 5000 --out aux_files/case_studies \
  --fig aux_files/case_studies/fig1_case_studies.png --md aux_files/CASE_STUDIES.md \
  --tex aux_files/case_studies/case_studies_table.tex --pdf aux_files/case_studies/CASE_STUDIES.pdf
```

### What Is and Is Not Reproducible Bit for Bit
* **Reproducible:** Everything downstream of [`responses/`](../responses/) with fixed seeds. Fresh runs match [`expected/`](../expected/) across all 29 tables.
* **Not reproducible by rerunning:** Live LLM sampling. [`responses/`](../responses/) stores the exact outputs of Meta AI Muse Spark 1.3 (chat interface; temperature not recorded) and `gemini-3.5-flash` (temperature `1.0`).
* **Pinned paper environment:** `numpy==2.5.4`, `scipy==1.18.1`, `pandas==3.0.6`, `matplotlib==3.11.2`, `pytest==9.2.0` ([`requirements.txt`](requirements.txt)). For general usage in existing ML environments, install via [`pyproject.toml`](../pyproject.toml) (`pip install -e .`).

---

## Repository Layout

* [`src/`](../src/) — Core package modules: [`claim_core.py`](../src/claim_core.py) (frozen v2.6.2), [`claim_fast.py`](../src/claim_fast.py), [`claim_cli.py`](../src/claim_cli.py) (`audit`, `plan`, `verify`), and [`hb_loader.py`](../src/hb_loader.py)
* [`profiles/`](../profiles/) & [`aux_files/case_studies/`](case_studies/) — Client profile validator/simulator, Tier 0–3 guide, and 10-scenario verification portfolio (`CASE_STUDIES.pdf`, Figure 1, LaTeX table)
* [`sims/`](../sims/), [`llm_pack/`](../llm_pack/), [`responses/`](../responses/), [`expected/`](../expected/), [`public_audit/`](../public_audit/) — Full simulation, pre-registration (`PREREGISTRATION.md`), saved LLM hypotheses, reference tables, and optional network-backed public audits (`public_leaderboard_audit.py`, `ultrafeedback_audit.py`; require `pip install ".[audit]" pyarrow`)
* [`aux_files/`](.) — Auxiliary docs, registers, case studies, notebooks, and scripts ([`case_studies/`](case_studies/), [`docs/`](docs/), [`notebooks/`](notebooks/), [`QUICKSTART.md`](QUICKSTART.md), [`SPECIFICATION.md`](SPECIFICATION.md), [`CASE_STUDIES.md`](CASE_STUDIES.md), [`FREEZE.md`](FREEZE.md), [`LICENSES.md`](LICENSES.md), [`CHANGELOG.md`](CHANGELOG.md), [`claims_register.md`](claims_register.md), [`prereg_scorecard.md`](prereg_scorecard.md), [`references.bib`](references.bib), [`CITATION.md`](CITATION.md), [`reproduce.sh`](reproduce.sh), [`reproduce_cases.py`](reproduce_cases.py), [`requirements.txt`](requirements.txt))
