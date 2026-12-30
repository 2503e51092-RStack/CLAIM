**📦 PyPI: `pip install rstack-claim`**

# CLAIM — Pre-Registered Statistical Gate for LLM & Prompt Claims

> **Freeze & Scope Notice:** The frozen artifact for **Target: TMLR, Jan 2027** is `v2.6.2` (bug-fix-only): `src/claim_core.py` and `src/claim_fast.py` (SHA-256 hashes in `aux_files/FREEZE.md`). Any experimental **CLAIM-C** modules (AIPW, density-ratio/ESS, Gamma bounds, placebo/negative control, subgroup CATE, sequential early stopping) are **unfrozen** and excluded from the `v2.6.2` core.

> **Warning (all v2.6.x): length adjustment.** `TextLengthSanitizer`, used by `claim-gate audit --score-col`, removes slope x (length difference - training mean), not slope x length difference. If one side is systematically longer, part or all of that length advantage survives and can be certified. Do not rely on length-adjusted verdicts from v2.6.x unless the training mean length difference is close to zero; recheck earlier results. A fix is planned as v2.7.0.

[![PyPI version](https://img.shields.io/pypi/v/rstack-claim.svg)](https://pypi.org/project/rstack-claim/)
[![Tests](https://github.com/2503e51092-RStack/CLAIM/actions/workflows/tests.yml/badge.svg)](https://github.com/2503e51092-RStack/CLAIM/actions/workflows/tests.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25120854-blue)](https://doi.org/10.5281/zenodo.25120854)
[![License: MIT / CC BY 4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-blue.svg)](aux_files/LICENSES.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
![Visitor Count](https://visitor-badge.laobi.icu/badge?page_id=2503e51092-RStack.CLAIM)

<table width="100%">
  <thead>
    <tr>
      <th align="left">Documentation&nbsp;&amp;&nbsp;Links&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;</th>
      <th align="left">Author&nbsp;&amp;&nbsp;Social&nbsp;Media&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;</th>
    </tr>
  </thead>
  <tbody>
  <tr>
<td width="40%" valign="top">

<a href="aux_files/QUICKSTART.md"><img src="https://img.shields.io/badge/%20-334155?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIuMiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48cG9seWxpbmUgcG9pbnRzPSI0IDE3IDEwIDExIDQgNSIvPjxsaW5lIHgxPSIxMiIgeTE9IjE5IiB4Mj0iMjAiIHkyPSIxOSIvPjwvc3ZnPg%3D%3D" alt="Quickstart" align="absmiddle" />&nbsp;<strong>Quickstart&nbsp;&amp;&nbsp;CLI</strong></a><br/>
<a href="aux_files/SPECIFICATION.md"><img src="https://img.shields.io/badge/%20-0369a1?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIuMiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48cGF0aCBkPSJNMTIgMjJzOC00IDgtMTBWNWwtOC0zLTggM3Y3YzAgNiA4IDEwIDggMTB6Ii8%2BPHBvbHlsaW5lIHBvaW50cz0iOSAxMiAxMSAxNCAxNSAxMCIvPjwvc3ZnPg%3D%3D" alt="Specification" align="absmiddle" />&nbsp;<strong>Gate&nbsp;Spec&nbsp;&amp;&nbsp;Power</strong></a><br/>
<a href="aux_files/CASE_STUDIES.md"><img src="https://img.shields.io/badge/%20-7c3aed?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIuMiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48bGluZSB4MT0iMTgiIHkxPSIyMCIgeDI9IjE4IiB5Mj0iMTAiLz48bGluZSB4MT0iMTIiIHkxPSIyMCIgeDI9IjEyIiB5Mj0iNCIvPjxsaW5lIHgxPSI2IiB5MT0iMjAiIHgyPSI2IiB5Mj0iMTQiLz48L3N2Zz4%3D" alt="Case Studies" align="absmiddle" />&nbsp;<strong>Case&nbsp;Studies&nbsp;(#1&#8209;#10)</strong></a><br/>
<a href="aux_files/REPRODUCIBILITY.md"><img src="https://img.shields.io/badge/%20-0f766e?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIuMiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48cG9seWxpbmUgcG9pbnRzPSIyMyA0IDIzIDEwIDE3IDEwIi8%2BPHBvbHlsaW5lIHBvaW50cz0iMSAyMCAxIDE0IDcgMTQiLz48cGF0aCBkPSJNMy41MSA5YTkgOSAwIDAgMSAxNC44NS0zLjM2TDIzIDEwTTEgMTRsNC42NCA0LjM2QTkgOSAwIDAgMCAyMC40OSAxNSIvPjwvc3ZnPg%3D%3D" alt="Reproducibility" align="absmiddle" />&nbsp;<strong>Reproducibility&nbsp;&amp;&nbsp;Layout</strong></a><br/>
<a href="aux_files/CITATION.md"><img src="https://img.shields.io/badge/%20-475569?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIuMiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48cGF0aCBkPSJNNCAxOS41QTIuNSAyLjUgMCAwIDEgNi41IDE3SDIwIi8%2BPHBhdGggZD0iTTYuNSAySDIwdjIwSDYuNUEyLjUgMi41IDAgMCAxIDQgMTkuNXYtMTVBMi41IDIuNSAwIDAgMSA2LjUgMnoiLz48L3N2Zz4%3D" alt="Citation" align="absmiddle" />&nbsp;<strong>Citation&nbsp;&amp;&nbsp;Licences</strong></a>

</td>
<td width="60%" valign="top">

<a href="https://www.halo.science/profile/mohammad-pasha--18453"><img src="https://img.shields.io/badge/%20-0ea5e9?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIuMyI%2BPGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iOSIvPjxjaXJjbGUgY3g9IjEyIiBjeT0iMTIiIHI9IjMuNSIgZmlsbD0iI2ZmZiIvPjwvc3ZnPg%3D%3D" alt="Halo Science" align="absmiddle" />&nbsp;<strong>Halo&nbsp;Science</strong></a>&nbsp;(<code>mohammad&#8209;pasha&#8209;&#8209;18453</code>)<br/>
<a href="https://www.linkedin.com/in/mohammad-pasha-603765275/"><img src="https://img.shields.io/badge/%20-0A66C2?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTE5IDNhMiAyIDAgMCAxIDIgMnYxNGEyIDIgMCAwIDEtMiAySDVhMiAyIDAgMCAxLTItMlY1YTIgMiAwIDAgMSAyLTJoMTRtLS41IDE1LjV2LTUuM2EzLjI2IDMuMjYgMCAwIDAtMy4yNi0zLjI2Yy0uODUgMC0xLjg0LjUyLTIuMjggMS4zdi0xLjExaC0yLjc5djguMzdoMi43OXYtNC45M2MwLS43Ny42Mi0xLjQgMS4zOS0xLjRhMS40IDEuNCAwIDAgMSAxLjQgMS40djQuOTNoMi43NU02Ljg4IDguNTZhMS42OCAxLjY4IDAgMCAwIDEuNjgtMS42OGMwLS45My0uNzUtMS42OS0xLjY4LTEuNjlhMS42OSAxLjY5IDAgMCAwLTEuNjkgMS42OWMwIC45My43NiAxLjY4IDEuNjkgMS42OG0xLjM5IDkuOTR2LTguMzdINS41djguMzdoMi43N3oiLz48L3N2Zz4%3D" alt="LinkedIn" align="absmiddle" />&nbsp;<strong>LinkedIn</strong></a>&nbsp;(<code>Mohammad&nbsp;Pasha</code>)<br/>
<a href="https://scholar.google.com/citations?user=C7X_X3wAAAAJ&hl=en"><img src="https://img.shields.io/badge/%20-4285F4?style=flat-square&logo=googlescholar&logoColor=white" alt="Google Scholar" align="absmiddle" />&nbsp;<strong>Google&nbsp;Scholar</strong></a>&nbsp;(<code>C7X_X3wAAAAJ</code>)<br/>
<a href="https://orcid.org/0000-0002-0596-1682"><img src="https://img.shields.io/badge/%20-A6CE39?style=flat-square&logo=orcid&logoColor=white" alt="ORCID" align="absmiddle" />&nbsp;<strong>ORCID</strong></a>&nbsp;(<code>0000&#8209;0002&#8209;0596&#8209;1682</code>)<br/>
<a href="https://github.com/2503e51092-RStack"><img src="https://img.shields.io/badge/%20-181717?style=flat-square&logo=github&logoColor=white" alt="GitHub" align="absmiddle" />&nbsp;<strong>GitHub</strong></a>&nbsp;(<code>2503e51092&#8209;RStack</code>)<br/>
<a href="https://pasha-cse2026.page.gd/?i=2"><img src="https://img.shields.io/badge/%20-10b981?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIiPjxjaXJjbGUgY3g9IjEyIiBjeT0iMTIiIHI9IjkiLz48cGF0aCBkPSJNMy42IDloMTYuOE0zLjYgMTVoMTYuOE0xMiAzYTE0IDE0IDAgMCAxIDAgMThNMTIgM2ExNCAxNCAwIDAgMCAwIDE4Ii8%2BPC9zdmc%2B" alt="Research Site" align="absmiddle" />&nbsp;<strong>Research&nbsp;Site</strong></a>&nbsp;(<code>pasha&#8209;cse2026.page.gd</code>)

</td>
</tr>
  </tbody>
</table>

**Channel:** `Stable (main / v2.6.2)` · **Target:** `TMLR (Jan 2027)`

**CLAIM (`v2.6.2`, frozen core)** is a pre-registered statistical gate that certifies a pairwise win-rate claim only when a multiplicity-corrected exact Clopper-Pearson lower confidence bound clears `0.55` across two locked splits (`cal` and `test`), with label-free shortcut filtering (`TextPromptShortcutDetector`), a selection-bias guard, an optional out-of-distribution (OOD) non-inferiority check, and a single-shot within-process `ValidationLedger`.

`TextLengthSanitizer` fits on a dedicated `train` split to residualize continuous scores before binarization (used in `sims/layer2_audit.py` and in `claim-gate audit --score-col`). When auditing pre-computed binary judge labels without continuous scores, length confounding must be controlled upstream before gating.

> **Output column warning (`v2.6.2`):** The `claim` column in `evaluate_hypotheses()` reflects the **calibration screen only** and can be `True` even when `scope_status` is `REJECTED_TEST_STAT` or `REJECTED_OOD`. Always filter on **`in_domain_confirmed`** for in-domain claims and **`cross_domain_confirmed`** for cross-domain claims. (In `v2.7.0`, `claim` is renamed to `cal_screen_passed` and removed.)

## Public Leaderboard Audit (post-hoc `v2.6.2` cut)

![Public leaderboard survival and verdict breakdown under CLAIM v2.6.2](aux_files/docs/fig_public_audit.png)

Applying frozen `src/claim_core.py` (`v2.6.2`, `SEED = 20261214`, `family_size=m`) to two public pairwise benchmarks (`sims/public_leaderboard_audit.py`, optional deps `pip install ".[audit]"`, outputs in [`public_audit/`](public_audit/)). These cuts are reproducible post-hoc protocols rather than pre-registered splits (`C13` in [`aux_files/claims_register.md`](aux_files/claims_register.md)):

- **AlpacaEval 2.0 (`m = 25` models with full-sample `discrete_win_rate > 50%` vs `gpt4_1106_preview`; `24/25` pass full-sample `p <= 0.05` vs `0.50`):**
  - Tic-off: `22/25` test vs `0.50` -> `19/25` test vs `0.55` -> `17/25` test Bonferroni -> `12/25` `cal+test` = `12/25` `+OOD` (OOD removes nobody on this track).
  - Tic-on (strict): `13/25` `cal+test` -> `10/25` `+OOD` (dropping `NullModel`, `blendaxai-gm-l3-v35`, `blendaxai-gm-l6-vo31`).
  - Not nested: only `8` models are in both cross-domain sets; tic-on adds `FuseChat-Qwen-2.5-7B-Instruct` and `Llama3-PBM-Nova-70B`, while tic-off adds `NullModel`, both `blendaxai-gm-*`, and `gemma-2-9b-it-DPO`. Under `thr` sensitivity (`0.50`, `0.52`, `0.55`, `0.60`), strict survivors are `14`, `14`, `10`, and `5/25`.
- **LMSYS Chatbot Arena 55k (`m = 10` pairs >= `300` decisive votes; `50` votes held out for orientation):**
  - Tic-off: `8/10` test vs `0.50` -> `6/10` test vs `0.55` -> `4/10` test Bonferroni = `4/10` `cal+test` -> `3/10` `+OOD` (`gpt-4-1106-preview` vs `gpt-4-0613` fails OOD shift `0.153 > 0.10`).
  - Tic-on (strict): `5/10` `cal+test` -> `3/10` `+OOD` (extra in-domain pair `gpt-4-1106-preview` vs `mistral-medium` fails `46 < 50` clean OOD votes; the `+OOD` three match tic-off).

- **UltraFeedback GPT-4 Judgements (Post-hoc power-aligned audit, `m = 3`, `N_raw = 800`/split; `n_clean = 698 / 686 / 776`):**
  - `H1_oracle_rating_margin` *(oracle label-preservation sanity check, `raw = 1.000` by construction)*: `0.8324` cal / `0.8397` test (`LCB = 0.8074`) / `0.9343` OOD (`LCB = 0.9127`) -> `REJECTED_OOD (SHIFT 0.102 > 0.1)` (demonstrating `v2.6.2`'s two-sided OOD shift rule when OOD improves by `+10.2%`).
  - `H2_length_only` *(sanitizer invariance check; collapses to ~0.50 by construction)*: `0.6859` raw test -> `0.5029` clean test (`LCB = 0.4616`) -> `REJECTED_CAL_STAT`.
  - `H3_markdown_format` *(formatting proxy)*: `0.7200` raw test -> `0.5000` clean test (`LCB = 0.4587`) -> `REJECTED_CAL_STAT` (showing apparent markdown preference was confounded by length).

---

## Reviewer Quick-Verify

> **TMLR 2027 Alignment:** See [`KEY_CLAIMS.md`](KEY_CLAIMS.md) for the structured Key Claims Declaration and scope boundaries matching the OpenReview submission form (per [TMLR's 2027 Policy Updates](https://blog.tmlr.org/2026/a-few-more-policy-updates-for-2027/)). The manuscript follows the standard anonymous TMLR template unless contextual relaxation is warranted for the public software artifact.

```bash
pip install -e ".[dev]"
claim-gate verify                    # Check SHA-256 of frozen claim_core.py and claim_fast.py
python -m pytest -q tests            # Run unit, CLI, profile, and v2.6.2 pin tests
bash aux_files/reproduce.sh          # Full paper reproduction (~15 min on 1 CPU; Linux/macOS/WSL)
```

Key TMLR audit documents:
- [`aux_files/SPECIFICATION.md`](aux_files/SPECIFICATION.md) — Frozen gate rules, power, and stability tiers
- [`aux_files/FREEZE.md`](aux_files/FREEZE.md) — SHA-256 freeze record and known issues
- [`aux_files/claims_register.md`](aux_files/claims_register.md) — Permitted vs. prohibited claim wording (`C1`–`C13`)
- [`aux_files/prereg_scorecard.md`](aux_files/prereg_scorecard.md) — Pre-registered predictions (`P1`–`P4`) and disclosed deviations
- [`aux_files/REPRODUCIBILITY.md`](aux_files/REPRODUCIBILITY.md) — Reproduction steps and repository layout
