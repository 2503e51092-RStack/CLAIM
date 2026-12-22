**📦 PyPI: `pip install rstack-claim`**

# CLAIM — Pre-Registered Statistical Gate for LLM & Prompt Claims

[![PyPI version](https://img.shields.io/pypi/v/rstack-claim.svg)](https://pypi.org/project/rstack-claim/)
[![Tests](https://github.com/2503e51092-RStack/CLAIM/actions/workflows/tests.yml/badge.svg)](https://github.com/2503e51092-RStack/CLAIM/actions/workflows/tests.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25120855-blue)](https://doi.org/10.5281/zenodo.25120855)
[![License: MIT / CC BY 4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-blue.svg)](aux_files/LICENSES.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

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

**Channel:** `Stable (main / v2.6.1)` · [Switch to **Bleeding Edge (`bleeding`)**](https://github.com/2503e51092-RStack/CLAIM/tree/bleeding) · [Daily Experiment Book](#daily-experiment-book-compiled-notebooks)

**CLAIM (`v2.6.1`, frozen core)** is a pre-registered statistical gate that certifies a pairwise win-rate claim only when a multiplicity-corrected exact Clopper-Pearson lower confidence bound clears `0.55` across two locked splits (`cal` and `test`), with label-free shortcut filtering (`TextPromptShortcutDetector`), a selection-bias guard, an optional out-of-distribution (OOD) non-inferiority check, and a single-shot within-process `ValidationLedger`.

`TextLengthSanitizer` fits on a dedicated `train` split to residualize continuous scores before binarization (used in `sims/layer2_audit.py` and in `claim-gate audit --score-col`). When auditing pre-computed binary judge labels without continuous scores, length confounding must be controlled upstream before gating.

## Public Leaderboard Audit (`v2.6.1`)

![Public leaderboard survival and verdict breakdown under CLAIM v2.6.1](aux_files/docs/fig_public_audit.png)

Applying frozen `src/claim_core.py` (`v2.6.1`, `SEED = 20261214`) to two public pairwise benchmarks (`sims/public_leaderboard_audit.py`, optional deps `pip install ".[audit]"`, outputs in [`public_audit/`](public_audit/)). These cuts are reproducible post-hoc protocols rather than pre-registered splits (`C13` in [`aux_files/claims_register.md`](aux_files/claims_register.md)):

- **AlpacaEval 2.0 (`m = 25` models with full-sample `discrete_win_rate > 50%` vs `gpt4_1106_preview`; `24/25` pass full-sample `p <= 0.05` vs `0.50`):**
  - Tic-off: `22/25` test vs `0.50` -> `19/25` test vs `0.55` -> `17/25` test Bonferroni -> `12/25` `cal+test` = `12/25` `+OOD` (OOD removes nobody on this track).
  - Tic-on (strict): `13/25` `cal+test` -> `10/25` `+OOD` (dropping `NullModel`, `blendaxai-gm-l3-v35`, `blendaxai-gm-l6-vo31`).
  - Not nested: only `8` models are in both cross-domain sets; tic-on adds `FuseChat-Qwen-2.5-7B-Instruct` and `Llama3-PBM-Nova-70B`, while tic-off adds `NullModel`, both `blendaxai-gm-*`, and `gemma-2-9b-it-DPO`. Under `thr` sensitivity (`0.50`, `0.52`, `0.55`, `0.60`), strict survivors are `14`, `14`, `10`, and `5/25`.
- **LMSYS Chatbot Arena 55k (`m = 10` pairs >= `300` decisive votes; `50` votes held out for orientation):**
  - Tic-off: `8/10` test vs `0.50` -> `6/10` test vs `0.55` -> `4/10` test Bonferroni = `4/10` `cal+test` -> `3/10` `+OOD` (`gpt-4-1106-preview` vs `gpt-4-0613` fails OOD shift `0.153 > 0.10`).
  - Tic-on (strict): `5/10` `cal+test` -> `3/10` `+OOD` (extra in-domain pair `gpt-4-1106-preview` vs `mistral-medium` fails `46 < 50` clean OOD votes; the `+OOD` three match tic-off).

---
> **Note on the section below:** The Daily Experiment Book spreads are exploratory and post-hoc notebook summaries, not part of the frozen `v2.6.1` specification ([`aux_files/SPECIFICATION.md`](aux_files/SPECIFICATION.md)). In Chapter 01, screened Romano-Wolf Max-T is a Tier-3 exploratory candidate (its pre-OOD FWER at `N = 100` reaches `0.0580`, SE `0.0037` under the global `0.55` boundary null, whereas `Screen_Bonf` stays at `0.0375`). Ongoing daily updates are routed to [`bleeding`](https://github.com/2503e51092-RStack/CLAIM/tree/bleeding).
<!-- EXPERIMENTS_BOOK_START -->
## Daily Experiment Book (Compiled Notebooks)

> **Published `8 / 18` chapters** • Adds **1 spread per day** (pull-only from pre-compiled local & Google Drive `.ipynb` outputs). Left frame: extracted method code. Right frame: compiled plot & explanation.

**Chapters:** [Ch. 01](#chapter-01--screened-romano-wolf-vs-claim-gate-matched-power-sample-savings) · [Ch. 02](#chapter-02--calibration-screen-leniency-vs-fwer--signal-power-m14-n250) · [Ch. 03](#chapter-03--nominal-alpha-sweep-error-control-vs-certification-recall-m14) · [Ch. 04](#chapter-04--sample-size-scaling-curve-n50600-across-gate-variants) · [Ch. 05](#chapter-05--analytical-sample-planner-required-pairs-n-vs-target-alpha) · [Ch. 06](#chapter-06--exact-certification-power-vs-clean-sample-size--effect-strength) · [Ch. 07](#chapter-07--real-hypobench-hypotheses-naivebh-flags-vs-claim-cross-domain-gate) · [Ch. 08](#chapter-08--writingprompts-shortcut-autopsy-prompt-tic-flagging--p3-retention)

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

<img src="https://raw.githubusercontent.com/2503e51092-RStack/CLAIM/bleeding/aux_files/docs/experiments/ch01_romano_wolf_sample_savings.png" width="100%" alt="Chapter 01: Screened Romano-Wolf vs. CLAIM Gate: Matched-Power Sample Savings" />

**Explanation:** Cal-screen + Romano-Wolf Max-T reaches matched statistical power with 29.6% fewer prompts per split on transitive signals (176 vs. 250 at 70% recall) and 21.6% fewer prompts on cyclic RPS pairs compared to exact analytical Clopper-Pearson at m=90.

</td>
</tr>
</table>

### Chapter 02 — Calibration-Screen Leniency vs. FWER & Signal Power (m=14, N=250)
Published: `2026-12-16` · Source: `CLAIM V26.ipynb`

<table width="100%">
<tr>
<th width="48%" align="left">Left Page · Method (Code)</th>
<th width="52%" align="left">Right Page · Compiled Plot &amp; Explanation</th>
</tr>
<tr>
<td width="48%" valign="top">

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom

# Reuse parameters from the environment
rng = np.random.default_rng(42)
T = 0.55
A = 0.05
M = 14
N = 250
R_sim = 20000

def get_k_crit(n, alpha_val):
    ks = np.arange(n + 2)
    sf = binom.sf(ks - 1, n, T)
    return int(ks[np.argmax(sf <= alpha_val)]) if (sf
        <= alpha_val).any() else n + 1

# Define the scenarios
null_rates = np.full(M, 0.55)   # Worst-case null
    scenario to measure FWER
mixed_rates = np.array([0.65]*4 + [0.50]*10)  # Power
    scenario (4 active splits, 10 nulls)

# Generate simulation data once for consistency
# ... (more in source notebook)
```

</td>
<td width="52%" valign="top">

<img src="https://raw.githubusercontent.com/2503e51092-RStack/CLAIM/bleeding/aux_files/docs/experiments/ch02_calibration_leniency_sweep.png" width="100%" alt="Chapter 02: Calibration-Screen Leniency vs. FWER &amp; Signal Power (m=14, N=250)" />

**Explanation:** Sweeps the calibration screening p-value threshold across null and mixed worlds (m=14, N=250, 20,000 runs). Relaxed pre-screening recovers test-split power toward pooled Bonferroni while preserving strict worst-null FWER control.

</td>
</tr>
</table>

### Chapter 03 — Nominal Alpha Sweep: Error Control vs. Certification Recall (m=14)
Published: `2026-12-17` · Source: `CLAIM V26.ipynb`

<table width="100%">
<tr>
<th width="48%" align="left">Left Page · Method (Code)</th>
<th width="52%" align="left">Right Page · Compiled Plot &amp; Explanation</th>
</tr>
<tr>
<td width="48%" valign="top">

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom

# Reuse parameters from the environment
rng = np.random.default_rng(42)
T = 0.55
M = 14
N = 250
R_sim = 20000

def get_k_crit(n, alpha_val):
    ks = np.arange(n + 2)
    sf = binom.sf(ks - 1, n, T)
    return int(ks[np.argmax(sf <= alpha_val)]) if (sf
        <= alpha_val).any() else n + 1

# Define the scenarios
null_rates = np.full(M, 0.55)   # Worst-case null
    scenario to measure FWER
mixed_rates = np.array([0.65]*4 + [0.50]*10)  # Power
    scenario (4 active splits, 10 nulls)

# Generate simulation data once for consistency
kc_null = rng.binomial(N, null_rates, (R_sim, M))
# ... (more in source notebook)
```

</td>
<td width="52%" valign="top">

<img src="https://raw.githubusercontent.com/2503e51092-RStack/CLAIM/bleeding/aux_files/docs/experiments/ch03_nominal_alpha_sensitivity.png" width="100%" alt="Chapter 03: Nominal Alpha Sweep: Error Control vs. Certification Recall (m=14)" />

**Explanation:** Evaluates empirical FWER and per-signal power as nominal family-wise alpha varies under composite null p0=0.55. Illustrates the conservative margin of double-split Clopper-Pearson relative to nominal alpha budgets.

</td>
</tr>
</table>

### Chapter 04 — Sample-Size Scaling Curve (N=50..600) Across Gate Variants
Published: `2026-12-18` · Source: `CLAIM V26.ipynb`

<table width="100%">
<tr>
<th width="48%" align="left">Left Page · Method (Code)</th>
<th width="52%" align="left">Right Page · Compiled Plot &amp; Explanation</th>
</tr>
<tr>
<td width="48%" valign="top">

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom

rng = np.random.default_rng(42)
T = 0.55
M = 14
A = 0.05
R_sim = 20000

def get_k_crit(n, alpha_val):
    ks = np.arange(n + 2)
    sf = binom.sf(ks - 1, n, T)
    return int(ks[np.argmax(sf <= alpha_val)]) if (sf
        <= alpha_val).any() else n + 1

# Define the sample sizes to evaluate
N_sizes = [50, 100, 150, 200, 250, 300, 350, 400, 450,
    500]
fwer_list = []
power_list = []

null_rates = np.full(M, 0.55)
mixed_rates = np.array([0.65]*4 + [0.50]*10)
sig_mask = mixed_rates > T
# ... (more in source notebook)
```

</td>
<td width="52%" valign="top">

<img src="https://raw.githubusercontent.com/2503e51092-RStack/CLAIM/bleeding/aux_files/docs/experiments/ch04_sample_size_scaling.png" width="100%" alt="Chapter 04: Sample-Size Scaling Curve (N=50..600) Across Gate Variants" />

**Explanation:** Compares CLAIM certification power as pairs per split scale from N=50 upward (20,000 Monte Carlo replications), quantifying the minimum N needed to clear 80% power once Bonferroni multiplicity (alpha/14) is enforced.

</td>
</tr>
</table>

### Chapter 05 — Analytical Sample Planner: Required Pairs N vs. Target Alpha
Published: `2026-12-19` · Source: `CLAIM V26.ipynb`

<table width="100%">
<tr>
<th width="48%" align="left">Left Page · Method (Code)</th>
<th width="52%" align="left">Right Page · Compiled Plot &amp; Explanation</th>
</tr>
<tr>
<td width="48%" valign="top">

```python
import numpy as np
import matplotlib.pyplot as plt

# Define the sweep range for custom alpha levels
alphas = np.linspace(0.001, 0.20, 40)
optimal_ns = []

# Sweep alpha values using the refactored N-solver
    function
for a in alphas:
    opt_n, _, _, _ = calculate_optimal_n(
        m_splits=14,
        target_power=0.80,
        alpha=a,
        target_win_rate=0.55,
        true_win_rate=0.65
    )
    optimal_ns.append(opt_n)

# Create the plot
plt.figure(figsize=(10, 6))
plt.plot(alphas, optimal_ns, color='tab:purple',
    linewidth=2.5, marker='o', markersize=4,
    label='Required Sample Size N')
plt.axvline(x=0.05, color='green', linestyle='-.',
# ... (more in source notebook)
```

</td>
<td width="52%" valign="top">

<img src="https://raw.githubusercontent.com/2503e51092-RStack/CLAIM/bleeding/aux_files/docs/experiments/ch05_optimal_n_vs_alpha.png" width="100%" alt="Chapter 05: Analytical Sample Planner: Required Pairs N vs. Target Alpha" />

**Explanation:** Uses calculate_optimal_n across alpha in [0.001, 0.20] for m=14, target power 0.80, null p0=0.55, and true p1=0.65 to size pre-registered splits before touching test data.

</td>
</tr>
</table>

### Chapter 06 — Exact Certification Power vs. Clean Sample Size & Effect Strength
Published: `2026-12-20` · Source: `claimv261-running-alh.ipynb`

<table width="100%">
<tr>
<th width="48%" align="left">Left Page · Method (Code)</th>
<th width="52%" align="left">Right Page · Compiled Plot &amp; Explanation</th>
</tr>
<tr>
<td width="48%" valign="top">

```python
import importlib.util, json, sys
from pathlib import Path

IN, WORK = Path("/kaggle/input"),
    Path("/kaggle/working")
CORE_DIR = next(IN.rglob("claim_core.py")).parent
HB_ROOT = next(IN.rglob("HypoBench-datasets"))
PIPE, REL = WORK / "pipeline_patched", WORK /
    "claim_v261_release"

for p in (str(CORE_DIR), str(PIPE)):
    if p not in sys.path: sys.path.insert(0, p)

import run_real_hypobench as r_real
import run_synthetic_hypobench as r_synth
import export_release_bundle as exp
import build_paper_tables as b_tab
import build_paper_figures as b_fig

print("1. Running real HypoBench...")
real_res = r_real.run_real_suite(data_root=HB_ROOT /
    "real", out_dir=REL / "real_results",
    core_dir=CORE_DIR)
print("   Real summary:", {k: v for k, v in
    real_res.items() if not isinstance(v, list)})
# ... (more in source notebook)
```

</td>
<td width="52%" valign="top">

<img src="https://raw.githubusercontent.com/2503e51092-RStack/CLAIM/bleeding/aux_files/docs/experiments/ch06_claim_power_curves.png" width="100%" alt="Chapter 06: Exact Certification Power vs. Clean Sample Size &amp; Effect Strength" />

**Explanation:** Analytical exact-binomial power curves at composite null p0=0.55 for m in {1, 5, 10}. For a HypoBench family (m=5), 80% power requires n_req=138 clean pairs at strong signal (p1=0.70) and n_req=311 at moderate signal (p1=0.65).

</td>
</tr>
</table>

### Chapter 07 — Real HypoBench Hypotheses: Naive/BH Flags vs. CLAIM Cross-Domain Gate
Published: `2026-12-21` · Source: `claimv261-running-alh.ipynb`

<table width="100%">
<tr>
<th width="48%" align="left">Left Page · Method (Code)</th>
<th width="52%" align="left">Right Page · Compiled Plot &amp; Explanation</th>
</tr>
<tr>
<td width="48%" valign="top">

```python
import importlib.util, json, sys
from pathlib import Path

IN, WORK = Path("/kaggle/input"),
    Path("/kaggle/working")
CORE_DIR = next(IN.rglob("claim_core.py")).parent
HB_ROOT = next(IN.rglob("HypoBench-datasets"))
PIPE, REL = WORK / "pipeline_patched", WORK /
    "claim_v261_release"

for p in (str(CORE_DIR), str(PIPE)):
    if p not in sys.path: sys.path.insert(0, p)

import run_real_hypobench as r_real
import run_synthetic_hypobench as r_synth
import export_release_bundle as exp
import build_paper_tables as b_tab
import build_paper_figures as b_fig

print("1. Running real HypoBench...")
real_res = r_real.run_real_suite(data_root=HB_ROOT /
    "real", out_dir=REL / "real_results",
    core_dir=CORE_DIR)
print("   Real summary:", {k: v for k, v in
    real_res.items() if not isinstance(v, list)})
# ... (more in source notebook)
```

</td>
<td width="52%" valign="top">

<img src="https://raw.githubusercontent.com/2503e51092-RStack/CLAIM/bleeding/aux_files/docs/experiments/ch07_real_hypobench_comparison.png" width="100%" alt="Chapter 07: Real HypoBench Hypotheses: Naive/BH Flags vs. CLAIM Cross-Domain Gate" />

**Explanation:** Audits length-residualized test accuracy on real HypoBench hypotheses: items flagged under BH/Holm near the 0.55 boundary are rejected by CLAIM, while only hypotheses clearing composite-null LCB and OOD checks survive.

</td>
</tr>
</table>

### Chapter 08 — WritingPrompts Shortcut Autopsy: Prompt-Tic Flagging & P3 Retention
Published: `2026-12-22` · Source: `claimv261-running-alh.ipynb`

<table width="100%">
<tr>
<th width="48%" align="left">Left Page · Method (Code)</th>
<th width="52%" align="left">Right Page · Compiled Plot &amp; Explanation</th>
</tr>
<tr>
<td width="48%" valign="top">

```python
import re, shutil
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
PIPE_SRC =
    next(INPUT_ROOT.rglob("core_bridge.py")).parent
OUT = Path("/kaggle/working/pipeline_patched")
OUT.mkdir(exist_ok=True)

# fresh copy -> guaranteed clean original
tgt = OUT / "run_synthetic_hypobench.py"
shutil.copy2(PIPE_SRC / "run_synthetic_hypobench.py",
    tgt)
src = tgt.read_text(encoding="utf-8")

report = []
def rep(old, new, desc, expected=1):
    global src
    c = src.count(old)
    report.append((desc, c, expected))
    if c == expected:
        src = src.replace(old, new)
        return True
    return False

# ... (more in source notebook)
```

</td>
<td width="52%" valign="top">

<img src="https://raw.githubusercontent.com/2503e51092-RStack/CLAIM/bleeding/aux_files/docs/experiments/ch08_wp_shortcut_autopsy.png" width="100%" alt="Chapter 08: WritingPrompts Shortcut Autopsy: Prompt-Tic Flagging &amp; P3 Retention" />

**Explanation:** Label-free shortcut audit on WritingPrompts (n=150 AI, n=150 human): prompt-tic filters flag 100.00% of AI items and 52.67% of human items, leaving 0.00% AI clean retention—automatically triggering CLAIM's mandatory P3 abstention gate (<20% floor).

</td>
</tr>
</table>

<!-- EXPERIMENTS_BOOK_END -->
