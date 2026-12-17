# Quickstart & CLI (`rstack-claim`)

[← Back to README](../README.md)

## Option A: Install & Audit Your Own Pairwise Eval CSV

```bash
pip install rstack-claim
```

```bash
# Audit pre-locked calibration and test CSVs (columns: output_a, output_b, winner)
claim-gate audit --cal-csv cal.csv --test-csv test.csv --m 4

# Or audit a single CSV that already carries a pre-committed 'split' column ('cal'/'test'/'ood')
claim-gate audit eval.csv --split-col split --m 4

# When continuous hypothesis scores (A minus B) exist, fit TextLengthSanitizer on a separate train split before binarizing:
claim-gate audit --cal-csv cal.csv --test-csv test.csv --train-csv train.csv --score-col score --m 4

# Plan sample size & run Monte Carlo error-control checks BEFORE touching test data
claim-gate plan profiles/client_profile_template.json --simulate

# Verify frozen v2.6.1 core checksums against aux_files/FREEZE.md
claim-gate verify
```

> **Note:** `claim-gate audit` refuses unsplit CSVs without `--split-col` or `--cal-csv`/`--test-csv` (to block seed-fishing). When `--score-col` is omitted on pre-computed binary judge labels, `test_length_adjusted_win_rate` is printed as a diagnostic only and does not modify the binary gate verdict.

<details>
<summary><strong>Opt into Bleeding Edge (<code>bleeding</code> branch: unreleased tools &amp; daily experiments)</strong></summary>

```bash
pip install --upgrade "git+https://github.com/2503e51092-RStack/CLAIM.git@bleeding"
claim-gate verify
```

</details>

## Option B: Python API (`claim_core.evaluate_hypotheses`)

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

## Practitioner & Client Brief

* **One-Page Practitioner & Client Brief (PDF):** [`aux_files/docs/claim_practitioner_takeaway.pdf`](docs/claim_practitioner_takeaway.pdf)
* **Custom Profiles & Tier 0–3 Validation Guide:** [`profiles/CLIENT_PROFILE_GUIDE.md`](../profiles/CLIENT_PROFILE_GUIDE.md)
