# Running CLAIM for a client: profile, tiers and report

## Workflow (do the steps in this order; never reorder)
1. **Scope** the claim: unit (pair or instance), definition of a win, tie rule (drop), who the baseline is.
2. **Fill in a profile** (`client_profile_template.json`): constants, number of hypotheses m, selection rule, planned pairs per split, expected true win rate, confounders, leakage filter, dependence, judge, domain.
3. **Plan**: `python profiles/profile_check.py <profile>.json --simulate`. It prints the minimum detectable win rate, the power at the expected win rate, the pairs needed for the target power, an error-control simulation under *your* constants, and the profile fingerprint. If the plan is unreachable, change the design (more pairs, fewer hypotheses) or tell the client now.
4. **Freeze**: record the fingerprint and date, commit the profile. Later changes are deviations and go in the report.
5. **Lock splits** with the ledger (cal, test, optional OOD), by identifier hash. No evaluation before this. Note that `ValidationLedger` enforces single-touch discipline within a single Python process; commit the split token externally (e.g. git tag or archive record) if cross-restart auditability is required.
6. **Run** `claim_core.evaluate_hypotheses` with the profile's constants.
7. **Report** (below).

## Validation tiers (what you may promise)
| Tier | What changed | Evidence needed | Status in the profile |
|---|---|---|---|
| 0 reference | nothing: text, independent units, frozen constants | none beyond the paper | VALIDATED |
| 1 constants | threshold, alpha, minimum pairs, guard limits, OOD on or off | rerun `--simulate` and record it (error control under the new constants, power at the planned size) | VALIDATED once `simulations_rerun_for_this_profile` is true |
| 2 corrections | clustered units, ties, model judge, adaptive alpha | the matching experiment from Section 4.6 or 4.8 on your design; adaptive alpha reported as an extension | notes and warnings |
| 3 new domain | images, tables, audio or any non-text data | new confounder and leakage steps, plus an ablation for each replaced gate that shows it blocks its failure | NOT VALIDATED until `ablations_for_changed_gates` is filled |

## What to tell the client
- **Promise:** error control at the stated alpha for the pre-registered hypotheses, under the stated assumptions.
- **Do not promise:** that a real effect will be certified (the power cost is real and depends on pairs per split), that a pass identifies a mechanism, effect sizes, or validity under clustered units without `D_eff` / single-unit-per-cluster preprocessing (the `0.55` margin is a SESOI threshold assuming independent pairs).
- If the plan says the effect is out of reach at the available sample size, say so before the work starts. That is a finding, not a failure.

## Report outline (one page plus appendix)
1. Claim, unit, win definition and baseline; profile fingerprint and date frozen.
2. Constants and any change from the reference, with the Tier and its evidence.
3. Data and splits: counts per split, clean counts, ledger hashes, filter results.
4. Verdict table: each hypothesis with its CLAIM verdict, win rate, lower bound, and the failed gate if rejected.
5. Power statement: the smallest effect the design could certify, and how many pairs would certify the observed rates.
6. Deviations from the pre-registration, and limitations (binary wins, independence, domain).
7. Appendix: code version and hash, seeds, how to rerun.
