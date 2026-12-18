# Experimental CLAIM-C v2 simulation -- 2026-12-18
Base: sims/claim_c_randomized_proto.py @ 98e469c. New files: claim_c_v2.py (gate), causal_bar_test_v2.py (bar suite), causal_bar_v2_results.csv.
This prototype is kept separate from the frozen package gate. Install its optional dependency with `pip install -e ".[sims]"`, then run the suite from the repository root with `python -m sims.causal_bar_test_v2`.

## What changed
1. Permutation placebo removed (detected 0% of confounded designs; passes by construction).
2. mode = "randomized" | "observational".
3. randomized: covariate-balance F-test on pre-treatment X (abstain if p < .001). Catches broken randomization on OBSERVED covariates only.
4. observational: refuses unless a negative-control outcome AND an explicit pre-registered gamma are supplied; NC check = covariate-adjusted OLS z-test (|z| > 2.58 -> abstain).
5. Output retains the heuristic tipping_gamma and compares it with a marginal sensitivity model (MSM) outer bound. The observational decision requires the in-domain MSM lower confidence bound to exceed tau and the OOD MSM lower confidence bound to exceed zero; randomized mode retains the original gate decision.

## Pre-registered bars and results (200 trials/cell; 100 for observational cells)
| Bar | Result | Verdict |
|---|---|---|
| R1 randomized validity (n=400,1000) | GO 0% at true ATE 0 and 0.042; power essentially unchanged from v1 (n=1000: 16% at .084, 100% at .125) | PASS |
| R2 observational, valid NC, gamma 1.5, true ATE 0 | At conf .5/1/2, false GO was 0% for both methods; the negative-control check abstained 100%. For the unconfounded true ATE .1384 power case, heuristic GO was 1% and MSM GO was 0%. | compare |
| R3 observational without NC or without gamma | refuses 100% | PASS |
| R4 balance check | false alarm 0% under randomization; detects broken randomization 83% (xconf .5), 100% (xconf 1) | PASS |
| R5 uninformative NC (independent of the hidden confounder), gamma 1.5 | False GO heuristic/MSM: 0%/0% at conf .5, 42%/0% at conf 1, 99%/0% at conf 2 (100 trials/cell) | LIMIT, no bar |

## Residual limits
- The balance check does not detect hidden confounding (R4 vs R2 use different mechanisms).
- Observational safety rests on the NC being informative about the hidden confounder; with an uninformative NC the gate fails (R5).
- gamma=1.5 costs power: in the supplied run, the heuristic had 1% GO at unconfounded observational n=600 and true ATE .138; the MSM outer bound's GO rate is shown in the updated results CSV.
- Simulated, single DGP, one confounder type; real-data validation still open.
- MSM inference is conditional on the fitted calibration models and Γ odds envelope; propensity-model uncertainty is not propagated. Its pointwise outer bound relaxes the MSM mean-calibration constraint and may be conservative.
- Transported sensitivity bounds are not implemented; the existing unadjusted transported check remains a GO prerequisite and is not Γ-adjusted.
