# Experimental CLAIM-C v2 simulation -- 2026-12-18
Base: sims/claim_c_randomized_proto.py @ 98e469c. New files: claim_c_v2.py (gate), causal_bar_test_v2.py (bar suite), causal_bar_v2_results.csv.
This prototype is kept separate from the frozen package gate. Install its optional dependency with `pip install -e ".[sims]"`, then run the suite from the repository root with `python -m sims.causal_bar_test_v2`.

## What changed
1. Permutation placebo removed (detected 0% of confounded designs; passes by construction).
2. mode = "randomized" | "observational".
3. randomized: covariate-balance F-test on pre-treatment X (abstain if p < .001). Catches broken randomization on OBSERVED covariates only.
4. observational: refuses unless a negative-control outcome AND an explicit pre-registered gamma are supplied; NC check = covariate-adjusted OLS z-test (|z| > 2.58 -> abstain).
5. Output adds tipping_gamma and gamma_is_heuristic=True. gamma is still a heuristic, not a Rosenbaum/MSM bound.

## Pre-registered bars and results (200 trials/cell; 100 for observational cells)
| Bar | Result | Verdict |
|---|---|---|
| R1 randomized validity (n=400,1000) | GO 0% at true ATE 0 and 0.042; power essentially unchanged from v1 (n=1000: 16% at .084, 100% at .125) | PASS |
| R2 observational, valid NC, gamma 1.5, true ATE 0 | false GO 0% at conf .5/1/2; falsification abstains 100% | PASS |
| R3 observational without NC or without gamma | refuses 100% | PASS |
| R4 balance check | false alarm 0% under randomization; detects broken randomization 83% (xconf .5), 100% (xconf 1) | PASS |
| R5 uninformative NC (independent of the hidden confounder), gamma 1.5 | false GO 0% (conf .5), 42% (conf 1), 99% (conf 2) | LIMIT, no bar |

## Residual limits
- The balance check does not detect hidden confounding (R4 vs R2 use different mechanisms).
- Observational safety rests on the NC being informative about the hidden confounder; with an uninformative NC the gate fails (R5).
- gamma=1.5 costs power: unconfounded observational n=600, true ATE .138 -> GO only 1% (median tipping gamma 1.19). Plan larger n.
- Simulated, single DGP, one confounder type; real-data validation still open.
