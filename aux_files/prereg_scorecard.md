# Pre-registration scorecard and deviations log
Pre-registration: llm_pack/PREREGISTRATION.md (prompt hash 8c208be5625a55e6), frozen before any response was seen.

## Predictions
| # | Prediction | Muse Spark 1.3 | Gemini 3.5 Flash | Verdict |
|---|---|---|---|---|
| P1 | At most 20% of hypotheses certified in any arm and task (strict m) | maximum 20.8% (deceptive reviews, data arm, 5 of 24) | maximum 12.5% | **Fails narrowly for Muse**, holds for Gemini |
| P2 | Arm differences mostly not defensible | 0 of 24 | 0 of 24 | Holds, but **uninformative**: the comparisons were underpowered (median power 3% at a true discordant win rate of 0.65) |
| P3 | At least a quarter of in-domain certified hypotheses fail the OOD gate | 0 removed | 0 removed | **Fails** (the gate is lenient) |
| P4 | Naive rule certifies at least twice as many | 5.1x strict, 2.0x selected | 16.6x strict, 2.6x selected | Holds |
| thesis check | Not supported if literature+data is clearly highest on at least 3 of 4 tasks with few OOD failures | not met | not met | Condition for "not supported" was not triggered; the arm comparison is too weak to support "arms are equal" |

## Deviations from the pre-registration (all disclosed in the paper)
1. Muse Spark was run in the chat UI: temperature not recorded (pre-registered 1.0). Gemini 3.5 Flash was run at 1.0.
2. A second model (Gemini) was added; the pre-registration specified one model.
3. Counting certified hypotheses by unique code was added after seeing 113 exact duplicates in the Gemini run.
4. A filter-off sensitivity analysis was added after finding that the tic filter flags 8 to 15% of human-written rows.
5. The code was frozen as CLAIM v2.6.1 (v2.6 plus reviewer patches R1, R2, R4), then updated to v2.6.2 as a bug-fix-only release (see `aux_files/FREEZE.md`). All v2.6 result tables were identical before and after the v2.6.1 freeze.
6. Mechanism clustering and the arm-comparison power analysis are post hoc and exploratory.
7. Adaptive test alpha is reported only as a post-hoc extension.
