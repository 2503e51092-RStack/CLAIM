# Read-through of the paper draft against claims_register.md (2026-12-10)

No wording forbidden by the register remained. Eleven edits tightened statements that said more than the evidence supports:

| # | Where | Change | Why |
|---|---|---|---|
| 1 | Abstract | known-truth result now says "mostly because of the 0.55 margin" | register C5: the extra gates add nothing beyond the margin in that experiment |
| 2 | Abstract, 5.11, 7 | "about nine mechanisms" now attached to hypotheses certified under pre-specified selection (53), not to the strict-certified 32 | the clustering used the selected-and-certified set |
| 3 | Abstract | arms "not distinguishable ... although the comparisons had little power" | register C8: the comparisons were underpowered |
| 4 | 5.11 | removed "not the choice of prompt strategy"; now "we cannot say whether the strategy matters" | that clause claimed equivalence |
| 5 | 5.8 | training-accuracy reward "only ranks noise" where no hypothesis carries signal | the old sentence contradicted the correlations 0.69 to 0.93 reported just before it |
| 6 | 4.5 | "true rule in about 90% of replicates" (was "of variants") | the 0.895 is a mean over variants and replicates |
| 7 | 7 | "reliably certifies only ... about 0.70 or higher" (was "near 0.65") | at 250 pairs per split 80% power needs about 0.70 (Table 6) |
| 8 | 7 | plan "at least 400 pairs per split for win rates near 0.65 with several hypotheses" | Table 6: 360 to 415 pairs |
| 9 | 3.9, 8 | test count now 18 (13 core, 5 client-profile planner) | release has 18 tests |
| 10 | 2 | McNemar tests "a standard choice" (was "the standard") | softer than the cited source supports |
| 11 | 5 | removed the stale "Draft v0.1 of Section 5" note | version noise |

Checked and unchanged: all numbers in Tables 1 to 8 and Figures 1 to 6 against the frozen tables and `extras.json`;
the tic-filter rate (8.2% to 14.9%, recomputed); the reference list (all entries verified).
