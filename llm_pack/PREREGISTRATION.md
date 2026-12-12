# Pre-registration: auditing LLM hypothesis generation with CLAIM (HypoBench real tasks)
Frozen before any LLM response is seen. prompts.jsonl sha256 prefix: 8c208be5625a55e6. Date: 2026-12-05.

## Question
Of the hypotheses that LLM-based generation produces (zero-shot, literature-only, data-only, literature+data), what fraction are defensible claims under CLAIM, and do arm differences in accuracy survive the gate?

## Design
- Tasks: persuasive_pairs, headline_binary, retweet (pairwise), deceptive_reviews (single-text). Arms: A zero-shot, B literature, C data, D literature+data. 3 seeds, 8 hypotheses per call (48 calls). One model, one temperature (1.0) for all.
- Hypothesis = executable score(text); AST-allowlisted, run here. Pairwise: predict the higher-scoring text, ties dropped. Single-text: threshold at the train median of the score (label-free).
- Data roles: official train (+ val where it exists) for generation and selection only. cal/test = official test file, random 50/50 split with seed 20261205 (headline 250/250, persuasive 250/250, retweet 250/250, deceptive 250/250), locked in the ledger. OOD = official OOD file.
- Confounder: text length (difference of word counts for pairs; word count for single texts), residualized with the train-fitted CLAIM sanitizer. Leakage filter: CLAIM tic detector, label-free.
- CLAIM constants unchanged from the frozen notebook: threshold 0.55, alpha 0.05, minimum 50 clean pairs, OOD non-inferiority 0.50, shift limit 0.10.
- Two multiplicity definitions, both reported: strict (m = all valid hypotheses of that arm and task) and selected (top 3 per call by train accuracy, m = 9).
- Naive baselines on cal+test pooled: uncorrected test against chance (0.5); point estimate above 0.55.

## Predictions (stated before seeing results)
- P1: under strict m, at most 20% of hypotheses in any arm and task are certified in-domain.
- P2: arm differences in certified yield are small: for most pairs of arms, no defensible difference (paired CLAIM on discordant pairs does not confirm).
- P3: at least a quarter of in-domain certified hypotheses on tasks with a shifted OOD set fail the OOD gate.
- P4: the naive test-against-chance rule certifies at least twice as many hypotheses as CLAIM.
## What would count against the thesis that generation needs more than literature and data
If literature+data hypotheses are certified at a clearly higher rate than every other arm, on at least three of four tasks, and the OOD gate removes few of them, the thesis is not supported; we report that.
## Exclusions
Hypotheses whose code fails validation or throws on more than 1% of rows are excluded and counted. No hypothesis is edited by hand. No analysis is rerun after seeing test results; deviations are listed.
