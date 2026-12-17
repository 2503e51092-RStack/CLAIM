# Public Pairwise Leaderboard Audit (`CLAIM v2.6.1`)

Generated deterministically by `python sims/public_leaderboard_audit.py --out public_audit --fig aux_files/docs/fig_public_audit.png` (`SEED = 20261214`) using frozen `claim_core.py` (`v2.6.1`).

## Files

- `alpacaeval2_audit.csv`: all `25` AlpacaEval 2.0 models with `discrete_win_rate > 50%` vs `gpt4_1106_preview` (`805` prompts; `oasst + vicuna` = `268` OOD, `selfinstruct + koala + helpful_base` = `537` split 50/50 into `268` cal and `269` test). `24 / 25` pass a naive `p <= 0.05` binomial test against `0.50`, while `10 / 25` pass strict `claim_core.py` (`12 / 25` with the tic filter disabled).
- `alpacaeval2_sesoi_sensitivity.csv`: cross-domain confirmation counts on AlpacaEval 2.0 across SESOI margins `0.50` (`14/25` strict, `18/25` tic off), `0.52` (`14/25`, `18/25`), `0.55` (`10/25`, `12/25`), and `0.60` (`5/25`, `8/25`).
- `arena55k_audit.csv`: all `10` unordered pairs in `lmarena-ai/arena-human-preference-55k` with at least `300` decisive human votes (`50` votes held out in `train_ids` for orientation; `prompt_len >= 200` chars = OOD; `prompt_len < 200` split 50/50 into cal and test). `8 / 10` pass a naive test against `0.50`, while `3 / 10` survive `claim_core.py` (both tic on and tic off).

## Note on binary judge labels

`claim_core.evaluate_hypotheses` gates pre-computed binary win vectors and applies `TextLengthSanitizer` to continuous hypothesis scores (as in `sims/layer2_audit.py`). As a result, `gpt4_1106_preview_verbose` (`65.96%` discrete win rate, `51.58%` length-controlled win rate) passes on AlpacaEval 2.0 when audited from raw binary judge labels alone; auditing binary LLM-judge benchmarks requires length-controlled preprocessing before passing wins into the gate.
