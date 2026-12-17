# Public Pairwise Leaderboard Audit (`CLAIM v2.6.1`)

Generated deterministically by `python sims/public_leaderboard_audit.py --out public_audit --fig aux_files/docs/fig_public_audit.png` (`SEED = 20261214`, requires `pip install ".[audit]"` for `requests` and `huggingface_hub`) using frozen `src/claim_core.py` (`v2.6.1`). The `50/50` in-domain and OOD cuts (and AlpacaEval's full-sample `discrete_win_rate > 50%` admission filter) are reproducible post-hoc protocols, not pre-registered splits (`aux_files/claims_register.md`, `C13`).

## Files

- `alpacaeval2_audit.csv`: all `25` AlpacaEval 2.0 models with full-sample `discrete_win_rate > 50%` vs `gpt4_1106_preview` (`805` prompts; `oasst + vicuna` = `268` OOD, `selfinstruct + koala + helpful_base` = `537` split 50/50 into `268` cal and `269` test). Counts across stages: `24/25` full-sample `p <= 0.05` vs `0.50`; on the `test` split alone, `22/25` vs `0.50` (`p <= 0.05`), `19/25` vs `0.55` (`p <= 0.05`), and `17/25` Bonferroni (`alpha/25` vs `0.55`); `12/25` on `cal+test`; `12/25` with OOD (tic off); `10/25` strict `claim_core.py`.
- `alpacaeval2_sesoi_sensitivity.csv`: cross-domain confirmation counts on AlpacaEval 2.0 across SESOI margins `0.50` (`14/25` strict, `18/25` tic off), `0.52` (`14/25`, `18/25`), `0.55` (`10/25`, `12/25`), and `0.60` (`5/25`, `8/25`).
- `arena55k_audit.csv`: all `10` unordered pairs in `lmarena-ai/arena-human-preference-55k` with at least `300` decisive human votes (`50` votes held out in `train_ids` for orientation; `prompt_len >= 200` chars = OOD; `prompt_len < 200` split 50/50 into cal and test). Counts across stages: `8/10` full-eval or `test`-split `p <= 0.05` vs `0.50`, `6/10` `test`-split `p <= 0.05` vs `0.55`, `4/10` `test`-split Bonferroni (`alpha/10` vs `0.55`) and `cal+test`, and `3/10` with OOD (`claim_core.py`, both tic on and tic off).

## Note on binary judge labels

`claim_core.evaluate_hypotheses` gates pre-computed binary win vectors and applies `TextLengthSanitizer` to continuous hypothesis scores (as in `sims/layer2_audit.py`). As a result, `gpt4_1106_preview_verbose` (`65.96%` discrete win rate, `51.58%` length-controlled win rate) passes on AlpacaEval 2.0 when audited from raw binary judge labels alone; auditing binary LLM-judge benchmarks requires length-controlled preprocessing before passing wins into the gate.
