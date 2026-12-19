# Public Pairwise Leaderboard Audit (`CLAIM v2.6.2`)

Generated deterministically by `python sims/public_leaderboard_audit.py --out public_audit --fig aux_files/docs/fig_public_audit.png` (`SEED = 20261214`, requires `pip install ".[audit]"` for `requests` and `huggingface_hub`) using frozen `src/claim_core.py` (`v2.6.2`, SHA-256 in `aux_files/FREEZE.md`). The `50/50` in-domain and OOD cuts (and AlpacaEval's full-sample `discrete_win_rate > 50%` admission filter) are reproducible post-hoc protocols, not pre-registered splits (`aux_files/claims_register.md`, `C13`). The `test_bonf_sig_055` column is recomputed from unrounded win counts; `claim_core` reports `lcb_bonf_test` rounded to four decimals, which can flip a boundary case. All published counts are unchanged by this fix.

## Files

- `alpacaeval2_audit.csv`: all `25` AlpacaEval 2.0 models with full-sample `discrete_win_rate > 50%` vs `gpt4_1106_preview` (`805` prompts; `oasst + vicuna` = `268` OOD, `selfinstruct + koala + helpful_base` = `537` split 50/50 into `268` cal and `269` test; `24/25` pass full-sample `p <= 0.05` vs `0.50`). Two non-nested tracks:
  - Tic-off (`notic_*`): `22/25` test vs `0.50` -> `19/25` test vs `0.55` -> `17/25` test Bonferroni -> `12/25` `cal+test` = `12/25` `+OOD` (OOD removes nobody on this track).
  - Tic-on (`tic_*`): `13/25` `cal+test` -> `10/25` `+OOD` (dropping `NullModel`, `blendaxai-gm-l3-v35`, and `blendaxai-gm-l6-vo31`).
  - Not nested: only `8` models are in both cross-domain sets; tic-on adds `FuseChat-Qwen-2.5-7B-Instruct` and `Llama3-PBM-Nova-70B`, while tic-off adds `NullModel`, both `blendaxai-gm-*` models, and `gemma-2-9b-it-DPO`.
- `alpacaeval2_sesoi_sensitivity.csv`: cross-domain confirmation counts on AlpacaEval 2.0 across SESOI margins `0.50` (`14/25` strict, `18/25` tic off), `0.52` (`14/25`, `18/25`), `0.55` (`10/25`, `12/25`), and `0.60` (`5/25`, `8/25`).
- `arena55k_audit.csv`: all `10` unordered pairs in `lmarena-ai/arena-human-preference-55k` with at least `300` decisive human votes (`50` votes held out in `train_ids` for orientation; `prompt_len >= 200` chars = OOD; `prompt_len < 200` split 50/50 into cal and test). Two tracks:
  - Tic-off (`notic_*`): `8/10` test vs `0.50` -> `6/10` test vs `0.55` -> `4/10` test Bonferroni = `4/10` `cal+test` -> `3/10` `+OOD` (`gpt-4-1106-preview` vs `gpt-4-0613` fails the OOD shift cut).
  - Tic-on (`tic_*`): `5/10` `cal+test` -> `3/10` `+OOD` (extra in-domain pair `gpt-4-1106-preview` vs `mistral-medium` fails `46 < 50` clean OOD votes; the `+OOD` three match tic-off).

## Note on binary judge labels

`claim_core.evaluate_hypotheses` gates pre-computed binary win vectors and applies `TextLengthSanitizer` to continuous hypothesis scores (as in `sims/layer2_audit.py`). As a result, `gpt4_1106_preview_verbose` (`65.96%` discrete win rate, `51.58%` length-controlled win rate) passes on AlpacaEval 2.0 when audited from raw binary judge labels alone; auditing binary LLM-judge benchmarks requires length-controlled preprocessing before passing wins into the gate.
