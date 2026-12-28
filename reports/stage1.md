# Stage 1: Part B Amendments & Response Record

- **Date:** 2026-12-24
- **Decision (user-approved):** Honor existing frozen `PREREGISTRATION_V2_PART_B_AMENDMENT_2.md`, `_3.md`, and `_4.md` (all dated `2026-12-23`, already stored in `g:\CLAIM` and uploaded to Drive folder `1J86n-qG7eq7ZzlBOcV4VVk6bbdTVjGp_`) and reuse the three completed clean isolated `local_*` Part B response sets. Do **not** append a conflicting `PREREGISTRATION_V2_PART_B_AMEND2.md` and do **not** re-call paid model APIs.
- **Scoring status:** **Zero Part B hypotheses have been executed or scored yet.**

## Verified SHA-256 Hashes (Parent Docs, Amendments, Scripts, Prompts)

| File | SHA-256 | Drive ID (folder `1J86n-qG7eq7ZzlBOcV4VVk6bbdTVjGp_`) |
|---|---|---|
| `PREREGISTRATION_V2.md` (from Part A zip) | `9a59a291d8fbb54173aaa29651f598acba713e8a3910c7df0b89167971d43c7d` | *(in Part A zip)* |
| `PREREGISTRATION_V2_PART_B.md` (amended-least-cost, from Part A zip) | `fd77b9cc4e602fb74f98ecd1555556da5df17a0fd999ae440c4f372480a5c729` | *(in Part A zip)* |
| `PREREGISTRATION_V2_PART_B_AMENDMENT_2.md` | `522f7afb9bd0153110caa8ef7ce3e26f439a1413422c9a1cca3dd25ebbdb7a09` | `1Fxl5-WJ1FrA_qV68pVVP6sOTFltddSGc` |
| `PREREGISTRATION_V2_PART_B_AMENDMENT_3.md` | `25d49b8747f79dbf5fa0a6e5cc8bc3094742dbcdf596601136f5fd9b0deee4d9` | `1IyKXLzIQD68vD2wc_ofF0VLkEZ6O36FI` |
| `PREREGISTRATION_V2_PART_B_AMENDMENT_4.md` | `02e91a8291ba651d624decf2480f9ed6cd890125a91550d581ed632c76be257e` | `11Vq-hQIHgZR44P0v4KRg13_n2RrUYsrV` |
| `sims/partb_json_parser.py` | `b23d7aaf30ac02794b70ac991097515bc5de1fbfe94a306b3c6e655bbef76b03` | `1xQzw0PBwCpsM_XURC2hN1PCMHHjTSpwI` |
| `tests/test_partb_json_parser.py` | `c59caa4cfc4c82104a290ff57ed46b66a377382ae78198f65ac004268143880d` | `1ley0LmQmoUvY6Ndikf6abfUXBwkzklNW` |
| `sims/build_partb_runner_v2.py` | `7177e98095150fd6bc21ddf516041a0a33ef4a31b22c5566796bbb1ae84f8043` | `1Zd2C6cglD3II6-ReHp_d1HyjMJItObTl` |
| `sims/run_partb_local_proxy_csv.py` | `6fbb06e5c18b734e7cc70301bc47f3de2749cd6e7daead581e62d0bd6416507f` | `10cyRJJa7zx915qMKI0L8YqnwEf1RebzS` |
| `sims/run_partb_local_genai_csv.py` | `4245d78761a8d11a5a4402af97add1784cb6e555d86a7081519a8153b5ccdadc` | `1_uQPStemn_KjzwOa_V8N6bztiqpn6zBQ` |
| `work/llm_pack_v2/prompts_v2.jsonl` | `635839f1a7dbafbe5a44404f29332932f353d2441825c4569362bc469258e86b` | *(verified locally)* |

## Summary of Amendments #2–#4 (Pre-Scoring Protocol)

- **Parser (Amendment #2):** Deterministic state-machine `strip_think_fences_plus_lone_json_apos_v1` (`sims/partb_json_parser.py`). Strips `<think>...</think>` and one outer code fence, runs strict `json.loads`, and only if strict fails repairs lone invalid `\'` escapes inside JSON double-quoted strings (preserving valid `\\'` and valid JSON escapes). Both `repaired` (primary) and `strict` (mandatory sensitivity) must be reported side by side.
- **Isolation & Decoding (Amendment #3):** Voided original cumulative-chat `gemini-3.8-flash` and `gpt-oss-120b` pilot runs (token bleed `304 -> 128,140`, cross-task content leak). Required fresh isolated single-call execution at explicit `temperature=1.0`, `seed=int(j["seed"])`, with mandatory per-row logging and `A_zeroshot`/`B_literature` `input_tokens > 1000` bleed alarm.
- **Transport & Google Slot Swap (Amendment #4):** Switched to stateless Kaggle local Model Proxy HTTP endpoints (`temperature=1.0`, `seed=int(j["seed"])`), and swapped `google/gemini-3.8-flash` (HTTP 404 on `mp-staging`) → `google/gemini-3.5-flash-lite`.
- **Residualization (Amendment #2 §4):** Primary pairwise scoring uses pair-only raw-tie preservation (`|raw_diff| < 1e-12` stays `NaN`) with `clip=False`; legacy `v1` tie-breaking reported diagnostically; `claim_sqrt_ni` disclosed as requiring `cal`/`test` exchangeability and designed after observing `v2.6.2` failures.

## Clean Isolated Part B Response Telemetry (Verified Read-Only, No Scoring)

Location: `g:\CLAIM\work\responses_v2\local_*\responses_partb.jsonl` (all `isolated_chat=True`, `temperature_requested=1.0`, `seed_mode="prompt_seed"`, `prompts_sha256="635839f1..."`):

| Model | `responses_partb.jsonl` SHA-256 | HTTP 200 | Strict / Repaired Calls | Hyps (strict / rep) | `\'` Repairs | A/B Max `input_tokens` | Cost (USD) |
|---|---|---:|---:|---:|---:|---:|---:|
| `openai/gpt-oss-120b` | `0394e508380ac666d7b3a238c8620237e546278c9655994615db736c33fe124f` | `48/48` | `45 / 45` | `360 / 360` | `0` | `351` | `$0.045277` |
| `openai/gpt-5.4-nano-2026-03-17` | `5683f0a4f57e8ce97d3da571a5f9d8e96010cae8bdbf7be439ec278bd0684cdc` | `48/48` | `42 / 44` | `336 / 352` | `2` | `286` | `$0.180392` |
| `google/gemini-3.5-flash-lite` | `f87be8e5c4820f88b41297ff99ea4dc2a07a8ed16edcaf0b3c0cfa31aff248a5` | `46/48` | `43 / 44` | `344 / 352` | `2` | `296` | `$0.142447` |

### Excluded / Repaired Calls

- `openai/gpt-oss-120b`:
  - Excluded (3): `dreaddit|C_data|2`, `dreaddit|D_lit_data|3`, `gptgc_detect|A_zeroshot|3` (JSON syntax errors, `other_invalid_escapes=[]`).
- `openai/gpt-5.4-nano-2026-03-17`:
  - Excluded (4): `dreaddit|A_zeroshot|1`, `gptgc_detect|B_literature|3`, `gptgc_detect|C_data|3`, `shp_upward_w4|D_lit_data|1` (JSON syntax errors, `other_invalid_escapes=[]`).
  - Repaired (2): `shp_upward_w4|C_data|3` (`n_repaired=1`), `shp_upward_w4|D_lit_data|3` (`n_repaired=1`).
- `google/gemini-3.5-flash-lite`:
  - Excluded (4): `shp_upward_w4|B_literature|1` (`http=0`, `ConnectionError`), `shp_upward_w4|B_literature|2` (`http=0`, `ConnectionError`), `shp_upward_w4|A_zeroshot|3` (`other_invalid_escapes=['\\ ']`), `shp_upward_w4|D_lit_data|1` (`other_invalid_escapes=['\\U', '\\U']`).
  - Repaired (1): `dreaddit|A_zeroshot|1` (`n_repaired=2`).

## GATE

- **MET** (Amendments #2–#4 verified matching SHA-256 and present on Drive before any scoring; clean isolated Part B response hashes and exclusions recorded).
