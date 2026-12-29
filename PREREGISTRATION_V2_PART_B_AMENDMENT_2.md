# Pre-registration v2 — Part B Amendment #2 (Option A: Decoding Disclosure & Deterministic JSON Repair)

**Status:** **FROZEN (2026-12-23, UTC timestamp recorded below)**
**Parent documents (left unmodified):**
- `PREREGISTRATION_V2.md` (Part A) — SHA-256 `9a59a291d8fbb54173aaa29651f598acba713e8a3910c7df0b89167971d43c7d` *(note: no independent timestamp predating the Part A results zip)*
- `PREREGISTRATION_V2_PART_B.md` (original) — SHA-256 `0b8caa23d3ce1b2c69d7b0eddf26db917bce29677ab0a30d6d5e7627e7ff8339`
- `PREREGISTRATION_V2_PART_B.md` (Amendment #1, least-cost model swap) — SHA-256 `fd77b9cc4e602fb74f98ecd1555556da5df17a0fd999ae440c4f372480a5c729`
- `prompts_v2.jsonl` — SHA-256 `635839f1a7dbafbe5a44404f29332932f353d2441825c4569362bc469258e86b` (`48` jobs: `4` tasks x `4` arms x `3` prompt seeds)

---

## 1. Chronology & Disclosure (Exact Boundary of What Was Seen)

This amendment is written **after**:
1. Completing `google/gemini-3.8-flash` (Kaggle run `10400319`, `2026-12-23T10:47:25Z`–`11:04:54Z`, `valid_calls = 40/48` strict, `320` parsed hypotheses) and inspecting its `8` JSON-parse failures (all on `gptgc_detect`, caused by lone invalid `\'` escapes inside Python string/regex literals).
2. Completing `openai/gpt-oss-120b` (notebook `new-benchmark-task-9a4e1.ipynb`, `2026-12-23T11:08:33Z`–`11:15:37Z`, `valid_calls = 43/48` strict, `344` parsed hypotheses) and inspecting the runner code and metadata counts only.

This amendment is written **before**:
1. Inspecting any of the `5` failed responses or any generated hypothesis content from `openai/gpt-oss-120b`.
2. Executing or scoring **any** Part B hypothesis from **any** model (zero Part B accuracy/certification metrics exist).
3. Calling Model 3 (`gpt-5.4-nano-2026-03-17`).

*Decision:* **Option A** — retain the two completed `temperature=0, seed=0` runs (`gemini-3.8-flash` and `gpt-oss-120b`) and match their exact decoding call on Model 3 for apples-to-apples comparison at minimal cost, rather than mixing `temperature=1.0` on Model 3 with `temperature=0` on Models 1–2.

---

## 2. Amendment to Decoding Parameters (§1 of Part B)

Original `PREREGISTRATION_V2_PART_B.md` §1 stated: `"Request temperature=1.0 where supported; otherwise log actual provider default."`

Actual code executed in `new-benchmark-task-9a4e1.ipynb`:
```python
out = llm.prompt(j["prompt"])
```
The SDK signature recorded by both `gemini-3.8-flash` and `openai/gpt-oss-120b` is:
```text
(message: str, schema: type[~T] = <class 'str'>, seed: int = 0, temperature: float = 0, ...) -> ~T
```

Therefore, §1 is amended to record the **actual** protocol across all three models:
- **Effective requested decoding parameters:** `temperature=0`, `seed=0` (SDK defaults on Models 1–2; **explicitly passed** as `llm.prompt(j["prompt"], temperature=0, seed=0)` on Model 3).
- **Prompt `seed` label vs API `seed`:** `j["seed"] in {1, 2, 3}` controlled `sample_examples(...)` only for `C_data` and `D_lit_data` (`2000 + seed`). It was **not** passed to `llm.prompt(..., seed=...)`. For `A_zeroshot` and `B_literature`, all 3 calls per task sent byte-identical prompts (verified on `dreaddit`: `all_3_identical=True`). Any cross-seed variation observed in `A_zeroshot` or `B_literature` (e.g., Gemini `dreaddit A_zeroshot` pairwise similarity `0.116`–`0.141` vs `shp_upward_w4 B_literature` seeds 1 & 2 similarity `1.000`) reflects provider/proxy-side nondeterminism, not distinct seeds or `temperature=1.0`.
- **Mandatory per-row logging on Model 3:** every JSONL record logs `requested_kwargs`, `prompt_seed_label`, `prompt_sha256`, timezone-aware UTC `started_utc`/`finished_utc`, `elapsed_s`, and strict vs repaired parse metadata. Run metadata logs `model`, `model_slug_requested`, `call_kwargs`, `prompt_signature`, `kaggle_benchmarks_version`, `prompts_sha256`, `runner_amendment`, `parser_rule`, and both strict and repaired counts.
- **No silent parameter fallback:** if Model 3 rejects explicit `temperature=0` or `seed=0` at runtime, the runner records the error rather than silently switching decoding parameters.

*(Note: `gemini-3.8-flash`'s own separate notebook execution file was not inspected in this session; matching `claim_v2_partb_gen_priv`, `prompts_sha256`, `prompt_signature`, and `meta` schema indicate the same runner code.)*

---

## 3. Amendment to Deterministic Parsing (§3 of Part B)

Original `PREREGISTRATION_V2_PART_B.md` §3 permitted stripping `<think>...</think>` and outer markdown code fences before `json.loads`, with no escape repair.

**Locked parser implementation:** `sims/partb_json_parser.py` (state-machine rule ID: `strip_think_fences_plus_lone_json_apos_v1`).

Exact deterministic algorithm applied identically to **all 3 models** (without inspecting Model 2 failures or calling Model 3):
1. `strip_think_and_fences(raw_text)`: remove `<think>...</think>` (`re.DOTALL | re.IGNORECASE`), then strip a single leading ` ```(?:json)? ` and trailing ` ``` `.
2. **Strict parse pass (always recorded):** run `json.loads(cleaned)`. Record `parse_ok_strict`, `n_parsed_strict`, and `error_strict`.
3. **State-machine repair pass (deterministic, zero guessing):** scan `cleaned` left-to-right tracking whether the cursor is inside a double-quoted JSON string (`in_string`). Outside strings, copy characters verbatim. Inside strings, when encountering `\`:
   - If the next character is a valid JSON escape introducer (`"`, `\`, `/`, `b`, `f`, `n`, `r`, `t`, `u`), copy the 2-character escape pair verbatim and advance by 2 (so valid `\\'` is **never** corrupted into invalid `\'`, unlike naive `str.replace("\\'", "'")`, which breaks `gptgc_detect|D_lit_data|1`).
   - If the next character is `'`, emit `'` (removing the lone invalid JSON backslash), increment `n_repaired`, and advance by 2.
   - If the next character is anything else, copy both characters verbatim and append to `other_invalid_escapes` so `json.loads` still rejects it honestly.
   - Trailing lone `\` at EOF is copied verbatim so `json.loads` still rejects it.
4. Run `json.loads(repaired)` and require `isinstance(arr, list) and len(arr) > 0`. Record `parse_ok_repaired`, `n_parsed_repaired`, `n_valid_items` (dicts containing `{"id", "statement", "code"}`), `n_repaired`, `other_invalid_escapes`, and `error_repaired`.
5. **No hand-editing, no model re-prompting on JSON errors, and no repair of valid JSON escapes** (in particular, `\b` is valid JSON backspace U+0008 and is not rewritten).

**Mandatory side-by-side reporting:**
- **Primary analysis:** `parse_ok_repaired` under `strip_think_fences_plus_lone_json_apos_v1` (so regex-heavy tasks such as `gptgc_detect` do not lose 2/3 of calls solely to Python `\'` escapes inside JSON).
- **Mandatory sensitivity table:** `parse_ok_strict` (zero repair) reported directly alongside `parse_ok_repaired` for every model, with per-model `n_repaired` and `other_invalid_escapes` counts disclosed.
- If `parse_ok_repaired` differs materially from `parse_ok_strict` on any headline verdict (`B-P1`–`B-P6`), both verdicts are reported prominently.

---

## 4. Residualization & Scoring Alignment (Added for Part B Analysis)

Because Part A uncovered both the `TextLengthSanitizer` sparse-feature tie-breaking bug and the `clip=True` binarization sign-flip warning (`src/claim_core.py` lines 211–213):
- Primary pairwise scoring uses **pair-only raw-tie preservation** (`|score_a - score_b| < 1e-12` stays `NaN` after residualization) **with `clip=False`**.
- Legacy `v1` tie-breaking residualization (`clip=True` and `clip=False`) is reported as a separate diagnostic column to quantify the artifact.
- All scoring runs strictly inside the POSIX `sims/sandbox_run.py` subprocess on Linux/WSL/Kaggle (never unsandboxed on Windows).
- `claim_sqrt_ni` results are explicitly disclosed as (a) assuming `cal` and `test` are exchangeable draws from the same population, and (b) designed after observing where `v2.6.2` failed.

---

## 5. Timestamping & External Record

Record the SHA-256 of this file in `PREREGISTRATION_V2_PART_B_AMENDMENT_2.sha256` alongside `sims/partb_json_parser.py` and `tests/test_partb_json_parser.py`, commit to git, and upload to the dated external folder **before** inspecting `gpt-oss-120b`'s failed rows, scoring any Part B hypotheses, or calling `gpt-5.4-nano-2026-03-17`.
