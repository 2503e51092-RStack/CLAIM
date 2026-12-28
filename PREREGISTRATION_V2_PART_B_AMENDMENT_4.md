# Pre-registration v2 — Part B Amendment #4 (Local Model Proxy Transport & Google Slot Swap)

**Status:** **FROZEN (2026-12-23, external Drive timestamp recorded prior to calling Google model)**
**Parent documents (left unmodified):**
- `PREREGISTRATION_V2.md` (Part A) — SHA-256 `9a59a291d8fbb54173aaa29651f598acba713e8a3910c7df0b89167971d43c7d`
- `PREREGISTRATION_V2_PART_B.md` (original) — SHA-256 `0b8caa23d3ce1b2c69d7b0eddf26db917bce29677ab0a30d6d5e7627e7ff8339`
- `PREREGISTRATION_V2_PART_B.md` (Amendment #1) — SHA-256 `fd77b9cc4e602fb74f98ecd1555556da5df17a0fd999ae440c4f372480a5c729`
- `PREREGISTRATION_V2_PART_B_AMENDMENT_2.md` — SHA-256 `522f7afb9bd0153110caa8ef7ce3e26f439a1413422c9a1cca3dd25ebbdb7a09`
- `PREREGISTRATION_V2_PART_B_AMENDMENT_3.md` — SHA-256 `25d49b8747f79dbf5fa0a6e5cc8bc3094742dbcdf596601136f5fd9b0deee4d9`
- `prompts_v2.jsonl` — SHA-256 `635839f1a7dbafbe5a44404f29332932f353d2441825c4569362bc469258e86b` (`48` jobs)

---

## 1. Chronology & Reason for Amendment

1. Remote Kaggle Benchmarks task runs `claim-v2-partb-gen-priv-iso` (`v1`, stopped at `51m44s`), `v2` (stopped at `8m22s`), and `v3` (`120s` `SIGALRM`, still `RUNNING` past `44m` with zero flushed cell output) failed to complete reliably inside remote containers, and remote `kaggle` CLI exposes outputs only upon completion (preventing real-time CSV logging).
2. We switched execution to Kaggle's official local Model Proxy credentials (`kaggle benchmarks auth --env-file work/.env`), sending **stateless single-message HTTP requests** (`temperature=1.0`, `seed=int(j["seed"])`, `120s` timeout, real-time per-row JSONL + CSV flush) via `sims/run_partb_local_proxy_csv.py`.
3. Two cross-family models completed cleanly under Amendment #3 parameters (**zero hypotheses executed or scored yet**):
   - **`openai/gpt-oss-120b`:** `48/48` HTTP 200, `97,918` in / `101,290` out, `$0.045277`, `45/48` strict = `45/48` repaired (`360` hyps, `343` unique ASTs, `0` bleed).
   - **`openai/gpt-5.4-nano-2026-03-17`:** `48/48` HTTP 200, `94,942` in / `129,123` out, `$0.180392`, `42/48` strict (`336` hyps) / **`44/48` repaired (`352` hyps, `2` `\'` fixes, `352` unique ASTs, `0` bleed)**.
4. On the local `mp-staging` Model Proxy, `google/gemini-3.8-flash` returns **`HTTP 404`** on both `/openapi/chat/completions` and `/genai/v1beta/models/...:generateContent`. Available Google models on `/genai` include `google/gemini-3.6-flash` (`$0.75/$3.75`) and `google/gemini-3.5-flash-lite` (`$0.30/$2.50`, `0` thoughts overhead in smoke test).

## 2. Locked Change

- **Transport:** Local Kaggle Model Proxy HTTP (`sims/run_partb_local_proxy_csv.py` for OpenAI-compatible `/openapi/chat/completions`; `sims/run_partb_local_genai_csv.py` for Google GenAI `/genai/v1beta/models/...:generateContent`).
- **Google model slot:** Swap `google/gemini-3.8-flash` → **`google/gemini-3.5-flash-lite`** (least-cost/fastest Gemini available on `/genai`, distinct from v1's Gemini 3.5 Flash).
- **Unchanged invariants:** Identical `prompts_v2.jsonl` (`635839f1...`), identical `temperature=1.0`, `seed=int(j["seed"])` (no silent fallback), identical deterministic parser (`strip_think_fences_plus_lone_json_apos_v1`, reporting strict and repaired side by side), identical POSIX sandbox scoring and pair-only tie-preserving `clip=False` residualization (Amendment #2 §3–§4).
- **Final 3-model Part B panel:** `openai/gpt-oss-120b` (open-weight), `openai/gpt-5.4-nano-2026-03-17` (OpenAI), `google/gemini-3.5-flash-lite` (Google).
- **Timing note:** This amendment is hashed and uploaded to Google Drive **before** sending any Part B prompt to `google/gemini-3.5-flash-lite` and **before** executing or scoring any Part B hypothesis from any model.
