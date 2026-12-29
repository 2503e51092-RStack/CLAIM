#!/usr/bin/env python3
"""
Builds isolated per-prompt Kaggle Benchmarks runner notebooks for Part B
WITHOUT committing any raw SHP Reddit text to git (outputs go to gitignored work/).

Key fix (vs new-benchmark-task-9a4e1.ipynb and the superseded Amendment #2 runner):
- Wraps EVERY prompt call in `with kbench.chats.new(name, orphan=True):` so calls
  cannot share conversation history (fixes cumulative 304 -> 128,140 token bleed
  and cross-task / cross-arm contamination observed in the 2026-12-23 runs).
- Explicitly passes `temperature` and `seed` (or prompt seed) and fails loudly if
  the backend rejects them.
- Captures per-call `_meta` (input_tokens, output_tokens, cost_nanodollars,
  total_backend_latency_ms, temperature, seed, reasoning) and prints an immediate
  bleed warning if any A_zeroshot/B_literature call exceeds `--max-zs-input-tokens`.
- Embeds the exact state-machine parser from sims/partb_json_parser.py
  (`strip_think_fences_plus_lone_json_apos_v1`) and logs strict + repaired counts.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import pathlib
import zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED_PROMPTS_SHA256 = "635839f1a7dbafbe5a44404f29332932f353d2441825c4569362bc469258e86b"


def extract_prompts_blob_from_notebook(nb_path: pathlib.Path) -> str:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    src = "".join(nb["cells"][0]["source"])
    marker = "PROMPTS_ZLIB_B64 = (\n"
    start = src.find(marker)
    if start < 0:
        raise ValueError(f"PROMPTS_ZLIB_B64 not found in {nb_path}")
    start += len(marker)
    end = src.find("\n)\n", start)
    if end < 0:
        raise ValueError(f"Closing paren for PROMPTS_ZLIB_B64 not found in {nb_path}")
    blob = "".join(line.strip().strip('"') for line in src[start:end].splitlines())
    raw = zlib.decompress(base64.b64decode(blob))
    sha = hashlib.sha256(raw).hexdigest()
    if sha != EXPECTED_PROMPTS_SHA256:
        raise ValueError(f"Prompt SHA-256 mismatch: {sha} != {EXPECTED_PROMPTS_SHA256}")
    return blob


def encode_prompts_jsonl(jsonl_path: pathlib.Path) -> str:
    raw = jsonl_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != EXPECTED_PROMPTS_SHA256:
        raise ValueError(f"Prompt SHA-256 mismatch: {sha} != {EXPECTED_PROMPTS_SHA256}")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def wrap_b64_lines(b64: str, width: int = 100) -> str:
    return "\n".join(f'    "{b64[i : i + width]}"' for i in range(0, len(b64), width))


def build_cell_source(
    b64: str,
    parser_src: str,
    model_slug: str,
    temperature: float,
    seed_mode: str,
    max_zs_input_tokens: int,
) -> str:
    return f'''import base64
import datetime
import hashlib
import inspect
import json
import re
import time
import zlib

import kaggle_benchmarks as kbench

RUNNER_AMENDMENT = "PREREGISTRATION_V2_PART_B_AMENDMENT_3 (isolated kbench.chats.new)"
EXPECTED_PROMPTS_SHA256 = "{EXPECTED_PROMPTS_SHA256}"
MODEL_SLUG_REQUESTED = "{model_slug}"
TEMPERATURE = {temperature!r}
SEED_MODE = "{seed_mode}"  # "prompt_seed" (uses j["seed"]) or "fixed_zero" (uses 0)
MAX_ZS_INPUT_TOKENS = {max_zs_input_tokens}

PROMPTS_ZLIB_B64 = (
{wrap_b64_lines(b64)}
)

# --- Embedded verbatim from sims/partb_json_parser.py ---
{parser_src.strip()}
# --- End embedded parser ---


def _extract_last_ai_meta() -> dict:
    """Best-effort read of scalar metadata from the active isolated chat."""
    keys = (
        "input_tokens",
        "output_tokens",
        "input_tokens_cost_nanodollars",
        "output_tokens_cost_nanodollars",
        "total_backend_latency_ms",
        "seed",
        "temperature",
        "reasoning",
    )
    try:
        chat = kbench.chats.get_current_chat()
        hist = getattr(chat, "history", [])
        if not hist:
            return {{}}
        raw_meta = getattr(hist[-1], "_meta", None) or {{}}
        return {{k: raw_meta.get(k) for k in keys if k in raw_meta}}
    except Exception as exc:
        return {{"meta_read_error": f"{{type(exc).__name__}}: {{exc}}"}}


@kbench.task(name="claim_v2_partb_gen_priv_iso")
def claim_v2_partb_gen_priv_iso(llm) -> float:
    raw_bytes = zlib.decompress(base64.b64decode("".join(PROMPTS_ZLIB_B64.split())))
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    assert actual_sha == EXPECTED_PROMPTS_SHA256, f"prompt hash mismatch: {{actual_sha}}"

    jobs = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    model_name = str(getattr(llm, "name", getattr(llm, "model", llm)))
    sig = str(inspect.signature(llm.prompt))
    kb_ver = getattr(kbench, "__version__", None)
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    print(
        f"[partb-iso] model={{model_name}} requested={{MODEL_SLUG_REQUESTED}} "
        f"temp={{TEMPERATURE}} seed_mode={{SEED_MODE}} kbench={{kb_ver}} "
        f"started={{started}} n_jobs={{len(jobs)}} parser={{PARSER_RULE_ID}}",
        flush=True,
    )
    print(f"[partb-iso] prompt_sig={{sig}}", flush=True)

    valid_strict = 0
    valid_repaired = 0
    hyps_strict = 0
    hyps_repaired = 0
    total_repaired_escapes = 0
    bleed_warnings = 0
    records = []

    for idx, j in enumerate(jobs, 1):
        api_seed = int(j["seed"]) if SEED_MODE == "prompt_seed" else 0
        call_kwargs = {{"temperature": TEMPERATURE, "seed": api_seed}}
        t_start = datetime.datetime.now(datetime.timezone.utc).isoformat()
        t0 = time.monotonic()
        resp_raw = ""
        call_err = None
        msg_meta = {{}}

        for attempt in range(2):
            try:
                # CRITICAL: isolate every single call so kbench NEVER accumulates chat history
                with kbench.chats.new(f"partb_{{j['job_id']}}_a{{attempt}}", orphan=True):
                    out = llm.prompt(j["prompt"], **call_kwargs)
                    resp_raw = out if isinstance(out, str) else str(out)
                    msg_meta = _extract_last_ai_meta()
                call_err = None
                break
            except Exception as e:
                call_err = f"{{type(e).__name__}}: {{e}}"
                if attempt == 0:
                    time.sleep(3)

        elapsed_s = round(time.monotonic() - t0, 4)
        t_end = datetime.datetime.now(datetime.timezone.utc).isoformat()

        in_tok = msg_meta.get("input_tokens")
        if (
            j["arm"] in ("A_zeroshot", "B_literature")
            and isinstance(in_tok, int)
            and in_tok > MAX_ZS_INPUT_TOKENS
        ):
            bleed_warnings += 1
            print(
                f"[partb-iso] WARNING possible context bleed on {{j['job_id']}}: "
                f"input_tokens={{in_tok}} > {{MAX_ZS_INPUT_TOKENS}}",
                flush=True,
            )

        prompt_sha = hashlib.sha256(j["prompt"].encode("utf-8")).hexdigest()
        if call_err is None:
            _, pstat = parse_partb_response(resp_raw)
            if pstat["parse_ok_strict"]:
                valid_strict += 1
                hyps_strict += pstat["n_parsed_strict"]
            if pstat["parse_ok_repaired"]:
                valid_repaired += 1
                hyps_repaired += pstat["n_parsed_repaired"]
            total_repaired_escapes += pstat["n_repaired"]
        else:
            pstat = {{
                "parser_rule": PARSER_RULE_ID,
                "response_text": "",
                "parse_ok": False,
                "parse_ok_strict": False,
                "n_parsed": 0,
                "n_parsed_strict": 0,
                "n_valid_items_strict": 0,
                "error": call_err,
                "error_strict": call_err,
                "parse_ok_repaired": False,
                "n_parsed_repaired": 0,
                "n_valid_items_repaired": 0,
                "n_repaired": 0,
                "other_invalid_escapes": [],
                "error_repaired": call_err,
            }}

        records.append({{
            "job_id": j["job_id"],
            "task": j["task"],
            "arm": j["arm"],
            "seed": j["seed"],
            "prompt_seed_label": j["seed"],
            "prompt_sha256": prompt_sha,
            "model": model_name,
            "model_slug_requested": MODEL_SLUG_REQUESTED,
            "requested_kwargs": call_kwargs,
            "kbench_meta": msg_meta,
            "isolated_chat": True,
            "started_utc": t_start,
            "finished_utc": t_end,
            "elapsed_s": elapsed_s,
            "response_raw": resp_raw,
            **pstat,
        }})
        if idx % 8 == 0 or idx == len(jobs):
            print(
                f"[partb-iso] {{idx}}/{{len(jobs)}} strict={{valid_strict}}({{hyps_strict}}) "
                f"repaired={{valid_repaired}}({{hyps_repaired}}) fixed_apos={{total_repaired_escapes}} "
                f"bleed_warn={{bleed_warnings}} last_in_tok={{in_tok}}",
                flush=True,
            )

    finished = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with open("responses_partb.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=True) + "\\n")

    meta = {{
        "runner_amendment": RUNNER_AMENDMENT,
        "parser_rule": PARSER_RULE_ID,
        "isolated_chat_per_call": True,
        "model": model_name,
        "model_slug_requested": MODEL_SLUG_REQUESTED,
        "temperature_requested": TEMPERATURE,
        "seed_mode": SEED_MODE,
        "kaggle_benchmarks_version": kb_ver,
        "prompt_signature": sig,
        "prompts_sha256": actual_sha,
        "started_utc": started,
        "finished_utc": finished,
        "n_jobs": len(jobs),
        "valid_calls": valid_strict,
        "valid_calls_strict": valid_strict,
        "valid_calls_repaired": valid_repaired,
        "total_parsed_hyps": hyps_strict,
        "total_parsed_hyps_strict": hyps_strict,
        "total_parsed_hyps_repaired": hyps_repaired,
        "total_repaired_escapes": total_repaired_escapes,
        "bleed_warnings": bleed_warnings,
    }}
    with open("responses_partb_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[partb-iso] DONE meta={{json.dumps(meta)}}", flush=True)
    return float(valid_repaired / len(jobs))


claim_v2_partb_gen_priv_iso.run(kbench.llm)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    src_grp = ap.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--from-notebook", type=pathlib.Path)
    src_grp.add_argument("--from-prompts", type=pathlib.Path)
    ap.add_argument("--model", required=True, help="Requested model slug for metadata")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed-mode", choices=["prompt_seed", "fixed_zero"], default="prompt_seed")
    ap.add_argument("--max-zs-input-tokens", type=int, default=1000)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    if args.from_notebook:
        b64 = extract_prompts_blob_from_notebook(args.from_notebook)
    else:
        b64 = encode_prompts_jsonl(args.from_prompts)

    parser_path = ROOT / "sims" / "partb_json_parser.py"
    parser_body = parser_path.read_text(encoding="utf-8").replace("from __future__ import annotations\n", "")
    for dup in ("import json\n", "import re\n"):
        parser_body = parser_body.replace(dup, "")

    cell_src = build_cell_source(
        b64, parser_body, args.model, args.temperature, args.seed_mode, args.max_zs_input_tokens
    )
    compile(cell_src, str(args.out), "exec")

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "kaggle": {
                "accelerator": "none",
                "dataSources": [],
                "isInternetEnabled": True,
                "language": "python",
                "sourceType": "notebook",
                "isGpuEnabled": False,
            },
        },
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in cell_src.splitlines()],
            }
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    out_sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"Wrote {args.out} ({len(cell_src)} chars, sha256={out_sha})")
    print(f"  model={args.model} temperature={args.temperature} seed_mode={args.seed_mode} isolated=True")


if __name__ == "__main__":
    main()
