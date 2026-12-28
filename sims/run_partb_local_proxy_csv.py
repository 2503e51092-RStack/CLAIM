#!/usr/bin/env python3
"""
Local stateless Kaggle Model Proxy runner with TRUE per-call real-time CSV output.

Uses credentials written by:
  python -m kaggle benchmarks auth --env-file g:\\CLAIM\\work\\.env -y

Guarantees:
- Stateless single-message HTTP POSTs (messages=[{"role": "user", "content": prompt}]):
  cross-call conversation-history bleed is physically impossible.
- Explicitly sends `temperature=1.0` and `seed=int(j["seed"])` (no silent fallback;
  stops immediately if a backend rejects either parameter).
- Flushes BOTH `responses_partb.jsonl` AND `responses_partb.csv` after EVERY single
  completed call (real-time visibility, resumable across restarts).
- Hard HTTP timeout per call (`--timeout`, default 120s).
- Uses sims/partb_json_parser.py (`strip_think_fences_plus_lone_json_apos_v1`) to
  record both strict and repaired parse results verbatim.
- Never prints or logs MODEL_PROXY_API_KEY.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import pathlib
import sys
import time
from typing import Dict, Set

import requests

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sims"))
import partb_json_parser as P

EXPECTED_PROMPTS_SHA256 = "635839f1a7dbafbe5a44404f29332932f353d2441825c4569362bc469258e86b"
CSV_FIELDS = [
    "idx",
    "job_id",
    "task",
    "arm",
    "seed",
    "model_requested",
    "model_returned",
    "http_status",
    "finish_reason",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "latency_ms",
    "elapsed_s",
    "temperature_requested",
    "seed_requested",
    "parse_ok_strict",
    "parse_ok_repaired",
    "n_parsed_strict",
    "n_parsed_repaired",
    "n_repaired",
    "other_invalid_escapes",
    "error_strict",
    "error_repaired",
    "prompt_sha256",
    "started_utc",
    "finished_utc",
]


def load_env(env_path: pathlib.Path) -> Dict[str, str]:
    env: Dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def is_param_rejection(msg: str) -> bool:
    low = msg.lower()
    return any(
        k in low
        for k in (
            "temperature",
            "unsupported param",
            "unknown field",
            "not supported",
            "unexpected keyword",
            "seed",
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Proxy model slug (e.g. openai/gpt-oss-120b)")
    ap.add_argument("--prompts", type=pathlib.Path, default=ROOT / "work" / "llm_pack_v2" / "prompts_v2.jsonl")
    ap.add_argument("--env-file", type=pathlib.Path, default=ROOT / "work" / ".env")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--max-retries", type=int, default=2)
    args = ap.parse_args()

    raw_bytes = args.prompts.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != EXPECTED_PROMPTS_SHA256:
        raise ValueError(f"prompts SHA-256 mismatch: {actual_sha} != {EXPECTED_PROMPTS_SHA256}")
    jobs = [json.loads(l) for l in raw_bytes.decode("utf-8").splitlines() if l.strip()]

    env = load_env(args.env_file)
    base_url = env["MODEL_PROXY_URL"].rstrip("/")
    api_key = env["MODEL_PROXY_API_KEY"]
    if base_url.endswith("/openapi"):
        endpoint = f"{base_url}/chat/completions"
    else:
        endpoint = f"{base_url}/openapi/chat/completions"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / "responses_partb.jsonl"
    csv_path = args.out_dir / "responses_partb.csv"
    meta_path = args.out_dir / "responses_partb_meta.json"

    # Resume support: skip jobs already recorded with http_status == 200
    done_ids: Set[str] = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("http_status") == 200:
                done_ids.add(rec["job_id"])

    csv_exists = csv_path.exists() and csv_path.stat().st_size > 0
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    started_run = datetime.datetime.now(datetime.timezone.utc).isoformat()
    print(
        f"[local-proxy] model={args.model} endpoint={endpoint} temp={args.temperature} "
        f"n_jobs={len(jobs)} resuming_skip={len(done_ids)} out={csv_path}",
        flush=True,
    )

    with jsonl_path.open("a", encoding="utf-8") as jf, csv_path.open("a", encoding="utf-8", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=CSV_FIELDS)
        if not csv_exists:
            writer.writeheader()
            cf.flush()

        for idx, j in enumerate(jobs, 1):
            if j["job_id"] in done_ids:
                continue

            api_seed = int(j["seed"])
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": j["prompt"]}],
                "temperature": args.temperature,
                "seed": api_seed,
            }
            t_start = datetime.datetime.now(datetime.timezone.utc).isoformat()
            t0 = time.monotonic()
            http_status = 0
            resp_raw = ""
            model_ret = ""
            finish_reason = ""
            usage = {}
            call_err = None
            response_id = ""
            fatal_param = False

            for attempt in range(args.max_retries):
                try:
                    r = requests.post(endpoint, headers=headers, json=payload, timeout=args.timeout)
                    http_status = r.status_code
                    if r.status_code == 200:
                        data = r.json()
                        ch = (data.get("choices") or [{}])[0]
                        msg = ch.get("message") or {}
                        resp_raw = msg.get("content") or ""
                        finish_reason = str(ch.get("finish_reason") or "")
                        model_ret = str(data.get("model") or "")
                        usage = data.get("usage") or {}
                        response_id = str(data.get("id") or "")
                        call_err = None
                        break
                    call_err = f"HTTP {r.status_code}: {r.text[:400]}"
                    if r.status_code in (400, 404, 422) and is_param_rejection(r.text):
                        fatal_param = True
                        break
                    if r.status_code in (401, 403):
                        fatal_param = True
                        break
                except Exception as exc:
                    call_err = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < args.max_retries:
                    time.sleep(3 * (attempt + 1))

            elapsed_s = round(time.monotonic() - t0, 4)
            t_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
            prompt_sha = hashlib.sha256(j["prompt"].encode("utf-8")).hexdigest()

            cost_obj = usage.get("cost") or {}
            ci = cost_obj.get("input_tokens_cost_nanodollars") or 0
            co = cost_obj.get("output_tokens_cost_nanodollars") or 0
            cost_usd = round((ci + co) / 1e9, 8) if (ci or co) else None
            in_tok = usage.get("prompt_tokens")
            out_tok = usage.get("completion_tokens")
            lat_ms = usage.get("total_backend_latency_ms")

            if call_err is None:
                _, pstat = P.parse_partb_response(resp_raw)
            else:
                pstat = {
                    "parser_rule": P.PARSER_RULE_ID,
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
                }

            rec = {
                "job_id": j["job_id"],
                "task": j["task"],
                "arm": j["arm"],
                "seed": api_seed,
                "prompt_seed_label": api_seed,
                "prompt_sha256": prompt_sha,
                "model": model_ret or args.model,
                "model_slug_requested": args.model,
                "response_id": response_id,
                "http_status": http_status,
                "finish_reason": finish_reason,
                "requested_kwargs": {"temperature": args.temperature, "seed": api_seed},
                "kbench_meta": {
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "input_tokens_cost_nanodollars": ci,
                    "output_tokens_cost_nanodollars": co,
                    "total_backend_latency_ms": lat_ms,
                    "temperature_sent": args.temperature,
                    "seed_sent": api_seed,
                },
                "isolated_chat": True,
                "transport": "local_kaggle_model_proxy_openapi",
                "started_utc": t_start,
                "finished_utc": t_end,
                "elapsed_s": elapsed_s,
                "response_raw": resp_raw,
                **pstat,
            }
            jf.write(json.dumps(rec, ensure_ascii=True) + "\n")
            jf.flush()

            writer.writerow({
                "idx": idx,
                "job_id": rec["job_id"],
                "task": rec["task"],
                "arm": rec["arm"],
                "seed": api_seed,
                "model_requested": args.model,
                "model_returned": model_ret,
                "http_status": http_status,
                "finish_reason": finish_reason,
                "input_tokens": in_tok if in_tok is not None else "",
                "output_tokens": out_tok if out_tok is not None else "",
                "cost_usd": cost_usd if cost_usd is not None else "",
                "latency_ms": lat_ms if lat_ms is not None else "",
                "elapsed_s": elapsed_s,
                "temperature_requested": args.temperature,
                "seed_requested": api_seed,
                "parse_ok_strict": rec["parse_ok_strict"],
                "parse_ok_repaired": rec["parse_ok_repaired"],
                "n_parsed_strict": rec["n_parsed_strict"],
                "n_parsed_repaired": rec["n_parsed_repaired"],
                "n_repaired": rec["n_repaired"],
                "other_invalid_escapes": ";".join(rec["other_invalid_escapes"] or []),
                "error_strict": rec["error_strict"] or "",
                "error_repaired": rec["error_repaired"] or "",
                "prompt_sha256": prompt_sha,
                "started_utc": t_start,
                "finished_utc": t_end,
            })
            cf.flush()

            print(
                f"[{idx:2d}/{len(jobs)}] {j['job_id']:28s} http={http_status} "
                f"in={in_tok} out={out_tok} ${cost_usd} {elapsed_s:.1f}s "
                f"strict={rec['parse_ok_strict']} rep={rec['parse_ok_repaired']}(fix={rec['n_repaired']})",
                flush=True,
            )
            if fatal_param:
                raise SystemExit(f"FATAL error (no fallback): {call_err}")

    # Recompute meta across entire JSONL (including resumed rows)
    latest: Dict[str, dict] = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            latest[rec["job_id"]] = rec
    all_recs = list(latest.values())
    tot_in = sum((r.get("kbench_meta") or {}).get("input_tokens") or 0 for r in all_recs)
    tot_out = sum((r.get("kbench_meta") or {}).get("output_tokens") or 0 for r in all_recs)
    tot_nd = sum(
        ((r.get("kbench_meta") or {}).get("input_tokens_cost_nanodollars") or 0)
        + ((r.get("kbench_meta") or {}).get("output_tokens_cost_nanodollars") or 0)
        for r in all_recs
    )
    meta = {
        "runner": "sims/run_partb_local_proxy_csv.py",
        "transport": "local_kaggle_model_proxy_openapi",
        "isolated_chat_per_call": True,
        "model_slug_requested": args.model,
        "endpoint": endpoint,
        "temperature_requested": args.temperature,
        "seed_mode": "prompt_seed",
        "parser_rule": P.PARSER_RULE_ID,
        "prompts_sha256": actual_sha,
        "started_utc": started_run,
        "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_jobs": len(jobs),
        "n_recorded": len(all_recs),
        "valid_calls_strict": sum(1 for r in all_recs if r.get("parse_ok_strict")),
        "valid_calls_repaired": sum(1 for r in all_recs if r.get("parse_ok_repaired")),
        "total_parsed_hyps_strict": sum(r.get("n_parsed_strict", 0) for r in all_recs if r.get("parse_ok_strict")),
        "total_parsed_hyps_repaired": sum(r.get("n_parsed_repaired", 0) for r in all_recs if r.get("parse_ok_repaired")),
        "total_repaired_escapes": sum(r.get("n_repaired", 0) for r in all_recs),
        "total_input_tokens": tot_in,
        "total_output_tokens": tot_out,
        "total_cost_usd": round(tot_nd / 1e9, 6),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[local-proxy] DONE meta={json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
