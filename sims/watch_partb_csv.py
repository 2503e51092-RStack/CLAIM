#!/usr/bin/env python3
"""
Real-time local CSV logger & JSONL-to-CSV exporter for Kaggle Benchmarks runs.

Why this exists:
- Remote `kaggle benchmarks tasks push/run` executes inside Kaggle's ephemeral
  cloud container via Papermill/nbconvert. Kaggle's API only exposes output
  files (`responses_partb.jsonl`, `responses_partb_meta.json`) AFTER a model
  run reaches COMPLETED, so `kaggle` CLI cannot stream remote per-row CSV
  mid-run.
- This watcher logs every status transition to a flushed CSV in real time, and
  immediately downloads + converts `responses_partb.jsonl` -> `responses_partb.csv`
  as soon as each model completes.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import pathlib
import re
import subprocess
import sys
import time
from typing import Dict, List, Set

CSV_FIELDS = [
    "job_id",
    "task",
    "arm",
    "seed",
    "model",
    "isolated_chat",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "latency_ms",
    "elapsed_s",
    "meta_temperature",
    "meta_seed",
    "meta_reasoning",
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


def parse_status_output(text: str) -> List[Dict[str, str]]:
    """Parse model rows from `kaggle benchmarks tasks status <task>` stdout."""
    rows = []
    in_table = False
    for line in text.splitlines():
        if line.startswith("───"):
            in_table = True
            continue
        if not in_table:
            continue
        if not line.strip() or line.startswith("Errors:") or line.startswith("View logs:"):
            break
        parts = re.split(r"\s{2,}", line.strip())
        if len(parts) >= 2:
            rows.append({
                "model": parts[0],
                "status": parts[1],
                "started": parts[2] if len(parts) > 2 else "",
                "ended": parts[3] if len(parts) > 3 else "",
            })
    return rows


def jsonl_to_csv(jsonl_path: pathlib.Path, csv_path: pathlib.Path) -> int:
    """Convert downloaded responses_partb.jsonl into flat row-level CSV."""
    rows_written = 0
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            km = r.get("kbench_meta") or {}
            ci = km.get("input_tokens_cost_nanodollars") or 0
            co = km.get("output_tokens_cost_nanodollars") or 0
            writer.writerow({
                "job_id": r.get("job_id", ""),
                "task": r.get("task", ""),
                "arm": r.get("arm", ""),
                "seed": r.get("seed", ""),
                "model": r.get("model", ""),
                "isolated_chat": r.get("isolated_chat", ""),
                "input_tokens": km.get("input_tokens", ""),
                "output_tokens": km.get("output_tokens", ""),
                "cost_usd": round((ci + co) / 1e9, 8) if (ci or co) else "",
                "latency_ms": km.get("total_backend_latency_ms", ""),
                "elapsed_s": r.get("elapsed_s", ""),
                "meta_temperature": km.get("temperature", ""),
                "meta_seed": km.get("seed", ""),
                "meta_reasoning": km.get("reasoning", ""),
                "parse_ok_strict": r.get("parse_ok_strict", ""),
                "parse_ok_repaired": r.get("parse_ok_repaired", ""),
                "n_parsed_strict": r.get("n_parsed_strict", ""),
                "n_parsed_repaired": r.get("n_parsed_repaired", ""),
                "n_repaired": r.get("n_repaired", ""),
                "other_invalid_escapes": ";".join(r.get("other_invalid_escapes") or []),
                "error_strict": r.get("error_strict", ""),
                "error_repaired": r.get("error_repaired", ""),
                "prompt_sha256": r.get("prompt_sha256", ""),
                "started_utc": r.get("started_utc", ""),
                "finished_utc": r.get("finished_utc", ""),
            })
            f.flush()
            rows_written += 1
    return rows_written


def append_status_csv(status_csv: pathlib.Path, task: str, rows: List[Dict[str, str]]) -> None:
    status_csv.parent.mkdir(parents=True, exist_ok=True)
    exists = status_csv.exists()
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with status_csv.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(["polled_utc", "task", "model", "status", "started", "ended"])
        for row in rows:
            w.writerow([ts, task, row["model"], row["status"], row["started"], row["ended"]])
        f.flush()


def download_and_convert(task: str, model: str, out_root: pathlib.Path) -> List[pathlib.Path]:
    dest = out_root / task / model
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-u", "-m", "kaggle", "benchmarks", "tasks", "download", task, "-m", model, "-o", str(dest), "-f"],
        check=True,
    )
    exported: List[pathlib.Path] = []
    for jf in dest.rglob("responses_partb.jsonl"):
        cf = jf.with_suffix(".csv")
        n = jsonl_to_csv(jf, cf)
        print(f"[watch] Exported {n} rows -> {cf}", flush=True)
        exported.append(cf)
    return exported


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pw = sub.add_parser("watch")
    pw.add_argument("task")
    pw.add_argument("--status-csv", type=pathlib.Path, default=pathlib.Path("work/partb_live_status.csv"))
    pw.add_argument("--out-root", type=pathlib.Path, default=pathlib.Path("work/responses_v2"))
    pw.add_argument("--interval", type=int, default=30)
    pw.add_argument("--once", action="store_true")

    pc = sub.add_parser("convert")
    pc.add_argument("--jsonl", type=pathlib.Path, required=True)
    pc.add_argument("--csv", type=pathlib.Path, required=True)

    args = ap.parse_args()
    if args.cmd == "convert":
        n = jsonl_to_csv(args.jsonl, args.csv)
        print(f"Exported {n} rows -> {args.csv}")
        return

    downloaded: Set[str] = set()
    while True:
        res = subprocess.run(
            [sys.executable, "-u", "-m", "kaggle", "benchmarks", "tasks", "status", args.task],
            capture_output=True, text=True,
        )
        rows = parse_status_output(res.stdout)
        if rows:
            append_status_csv(args.status_csv, args.task, rows)
            summary = ", ".join(f"{r['model']}={r['status']}" for r in rows)
            print(f"[watch] {datetime.datetime.now(datetime.timezone.utc).isoformat()} {summary}", flush=True)
            for r in rows:
                if r["status"].upper() == "COMPLETED" and r["model"] not in downloaded:
                    download_and_convert(args.task, r["model"], args.out_root)
                    downloaded.add(r["model"])
            if args.once or all(r["status"].upper() in ("COMPLETED", "ERRORED", "FAILED") for r in rows):
                break
        else:
            print(f"[watch] no rows parsed (rc={res.returncode}): {res.stderr.strip()}", flush=True)
            if args.once:
                break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
