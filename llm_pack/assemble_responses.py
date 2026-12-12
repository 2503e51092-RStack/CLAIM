#!/usr/bin/env python3
"""Build responses.jsonl from replies saved as replies/01.txt ... replies/48.txt (raw model output, unedited).
  python assemble_responses.py --model "exact model name" --temperature 1.0 [--replies replies]
Reports how many replies are missing or not valid JSON arrays of 8 objects; it does not fix or edit anything."""
import argparse, json, os, re
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--temperature", default="null")
ap.add_argument("--replies", default="replies"); ap.add_argument("--out", default="responses.jsonl"); a = ap.parse_args()
P = [json.loads(l) for l in open("prompts.jsonl")]; bad, n = [], 0
with open(a.out, "w") as f:
    for i, p in enumerate(P, 1):
        fp = f"{a.replies}/{i:02d}.txt"
        if not os.path.exists(fp): bad.append((i, "missing")); continue
        txt = open(fp, encoding="utf-8").read()
        t = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip())
        try:
            arr = json.loads(t); ok = isinstance(arr, list) and len(arr) == 8 and all(set(o) == {"id", "statement", "code"} for o in arr)
            if not ok: bad.append((i, "wrong structure"))
        except Exception: bad.append((i, "invalid JSON"))
        temp = None if a.temperature == "null" else float(a.temperature)
        f.write(json.dumps({"job_id": p["job_id"], "response_text": txt, "model": a.model, "temperature": temp}) + "\n"); n += 1
print(f"wrote {n} lines; problems (kept as-is, counted as failures): {bad}")
