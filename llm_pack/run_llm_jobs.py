#!/usr/bin/env python3
"""Optional runner (UNTESTED here: no API access in my sandbox). Sends each prompt in prompts.jsonl to a
Gemini model via the google-genai SDK and appends to responses.jsonl. Resumable; one retry on API error.
  pip install google-genai
  export GEMINI_API_KEY=...
  python run_llm_jobs.py --model <exact model name you are using> [--temperature 1.0]
If you prefer the chat UI: paste each `prompt`, save the raw reply as {"job_id":..., "response_text":..., "model":..., "temperature":...}
lines in responses.jsonl. Use the SAME model and temperature for all 48 jobs. Do not edit replies."""
import argparse, json, os, time
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--prompts", default="prompts.jsonl"); ap.add_argument("--out", default="responses.jsonl")
a = ap.parse_args()
from google import genai
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
done = set()
if os.path.exists(a.out):
    done = {json.loads(l)["job_id"] for l in open(a.out)}
for line in open(a.prompts):
    job = json.loads(line)
    if job["job_id"] in done:
        continue
    for attempt in range(2):
        try:
            r = client.models.generate_content(model=a.model, contents=job["prompt"],
                config={"temperature": a.temperature, "response_mime_type": "application/json"})
            rec = {"job_id": job["job_id"], "response_text": r.text, "model": a.model, "temperature": a.temperature}
            open(a.out, "a").write(json.dumps(rec) + "\n"); print("ok", job["job_id"]); break
        except Exception as e:
            print("error", job["job_id"], str(e)[:120]); time.sleep(5)
