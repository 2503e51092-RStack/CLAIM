# %%
"""Stage 4 Kaggle Notebook Runner — CLAIM v2 Part B POSIX Sandbox & Analysis.

IMPORTANT PRIVACY & PROTOCOL SETTINGS (Kaggle Notebook UI):
1. Visibility: MUST BE **PRIVATE** (never publish raw SHP Reddit text).
2. Accelerator: **None (CPU)** — 4 vCPUs, 30 GB RAM, 12h session limit.
3. Internet: **ON** (to fetch pinned HF datasets into ephemeral /tmp).
4. Input Dataset (Private): Upload a private Kaggle Dataset (`claim-v2-stage4-inputs`)
   containing ONLY:
     - `repo/` (branch `v2-paper` + `sims/v2_partb_analyze.py`, `sims/partb_json_parser.py`,
       `sims/sandbox_run.py`, `sims/hb_loader.py`, `src/claim_v270.py`)
     - `responses/local_gpt_oss_120b/responses_partb.jsonl`
     - `responses/local_gpt_5_4_nano/responses_partb.jsonl`
     - `responses/local_gemini_3_5_flash_lite/responses_partb.jsonl`
   DO NOT upload `work/.env` or any API keys (Stage 4 is 100% offline scoring).
"""

# %% [Cell 1] Environment, Paths & Frozen SHA-256 Verification
import hashlib
import json
import os
import pathlib
import resource
import shutil
import subprocess
import sys
import tempfile
import zipfile

INPUT_ROOT = pathlib.Path("/kaggle/input/claim-v2-stage4-inputs")
WORK_DIR = pathlib.Path("/tmp/claim_stage4_work")          # Ephemeral (never exported)
DATA_ROOT = pathlib.Path("/tmp/claim_stage4_data/real")    # HypoBench JSONs (never exported)
SHP_DIR = pathlib.Path("/tmp/claim_stage4_data/shp")       # SHP parquets (never exported)
OUT_DIR = pathlib.Path("/kaggle/working/stage4_outputs")   # Aggregate CSVs + manifest ONLY

for d in (WORK_DIR, DATA_ROOT, SHP_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

EXPECTED_HASHES = {
    "src/claim_core.py": "c630e0b948ba47a310edd088229f85805b3b4ee7ab7c7000d140cc136d914c28",
    "src/claim_fast.py": "ebe2a67ef6e0d33ab8365763df3e87673bb8e9983f056d7286ac8cbbc616c8b4",
    "src/claim_cli.py": "030b6aa56d6df62adc257a0b477c268be789c1fd8171068474547cfdd3cc124a",
    "sims/partb_json_parser.py": "b23d7aaf30ac02794b70ac991097515bc5de1fbfe94a306b3c6e655bbef76b03",
}

EXPECTED_RESPONSE_HASHES = {
    "gpt-oss-120b": "0394e508380ac666d7b3a238c8620237e546278c9655994615db736c33fe124f",
    "gpt-5.4-nano": "5683f0a4f57e8ce97d3da571a5f9d8e96010cae8bdbf7be439ec278bd0684cdc",
    "gemini-3.5-flash-lite": "f87be8e5c4820f88b41297ff99ea4dc2a07a8ed16edcaf0b3c0cfa31aff248a5",
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


REPO_DIR = WORK_DIR / "repo"
if REPO_DIR.exists():
    shutil.rmtree(REPO_DIR)
shutil.copytree(INPUT_ROOT / "repo", REPO_DIR)

for rel_path, expected in EXPECTED_HASHES.items():
    p = REPO_DIR / rel_path
    assert p.exists(), f"Missing required file: {p}"
    actual = sha256_file(p)
    assert actual == expected, f"SHA-256 mismatch for {rel_path}: {actual} != {expected}"
    print(f"[OK] {rel_path}: {actual[:12]}...")

resp_by_sha = {sha256_file(p): p for p in (INPUT_ROOT / "responses").rglob("responses_partb.jsonl")}
MODEL_RESPONSES = {}
for slug, expected_sha in EXPECTED_RESPONSE_HASHES.items():
    assert expected_sha in resp_by_sha, f"Missing response JSONL for {slug} (sha={expected_sha[:12]})"
    MODEL_RESPONSES[slug] = resp_by_sha[expected_sha]
    print(f"[OK] {slug}: {MODEL_RESPONSES[slug]} ({expected_sha[:12]}...)")

assert not list(INPUT_ROOT.rglob("*.env")), "SECURITY STOP: Found .env file in Kaggle input dataset!"
print("Python:", sys.version.split()[0], "| POSIX resource OK:", hasattr(resource, "RLIMIT_AS"))

# %% [Cell 2] POSIX Sandbox Smoke Test (`sims/sandbox_run.py`)
sandbox_py = REPO_DIR / "sims" / "sandbox_run.py"
assert sandbox_py.exists(), f"Missing {sandbox_py}"

with tempfile.TemporaryDirectory(dir=WORK_DIR) as td:
    td_path = pathlib.Path(td)
    texts_p = td_path / "texts.json"
    texts_p.write_text(json.dumps(["hello world", "a b c d"]), encoding="utf-8")

    good_code = td_path / "good.py"
    good_code.write_text("def score(text): return float(len(text.split()))\n", encoding="utf-8")
    r_ok = subprocess.run([sys.executable, str(sandbox_py), str(good_code), str(texts_p)], capture_output=True, text=True, timeout=30)
    assert r_ok.returncode == 0 and json.loads(r_ok.stdout) == [2.0, 4.0], f"Sandbox valid check failed: {r_ok.stderr}"

    bad_code = td_path / "bad.py"
    bad_code.write_text("import os\ndef score(text): return 0.0\n", encoding="utf-8")
    r_bad = subprocess.run([sys.executable, str(sandbox_py), str(bad_code), str(texts_p)], capture_output=True, text=True, timeout=30)
    assert r_bad.returncode == 3, f"Sandbox failed to block os import (rc={r_bad.returncode})"

print("[PASS] POSIX sandbox_run.py verified (RLIMIT_AS=1GiB, RLIMIT_CPU=60s, AST guard rc=3).")

# %% [Cell 3] Fetch Pinned Datasets into Ephemeral `/tmp` (Never `/kaggle/working`)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pyarrow"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO_DIR)], check=True)

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
import pandas as pd

# 3a. HypoBench real datasets (pinned 7e4bbc341ee90b7efaa607f67a81543cd68cdf2e)
HB_REV = "7e4bbc341ee90b7efaa607f67a81543cd68cdf2e"
hb_snap = pathlib.Path(
    snapshot_download(
        "ChicagoHAI/HypoGeniC-datasets",
        repo_type="dataset",
        revision=HB_REV,
        allow_patterns=["*dreaddit*", "*gptgc_detect*", "*llamagc_detect*"],
        local_dir=str(WORK_DIR / "hb_snap"),
    )
)
for task_dir_name in ("dreaddit", "gptgc_detect", "llamagc_detect"):
    matches = [p for p in hb_snap.rglob(task_dir_name) if p.is_dir()]
    assert matches, f"Could not locate {task_dir_name} in HypoGeniC-datasets@{HB_REV}"
    dst = DATA_ROOT / task_dir_name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(matches[0], dst)
    print(f"[HypoBench] {task_dir_name} -> {dst}")

# 3b. stanfordnlp/SHP (pinned e94b5f326027 -> validation.parquet & test.parquet)
SHP_REV = "e94b5f326027"
api = HfApi()
repo_files = api.list_repo_files("stanfordnlp/SHP", repo_type="dataset", revision=SHP_REV)
for split in ("validation", "test"):
    pq_out = SHP_DIR / f"{split}.parquet"
    if pq_out.exists():
        continue
    split_jsons = sorted(f for f in repo_files if f.endswith(f"/{split}.json"))
    assert len(split_jsons) == 18, f"Expected 18 subreddit JSONs for {split}, found {len(split_jsons)}"
    dfs = []
    for rel in split_jsons:
        local_p = hf_hub_download("stanfordnlp/SHP", filename=rel, repo_type="dataset", revision=SHP_REV)
        with open(local_p, "r", encoding="utf-8") as fh:
            dfs.append(pd.DataFrame([json.loads(line) for line in fh if line.strip()]))
    df_split = pd.concat(dfs, ignore_index=True)
    df_split.to_parquet(pq_out, index=False)
    print(f"[SHP {split}] rows={len(df_split)} -> {pq_out}")

val_posts = set(pd.read_parquet(SHP_DIR / "validation.parquet", columns=["post_id"])["post_id"])
tst_posts = set(pd.read_parquet(SHP_DIR / "test.parquet", columns=["post_id"])["post_id"])
assert len(val_posts & tst_posts) == 0, "LEAKAGE STOP: SHP validation and test share post_id!"
print(f"[OK] SHP pinned {SHP_REV}: 0 post_id overlap.")

# %% [Cell 4] Run Stage 4 Pipeline (`audit-responses` -> `score` -> `analyze` -> `build-manifest`)
ANALYZE_PY = REPO_DIR / "sims" / "v2_partb_analyze.py"
CACHE_ROOT = WORK_DIR / "partb_score_cache"
CACHE_ROOT.mkdir(parents=True, exist_ok=True)

env = os.environ.copy()
env["PYTHONPATH"] = f"{REPO_DIR / 'src'}:{REPO_DIR / 'sims'}:{env.get('PYTHONPATH', '')}"

model_specs = []
for slug, resp_path in MODEL_RESPONSES.items():
    cache_dir = CACHE_ROOT / slug
    model_specs.append(f"{slug}={resp_path}::{cache_dir}")

    print(f"=== [audit-responses] {slug} ===", flush=True)
    subprocess.run(
        [
            sys.executable, str(ANALYZE_PY), "audit-responses",
            "--resp", str(resp_path),
            "--out-dir", str(OUT_DIR / "audit" / slug),
        ],
        cwd=str(REPO_DIR), env=env, check=True,
    )

    print(f"=== [score (POSIX sandbox)] {slug} ===", flush=True)
    subprocess.run(
        [
            sys.executable, str(ANALYZE_PY), "score",
            "--resp", str(resp_path),
            "--cache", str(cache_dir),
            "--data-root", str(DATA_ROOT),
            "--shp-dir", str(SHP_DIR),
        ],
        cwd=str(REPO_DIR), env=env, check=True,
    )

print("=== [analyze] ===", flush=True)
analyze_cmd = [
    sys.executable, str(ANALYZE_PY), "analyze",
    "--data-root", str(DATA_ROOT),
    "--shp-dir", str(SHP_DIR),
    "--out-dir", str(OUT_DIR / "tables"),
]
for spec in model_specs:
    analyze_cmd.extend(["--model-spec", spec])
subprocess.run(analyze_cmd, cwd=str(REPO_DIR), env=env, check=True)

print("=== [build-manifest] ===", flush=True)
subprocess.run(
    [
        sys.executable, str(ANALYZE_PY), "build-manifest",
        "--data-root", str(DATA_ROOT),
        "--shp-dir", str(SHP_DIR),
        "--out-dir", str(OUT_DIR),
    ],
    cwd=str(REPO_DIR), env=env, check=True,
)

# %% [Cell 5] Package Aggregate Artifacts Only (Hard Rule #4 Privacy Guard)
BUNDLE_ZIP = pathlib.Path("/kaggle/working/stage4_partb_artifacts.zip")
FORBIDDEN_EXTS = {".parquet", ".jsonl"}

manifest = {}
with zipfile.ZipFile(BUNDLE_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT_DIR.rglob("*")):
        if not p.is_file():
            continue
        assert p.suffix.lower() not in FORBIDDEN_EXTS, f"PRIVACY STOP: refusing to bundle {p}"
        rel = p.relative_to(OUT_DIR).as_posix()
        zf.write(p, arcname=rel)
        manifest[rel] = sha256_file(p)

(pathlib.Path("/kaggle/working/stage4_partb_artifacts.sha256")).write_text(
    "\n".join(f"{h}  {k}" for k, h in sorted(manifest.items())) + "\n",
    encoding="utf-8",
)
print(f"[DONE] Packaged {len(manifest)} aggregate files -> {BUNDLE_ZIP} ({sha256_file(BUNDLE_ZIP)[:12]}...)")
