#!/usr/bin/env python3
"""Isolated runner for one untrusted hypothesis `score(text)` over a list of texts.

Usage:
    sandbox_run.py code.py texts.json  -> prints JSON list of finite floats or nulls
    sandbox_run.py --outer-container code.py texts.json

Security design (fixes S1 from 2026-12-28 red-team):
  - Never executes untrusted code in-process with an AST denylist.
  - Default mode requires an OS-level isolation backend:
      1. `docker` or `podman` (`--network=none --read-only --memory=1g --cpus=1
         --pids-limit=64 --user 65534:65534 --security-opt no-new-privileges
         --cap-drop ALL`, empty environment, read-only mounts for code.py and
         texts.json only), OR
      2. Linux `bwrap` (Bubblewrap) with `--unshare-all --die-with-parent
         --new-session --clearenv`, tmpfs `/tmp`, no host home/workspace mounts,
         and read-only binds for code.py and texts.json only.
  - Fails closed (exit code 2) if no supported isolation backend is available,
    unless the caller explicitly opts into `--outer-container` (or sets
    `CLAIM_OUTER_CONTAINER=1`) for hosts that are themselves a disposable,
    single-purpose container with internet disabled, zero secrets, and only
    scoring inputs mounted (e.g., a Kaggle CPU notebook with `enable_internet: false`).
  - Outer-container mode runs the hypothesis in a child `python -I` subprocess
    with `env={}`, `start_new_session=True`, CPU/memory rlimits (POSIX), and
    a wall-clock timeout. It does NOT provide filesystem isolation from the
    outer container itself, so the outer container must hold zero secrets and
    zero non-scoring files.
  - Enforces a wall-clock timeout, CPU/memory limits, and validates output
    length and numeric element types (finite float or null; booleans rejected).
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import shutil
import subprocess
import sys

TIMEOUT_SECONDS = 60
MEMORY_LIMIT_BYTES = 1 << 30  # 1 GiB
CONTAINER_IMAGE = "python:3.12-slim"

_INNER_RUNNER = r"""
import json, math, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
except Exception:
    pass
code_path, texts_path = sys.argv[1], sys.argv[2]
with open(code_path, "r", encoding="utf-8") as f:
    code = f.read()
with open(texts_path, "r", encoding="utf-8") as f:
    texts = json.load(f)
ns = {}
exec(compile(code, "hyp.py", "exec"), ns)
fn = ns["score"]
out = []
for t in texts:
    try:
        v = fn(t)
        if isinstance(v, bool):
            out.append(None)
        else:
            fv = float(v)
            out.append(fv if math.isfinite(fv) else None)
    except Exception:
        out.append(None)
print(json.dumps(out))
"""


def validate_output(raw_stdout: str, expected_len: int) -> list[float | None]:
    """Validate that runner stdout is a JSON list of exact length with finite numbers or null."""
    data = json.loads(raw_stdout)
    if not isinstance(data, list):
        raise ValueError("Sandbox output must be a JSON list.")
    if len(data) != expected_len:
        raise ValueError(f"Sandbox output length {len(data)} != expected {expected_len}.")
    clean: list[float | None] = []
    for i, item in enumerate(data):
        if item is None:
            clean.append(None)
        elif isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"Sandbox output[{i}] has invalid type {type(item).__name__}.")
        else:
            fv = float(item)
            clean.append(fv if math.isfinite(fv) else None)
    return clean


def _build_command(
    code_path: pathlib.Path,
    texts_path: pathlib.Path,
    outer_container: bool = False,
) -> tuple[list[str], str]:
    for container_cli in ("docker", "podman"):
        exe = shutil.which(container_cli)
        if exe:
            return [
                exe, "run", "--rm",
                "--network=none",
                "--read-only",
                "--memory=1g",
                "--cpus=1",
                "--pids-limit=64",
                "--user", "65534:65534",
                "--security-opt", "no-new-privileges",
                "--cap-drop", "ALL",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
                "-v", f"{code_path.resolve()}:/in/code.py:ro",
                "-v", f"{texts_path.resolve()}:/in/texts.json:ro",
                CONTAINER_IMAGE,
                "python3", "-I", "-c", _INNER_RUNNER, "/in/code.py", "/in/texts.json",
            ], container_cli
    bwrap = shutil.which("bwrap")
    py3 = shutil.which("python3") or sys.executable
    if bwrap and sys.platform.startswith("linux"):
        return [
            bwrap,
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--ro-bind", "/usr", "/usr",
            "--ro-bind", "/lib", "/lib",
            "--ro-bind-try", "/lib64", "/lib64",
            "--ro-bind", "/bin", "/bin",
            "--ro-bind", str(code_path.resolve()), "/in/code.py",
            "--ro-bind", str(texts_path.resolve()), "/in/texts.json",
            "--tmpfs", "/tmp",
            "--proc", "/proc",
            "--dev", "/dev",
            py3, "-I", "-c", _INNER_RUNNER, "/in/code.py", "/in/texts.json",
        ], "bwrap"
    if outer_container:
        if os.name != "posix":
            raise RuntimeError(
                "Outer-container mode is POSIX-only (e.g., offline Kaggle CPU container); "
                "refusing to run on non-POSIX hosts."
            )
        return [
            sys.executable, "-I", "-c", _INNER_RUNNER,
            str(code_path.resolve()), str(texts_path.resolve()),
        ], "outer-container"
    raise RuntimeError(
        "No OS-level isolation backend found (requires docker, podman, or Linux bwrap). "
        "Refusing to execute untrusted hypothesis code in-process. "
        "Pass --outer-container (or set CLAIM_OUTER_CONTAINER=1) ONLY inside a disposable "
        "offline Linux container with zero secrets and only scoring inputs mounted."
    )


def main() -> int:
    args = sys.argv[1:]
    outer_container = os.environ.get("CLAIM_OUTER_CONTAINER") == "1"
    if args and args[0] == "--outer-container":
        outer_container = True
        args = args[1:]
    if len(args) != 2:
        sys.stderr.write("Usage: sandbox_run.py [--outer-container] code.py texts.json\n")
        return 2
    code_path = pathlib.Path(args[0])
    texts_path = pathlib.Path(args[1])
    if not code_path.exists() or not texts_path.exists():
        sys.stderr.write("Input file missing.\n")
        return 2

    try:
        texts = json.loads(texts_path.read_text(encoding="utf-8"))
        if not isinstance(texts, list):
            sys.stderr.write("texts.json must be a JSON list.\n")
            return 2
        cmd, backend = _build_command(code_path, texts_path, outer_container=outer_container)
    except Exception as exc:
        sys.stderr.write(f"SANDBOX_UNAVAILABLE: {exc}\n")
        return 2

    if backend == "outer-container":
        sys.stderr.write(
            "[OUTER_CONTAINER_MODE] Running in child python -I subprocess with env={} and rlimits; "
            "caller must ensure outer container has internet disabled, zero secrets, and scoring inputs only.\n"
        )

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            env={},
            start_new_session=(os.name == "posix"),
        )
    except subprocess.TimeoutExpired:
        sys.stderr.write(f"SANDBOX_TIMEOUT after {TIMEOUT_SECONDS}s\n")
        return 124

    if proc.returncode != 0:
        sys.stderr.write(proc.stderr or f"SANDBOX_EXIT_{proc.returncode}\n")
        return proc.returncode

    try:
        clean = validate_output(proc.stdout, len(texts))
    except Exception as exc:
        sys.stderr.write(f"SANDBOX_BAD_OUTPUT: {exc}\n")
        return 4

    sys.stdout.write(json.dumps(clean) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
