# Stage 0: Baseline Report

- **Date:** 2026-12-24
- **Repo / Clone:** `g:\CLAIM-v2-paper` (clean clone from `https://github.com/2503e51092-RStack/CLAIM.git`)
- **Branch / Commit:** `v2-paper` branched from `main` at `1482f4e` (`v2.6.2.post2`)
- **Environment:** Windows (PowerShell 5.1), dedicated `.venv` (`g:\CLAIM-v2-paper\.venv`)
  - Python `3.12.5`, NumPy `2.5.5`, SciPy `1.18.1`, pandas `3.1.2`, matplotlib `3.11.2`, pytest `9.2.0`
  - **Environment note:** `d:\CLAIM-git` does not exist on this host. `wsl --list --all` returned `WSL_E_DEFAULT_DISTRO_NOT_FOUND` under current user profile `mohdp` (although WSL package `MicrosoftCorporationII.WindowsSubsystemForLinux_8wekyb3d8bbwe` is present). No POSIX `resource` module is available on native Windows, so `sims/sandbox_run.py` cannot run natively here.

## Commands & Verified Outputs

1. `python -m venv .venv && .\.venv\Scripts\python.exe -m pip install -e . pytest -q` (exit `0`; setuptools deprecation warnings only for `project.license` table/classifier).
2. `.\.venv\Scripts\python.exe -m pytest -q` → **`37 passed in 14.98s`** (`PYTEST_EXIT=0`).
3. `.\.venv\Scripts\claim-gate.exe verify` → exit `0`:
   - `[OK] claim_core.py: c630e0b948ba47a310edd088229f85805b3b4ee7ab7c7000d140cc136d914c28`
   - `[OK] claim_fast.py: ebe2a67ef6e0d33ab8365763df3e87673bb8e9983f056d7286ac8cbbc616c8b4`
4. `Get-FileHash -Algorithm SHA256 src\claim_core.py,src\claim_fast.py`:
   - `src/claim_core.py`: `c630e0b948ba47a310edd088229f85805b3b4ee7ab7c7000d140cc136d914c28`
   - `src/claim_fast.py`: `ebe2a67ef6e0d33ab8365763df3e87673bb8e9983f056d7286ac8cbbc616c8b4`
5. **Disclosed change in `src/claim_fast.py` after `e8b6259`:** `git diff e8b6259..1482f4e -- src/claim_fast.py` shows a single docstring line change (`v2.6.1` → `v2.6.2` on line 2).

## Failures

- None in Stage 0 baseline checks.

## GATE

- **MET** (37 passed; verify OK; `claim_core.py` `c630e0b9...`; `claim_fast.py` `ebe2a67e...`).
