#!/usr/bin/env python3
"""Stage 2 independent reproduction runner.

Imports the untouched Part A scripts from sims/parta_ref/ and redirects only
OUT_DIR / SHP_DIR into work/stage2_repro/ so zero lines of the original scripts
are modified. Runs:
  1. R1 (seed=20261223) via v2_head_to_head.regime1_clean
  2. R2-R7 + admissibility (seed=20261224) via v2_head_to_head_r2_r7
  3. SHP benchmark (seed=20261224, pinned e94b5f326027) via v2_shp_benchmark
"""
from __future__ import annotations

import pathlib
import sys
import time
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
PARTA_DIR = ROOT / "sims" / "parta_ref"
REPRO_DIR = ROOT / "work" / "stage2_repro"
CONF_OUT = REPRO_DIR / "v2_confirmatory"
SHP_CACHE = REPRO_DIR / "shp_cache"
SHP_OUT = REPRO_DIR / "v2_shp"

sys.path.insert(0, str(PARTA_DIR))
sys.path.insert(0, str(ROOT / "src"))


def run_r1_and_r2_r7() -> None:
    import v2_head_to_head as H
    import v2_head_to_head_r2_r7 as R

    CONF_OUT.mkdir(parents=True, exist_ok=True)
    H.OUT_DIR = CONF_OUT
    R.OUT_DIR = CONF_OUT

    t0 = time.time()
    print(f"[Stage2] Running R1 with SEED={H.SEED}, REPS={H.REPS} -> {CONF_OUT}", flush=True)
    rng1 = np.random.default_rng(H.SEED)
    r1_null, r1_mix = H.regime1_clean(rng1)
    r1_null.to_csv(CONF_OUT / "r1_clean_null.csv", index=False)
    r1_mix.to_csv(CONF_OUT / "r1_clean_mixed.csv", index=False)
    print(f"[Stage2] R1 done in {time.time() - t0:.1f}s", flush=True)

    t1 = time.time()
    print(f"[Stage2] Running R2-R7 with SEED+1={H.SEED + 1}, REPS={H.REPS}, B_RW={H.B_RW} -> {CONF_OUT}", flush=True)
    R.main()
    print(f"[Stage2] R2-R7 done in {time.time() - t1:.1f}s", flush=True)


def run_shp() -> None:
    import v2_shp_benchmark as S

    SHP_OUT.mkdir(parents=True, exist_ok=True)
    S.SHP_DIR = SHP_CACHE
    S.OUT_DIR = SHP_OUT
    t0 = time.time()
    print(f"[Stage2] Running SHP benchmark SEED={S.SEED} from {SHP_CACHE} -> {SHP_OUT}", flush=True)
    S.main()
    print(f"[Stage2] SHP done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "sims"):
        run_r1_and_r2_r7()
    if mode in ("all", "shp"):
        run_shp()
