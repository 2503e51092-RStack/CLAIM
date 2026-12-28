#!/usr/bin/env python3
"""Rerun untouched sims/parta_ref/v2_shp_benchmark.py with clip=False into a new folder."""
from __future__ import annotations

import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
PARTA_DIR = ROOT / "sims" / "parta_ref"
SHP_CACHE = ROOT / "work" / "stage2_repro" / "shp_cache"
SHP_OUT = ROOT / "work" / "stage2_repro" / "v2_shp_clipfalse"

sys.path.insert(0, str(PARTA_DIR))
sys.path.insert(0, str(ROOT / "src"))

import claim_core as C  # untouched v2.6.2

_orig_transform = C.TextLengthSanitizer.transform
_call_count = 0


def _transform_noclip(self, X, clip: bool = True):
    global _call_count
    _call_count += 1
    return _orig_transform(self, X, clip=False)


C.TextLengthSanitizer.transform = _transform_noclip

import v2_shp_benchmark as S  # noqa: E402

S.SHP_DIR = SHP_CACHE
S.OUT_DIR = SHP_OUT

t0 = time.time()
print(f"[SHP clip=False] Running SEED={S.SEED} from {SHP_CACHE} -> {SHP_OUT}", flush=True)
S.main()
print(f"[SHP clip=False] transform calls forced to clip=False: {_call_count}", flush=True)
print(f"[SHP clip=False] Done in {time.time() - t0:.1f}s", flush=True)
