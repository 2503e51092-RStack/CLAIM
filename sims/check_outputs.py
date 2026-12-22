#!/usr/bin/env python3
"""Compare freshly produced tables in work/ with the shipped expected/ tables (numeric tolerance, strings exact).
  python sims/check_outputs.py [--work work] [--expected expected]"""
import argparse, json, os, sys
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--work", default="work"); ap.add_argument("--expected", default="expected")
ap.add_argument("--subdir", nargs="*", default=None, help="Optional subdirectories under expected/ to check")
ap.add_argument("--rtol", type=float, default=1e-6); ap.add_argument("--atol", type=float, default=1e-9); a = ap.parse_args()
bad = checked = 0
def compare(exp, got, name):
    global bad, checked
    checked += 1
    if not os.path.exists(got): print("MISSING", name); bad += 1; return
    if exp.endswith(".json"):
        ok = json.load(open(exp)) == json.load(open(got))
    else:
        A, B = pd.read_csv(exp), pd.read_csv(got)
        ok = A.shape == B.shape and list(A.columns) == list(B.columns)
        if ok:
            for c in A.columns:
                if A[c].dtype.kind in "fiu" and B[c].dtype.kind in "fiu": ok &= bool(np.allclose(A[c].to_numpy(float), B[c].to_numpy(float), rtol=a.rtol, atol=a.atol, equal_nan=True))
                else: ok &= bool((A[c].astype(str) == B[c].astype(str)).all())
    if not ok: print("DIFFERENT", name); bad += 1
roots = [os.path.join(a.expected, s) for s in a.subdir] if a.subdir else [a.expected]
for base in roots:
    if not os.path.isdir(base):
        print("MISSING DIR", base); bad += 1; continue
    for root, _, files in os.walk(base):
        for f in sorted(files):
            exp = os.path.join(root, f); rel = os.path.relpath(exp, a.expected); compare(exp, os.path.join(a.work, rel), rel)
if checked == 0:
    print("NO EXPECTED FILES CHECKED"); bad += 1
print(f"checked {checked} files: {checked - bad} identical within tolerance, {bad} problems")
sys.exit(1 if bad else 0)
