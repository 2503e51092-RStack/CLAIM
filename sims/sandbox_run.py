#!/usr/bin/env python3
"""Run one hypothesis `score(text)` over a list of texts in a restricted process.
usage: sandbox_run.py code.py texts.json   -> prints JSON list of floats (null on error)"""
import sys, json, ast, math, builtins, re, string, collections
try:
    import resource
except ImportError as exc:
    raise SystemExit("sims/sandbox_run.py requires POSIX 'resource' (run on Linux, macOS, or WSL).") from exc
ALLOWED = {"re", "math", "string", "collections"}
FORBID = {"eval", "exec", "open", "__import__", "compile", "getattr", "setattr", "globals", "locals", "input", "vars", "breakpoint"}
code, texts = open(sys.argv[1]).read(), json.load(open(sys.argv[2]))
resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
tree = ast.parse(code)
for n in ast.walk(tree):
    if isinstance(n, ast.Import) and any(a.name.split(".")[0] not in ALLOWED for a in n.names): sys.exit(3)
    if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] not in ALLOWED: sys.exit(3)
    if isinstance(n, ast.Name) and n.id in FORBID: sys.exit(3)
    if isinstance(n, ast.Attribute) and n.attr.startswith("__"): sys.exit(3)
    if isinstance(n, ast.Attribute) and n.attr in {"format", "format_map"}: sys.exit(3)
real_import = builtins.__import__
def _imp(name, *a, **k):
    if name.split(".")[0] not in ALLOWED: raise ImportError(name)
    return real_import(name, *a, **k)
safe = {k: getattr(builtins, k) for k in ["abs","all","any","bool","dict","enumerate","float","int","len","list","map","max","min","range","round","set","sorted","str","sum","tuple","zip","isinstance","filter","reversed","ord","chr","divmod","pow","frozenset","bytes","Exception","ValueError","ZeroDivisionError","KeyError","IndexError","TypeError","True","False","None"]}
safe["__import__"] = _imp
ns = {"__builtins__": safe}
exec(compile(tree, "hyp", "exec"), ns)
f = ns["score"]
out = []
for t in texts:
    try:
        v = float(f(t)); out.append(v if math.isfinite(v) else None)
    except Exception:
        out.append(None)
print(json.dumps(out))
