#!/usr/bin/env python3
"""
hb_loader.py — load HypoBench splits from pinned checkouts, files only.

Pins (verify before use; branch names are not pins):
  DATASETS_PIN = 7e4bbc341ee90b7efaa607f67a81543cd68cdf2e
      ChicagoHAI/HypoBench-datasets, default branch main.
      Verify: in a fresh clone, `git rev-parse HEAD` == DATASETS_PIN.
  CODE_PIN = bd37a3129a2f98ee586f545a57b10b59496eedad
      github.com/ChicagoHAI/hypothesis-generation, default branch master.
      Verify: in a fresh clone, `git rev-parse HEAD` == CODE_PIN.

Rules:
  - Counts and schemas come from JSON files on disk only. UNKNOWN where the
    data does not say. No inference from task names, website totals, or paper text.
  - NEVER loads any .pkl file. This module uses no pickle machinery at all,
    and never opens a *.pkl path. If a variant dir contains
    a .pkl file it is ignored; see `find_pkl_files()` which only lists names.
  - Synthetic JSON files are column-wise dicts of equal-length lists:
    {"col1": [...], "col2": [...], ...}. load_split() validates equal lengths.
  - Seeds: this module uses no randomness, no shuffling, no sampling.
    Determinism comes from sorted discovery and file order preservation.
  - Split resolution is by FILE NAME (*_train.json, *_val.json, *_test.json),
    NOT by config.yaml's val_data_path / test_data_path, because the shipped
    configs swap them: e.g. headline_binary/config.yaml sets
    val_data_path=./headline_binary_test.json and
    test_data_path=./headline_binary_val.json (verified from the config file
    at the pinned commit). Use load_split_via_config() only if you explicitly
    want the config's (swapped) mapping, and it warns about the swap.

API:
  load_split(task_dir, split) -> pandas.DataFrame
  load_split_via_config(task_dir, split) -> pandas.DataFrame (config mapping)
  get_schema(task_dir, split) -> dict
  discover_variants(datasets_root) -> list[Path]
  read_metadata_fields(variant_dir) -> dict (verbatim keys/values)
  label_counts(df, label_key="label") -> dict | "UNKNOWN"
  find_pkl_files(task_dir) -> list[Path] (names only, never opened)
"""
from __future__ import annotations
import json
import re
from pathlib import Path

import pandas as pd

DATASETS_PIN = "7e4bbc341ee90b7efaa607f67a81543cd68cdf2e"
CODE_PIN = "bd37a3129a2f98ee586f545a57b10b59496eedad"
UNKNOWN = "UNKNOWN"

_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "validation": "val",
    "valid": "val",
    "test": "test",
    "testing": "test",
    "ood": "ood",
    "out_of_distribution": "ood",
}

def _normalise_split(split: str) -> str:
    s = str(split).strip().lower()
    if s not in _SPLIT_ALIASES:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(_SPLIT_ALIASES)}")
    return _SPLIT_ALIASES[s]

def find_pkl_files(task_dir) -> list[Path]:
    """List *.pkl names under task_dir. Names only; never opens them."""
    d = Path(task_dir)
    if not d.exists():
        return []
    return sorted(d.rglob("*.pkl"), key=lambda p: str(p))

def _load_json_no_dupes(path: Path):
    """json.load that rejects duplicate keys. Never touches .pkl."""
    if path.suffix.lower() == ".pkl":
        raise ValueError(f"Refusing to load .pkl file: {path}")
    dupes: list[str] = []
    def hook(pairs):
        d: dict = {}
        seen: set = set()
        for k, v in pairs:
            if k in seen:
                dupes.append(str(k))
            seen.add(k)
            d[k] = v
        return d
    text = path.read_text(encoding="utf-8")
    data = json.loads(text, object_pairs_hook=hook)
    if dupes:
        raise ValueError(f"Duplicate JSON keys in {path}: {sorted(set(dupes))}")
    return data

def _find_split_file(task_dir: Path, split: str) -> Path:
    """Deterministic file-name lookup: first sorted *_<split>.json in task_dir."""
    cands = sorted(task_dir.glob(f"*_{split}.json"), key=lambda p: p.name)
    # Exclude metadata.json and any config-like files (they do not match the pattern anyway)
    cands = [p for p in cands if p.is_file()]
    if not cands:
        present = sorted([p.name for p in task_dir.glob("*.json")], key=lambda s: s)
        raise FileNotFoundError(
            f"No *_{split}.json in {task_dir}. Files present: {present}. "
            f"Counts/schemas are UNKNOWN for this split."
        )
    return cands[0]

def _dict_to_frame(data: dict, path: Path) -> pd.DataFrame:
    """Column-wise dict of equal-length lists -> DataFrame. Validates lengths."""
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict in {path}, got {type(data).__name__}")
    if len(data) == 0:
        return pd.DataFrame()
    lengths = {}
    for k, v in data.items():
        if not isinstance(v, list):
            raise ValueError(
                f"Column-wise JSON expected lists in {path}: key {k!r} is {type(v).__name__}, not list"
            )
        lengths[k] = len(v)
    uniq = sorted(set(lengths.values()))
    if len(uniq) != 1:
        raise ValueError(
            f"Unequal column lengths in {path}: {lengths}. "
            f"Synthetic files must be dicts of equal-length lists."
        )
    # Preserve file key order (verbatim field names). Do not sort columns.
    return pd.DataFrame(data)

def load_split(task_dir, split) -> pd.DataFrame:
    """
    Load one split by FILE NAME. Returns a pandas DataFrame.

    task_dir: directory containing <stem>_train.json / *_val.json / *_test.json
    split: "train" | "val" | "test" | "ood" (aliases: validation->val, testing->test)
    Raises FileNotFoundError if the file is absent, ValueError on malformed JSON
    or unequal column lengths. Never loads .pkl.
    """
    d = Path(task_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"task_dir not found: {d}")
    s = _normalise_split(split)
    # Guard: never resolve to a .pkl file
    if find_pkl_files(d):
        # Do not open them; just note their presence is ignored.
        pass
    path = _find_split_file(d, s)
    if path.suffix.lower() == ".pkl":
        raise ValueError(f"Refusing to load .pkl file: {path}")
    data = _load_json_no_dupes(path)
    if isinstance(data, dict):
        return _dict_to_frame(data, path)
    if isinstance(data, list):
        # Row-oriented JSON (not the synthetic format, but accepted for completeness).
        # Each row must be a dict; field names preserved verbatim.
        if data and not all(isinstance(r, dict) for r in data):
            raise ValueError(f"Row-oriented JSON in {path} must be a list of dicts")
        return pd.DataFrame(data)
    raise ValueError(f"Expected dict or list of dicts in {path}, got {type(data).__name__}")

def parse_config_yaml_paths(config_path: Path) -> dict:
    """Minimal config.yaml reader: only train/val/test_data_path lines. No yaml dep."""
    out: dict = {}
    try:
        lines = Path(config_path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return out
    for line in lines:
        m = re.match(r"\s*(train_data_path|val_data_path|test_data_path)\s*:\s*(.+?)\s*$", line)
        if m:
            out[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return out

def load_split_via_config(task_dir, split) -> pd.DataFrame:
    """
    Load one split by following config.yaml's *_data_path verbatim.
    WARNING: shipped configs swap val/test relative to file names
    (val_data_path points to *_test.json, test_data_path to *_val.json).
    This function follows that mapping exactly and returns the swapped file,
    so callers can see the effect. Prefer load_split() for file-name splits.
    """
    d = Path(task_dir)
    s = _normalise_split(split)
    cfg = d / "config.yaml"
    if not cfg.exists():
        raise FileNotFoundError(f"No config.yaml in {d}")
    paths = parse_config_yaml_paths(cfg)
    key = {"train": "train_data_path", "val": "val_data_path", "test": "test_data_path"}.get(s)
    if key is None or key not in paths:
        raise FileNotFoundError(f"config.yaml in {d} has no {key} for split {split!r}")
    target = (d / paths[key]).resolve()
    # Never follow a .pkl target
    if target.suffix.lower() == ".pkl":
        raise ValueError(f"Refusing to load .pkl file via config: {target}")
    if not target.exists():
        raise FileNotFoundError(f"config.yaml points to missing file: {target}")
    data = _load_json_no_dupes(target)
    if isinstance(data, dict):
        return _dict_to_frame(data, target)
    if isinstance(data, list):
        return pd.DataFrame(data)
    raise ValueError(f"Expected dict or list in {target}, got {type(data).__name__}")

def get_schema(task_dir, split) -> dict:
    """Schema of one split from its file: columns (verbatim), dtypes, n_rows, n_cols."""
    df = load_split(task_dir, split)
    return {
        "task_dir": str(Path(task_dir)),
        "split": _normalise_split(split),
        "columns": list(df.columns),
        "dtypes": {str(c): str(df[c].dtype) for c in df.columns},
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
    }

def _is_leaf_variant(d: Path) -> bool:
    """Leaf variant = dir directly containing at least one *_train.json (JSON only)."""
    return any(p.is_file() and p.suffix == ".json" for p in d.glob("*_train.json"))

def discover_variants(datasets_root) -> list[Path]:
    """
    Discover all synthetic/admission* and synthetic/election_controlled variants
    from a pinned checkout. Returns sorted leaf dirs containing *_train.json.
    Discovery is by directory walk, never by website or paper text.
    A top-level dir that itself contains *_train.json is itself a variant;
    otherwise each leaf subdir containing *_train.json is a variant.
    Variant name = path relative to synthetic/ (e.g. admission/level_4/size_15).
    Never descends into or opens .pkl files.
    """
    root = Path(datasets_root)
    synth = root / "synthetic"
    if not synth.is_dir():
        return []
    out: list[Path] = []
    # Top-level dirs matching admission* or exactly election_controlled
    tops = []
    for child in sorted(synth.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        if child.name.startswith("admission") or child.name == "election_controlled":
            tops.append(child)
    for top in tops:
        if _is_leaf_variant(top):
            out.append(top)
        else:
            # Recurse: every leaf subdir with *_train.json, sorted
            for p in sorted(top.rglob("*"), key=lambda x: str(x)):
                if p.is_dir() and _is_leaf_variant(p):
                    # Avoid double-counting nested leaves: keep only leaves with no
                    # leaf ancestor already collected (rglob order is deterministic).
                    if not any(str(p).startswith(str(q) + "/") for q in out if str(q).startswith(str(top))):
                        out.append(p)
    # Deduplicate, sorted by relative path
    uniq = sorted(set(out), key=lambda p: str(p.relative_to(synth)) if p.is_relative_to(synth) else str(p))
    return uniq

def read_metadata_fields(variant_dir) -> dict:
    """
    Read metadata.json / config.yaml in a variant dir WITHOUT interpreting.
    Returns verbatim copies:
      {"metadata": <dict from metadata.json or {}>,
       "config_paths": <dict of train/val/test_data_path or {}>,
       "config_raw_keys": <list of top-level config keys in file order>,
       "metadata_path": <str or UNKNOWN>, "config_path": <str or UNKNOWN>}
    Never opens .pkl. Caller picks feature / true-rule keys verbatim.
    """
    d = Path(variant_dir)
    meta: dict = {}
    meta_path = d / "metadata.json"
    meta_present = meta_path.is_file()
    if meta_present:
        meta = _load_json_no_dupes(meta_path)
        if not isinstance(meta, dict):
            raise ValueError(f"metadata.json in {d} must be a JSON object")
    cfg = d / "config.yaml"
    cfg_paths: dict = {}
    cfg_keys: list[str] = []
    if cfg.is_file():
        cfg_paths = parse_config_yaml_paths(cfg)
        # Top-level keys: lines at column 0 matching "key:"
        for line in cfg.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^([A-Za-z0-9_]+)\s*:", line)
            if m and m.group(1) not in cfg_keys:
                cfg_keys.append(m.group(1))
    return {
        "metadata": meta,
        "config_paths": cfg_paths,
        "config_raw_keys": cfg_keys,
        "metadata_path": str(meta_path) if meta_present else UNKNOWN,
        "config_path": str(cfg) if cfg.is_file() else UNKNOWN,
    }

def label_counts(df: pd.DataFrame, label_key: str = "label"):
    """
    Label classes with counts from a DataFrame. No inference of label column:
    if label_key is not in df.columns, returns UNKNOWN.
    Returns dict {label_value_as_str: count} sorted by label string, or UNKNOWN.
    """
    if label_key not in df.columns:
        return UNKNOWN
    vc = df[label_key].value_counts(dropna=False).sort_index(key=lambda idx: [str(x) for x in idx])
    return {str(k): int(v) for k, v in vc.items()}

def check_equal_lengths_file(path: Path) -> dict:
    """Check a single JSON file's columns have equal lengths. Files only."""
    data = _load_json_no_dupes(Path(path))
    if isinstance(data, dict):
        lens = {k: (len(v) if isinstance(v, list) else UNKNOWN) for k, v in data.items()}
        vals = [v for v in lens.values() if isinstance(v, int)]
        ok = len(set(vals)) == 1 if vals else False
        return {"path": str(path), "column_lengths": lens, "equal": ok}
    if isinstance(data, list):
        return {"path": str(path), "column_lengths": {"rows": len(data)}, "equal": True}
    return {"path": str(path), "column_lengths": {}, "equal": False}
