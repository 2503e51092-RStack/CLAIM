#!/usr/bin/env python3
"""Unit tests for sims/partb_json_parser.py (Part B Amendment #2)."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sims"))

import partb_json_parser as P


def test_strip_think_and_fences():
    raw = "<think>reasoning\nwith json</think>\n```json\n[{\"id\":\"h1\",\"statement\":\"s\",\"code\":\"def score(t): return 0.0\"}]\n```"
    arr, st = P.parse_partb_response(raw)
    assert arr is not None and len(arr) == 1
    assert st["parse_ok_strict"] is True
    assert st["parse_ok_repaired"] is True
    assert st["n_repaired"] == 0


def test_repairs_lone_escaped_apostrophe():
    raw = '[{"id":"h1","statement":"a","code":"r\'\\\\bit\\\\s+wasn?\\\'?t?\'"}]'
    arr, st = P.parse_partb_response(raw)
    assert st["parse_ok_strict"] is False
    assert st["parse_ok_repaired"] is True
    assert st["n_repaired"] == 1
    assert st["other_invalid_escapes"] == []
    assert arr is not None and arr[0]["code"] == "r'\\bit\\s+wasn?'?t?'"


def test_does_not_corrupt_valid_escaped_backslash_plus_apostrophe():
    # Regression guard for gptgc_detect|D_lit_data|1 ('young\\'uns').
    # Inside JSON, \\\\' (4 chars: two backslashes + apostrophe) represents literal \' in Python source,
    # whereas \\' (2 chars: one backslash + apostrophe) is an invalid JSON escape.
    raw = (
        '[{"id":"h1","statement":"a",'
        '"code":"pat = r\'\\\'x\\\' ; lst = [\'young\\\\\'uns\']"}]'
    )
    # Naive str.replace("\\'", "'") turns \\' in young\\'uns into invalid \'!
    try:
        json.loads(raw.replace("\\'", "'"))
        naive_failed = False
    except json.JSONDecodeError:
        naive_failed = True
    assert naive_failed is True

    arr, st = P.parse_partb_response(raw)
    assert st["parse_ok_strict"] is False
    assert st["parse_ok_repaired"] is True
    assert st["n_repaired"] == 2  # only the two lone \' around x
    assert st["other_invalid_escapes"] == []
    assert arr is not None
    assert "young\\'uns" in arr[0]["code"]


def test_triple_backslash_apostrophe_repairs_only_inner_invalid_pair():
    # \\\' in raw JSON = valid \\ followed by invalid \' -> valid \\ followed by '
    raw = '[{"id":"h1","statement":"a","code":"x\\\\\\\'y"}]'
    arr, st = P.parse_partb_response(raw)
    assert st["parse_ok_strict"] is False
    assert st["parse_ok_repaired"] is True
    assert st["n_repaired"] == 1
    assert arr is not None and arr[0]["code"] == "x\\'y"


def test_other_invalid_escape_still_rejected():
    # \s is invalid JSON escape and MUST NOT be repaired.
    raw = '[{"id":"h1","statement":"a","code":"r\'\\s+\'"}]'
    arr, st = P.parse_partb_response(raw)
    assert arr is None
    assert st["parse_ok_strict"] is False
    assert st["parse_ok_repaired"] is False
    assert st["n_repaired"] == 0
    assert st["other_invalid_escapes"] == ["\\s"]


def test_does_not_rewrite_outside_strings():
    raw = "\\'[{\"id\":\"h1\",\"statement\":\"a\",\"code\":\"def score(t): return 1.0\"}]"
    arr, st = P.parse_partb_response(raw)
    assert arr is None
    assert st["parse_ok_strict"] is False
    assert st["parse_ok_repaired"] is False
    assert st["n_repaired"] == 0


def test_valid_json_with_escaped_quote_and_unicode_untouched():
    raw = '[{"id":"h1","statement":"a \\"quoted\\" \\u0041","code":"def score(t): return 1.0"}]'
    arr, st = P.parse_partb_response(raw)
    assert arr is not None and st["parse_ok_strict"] is True
    assert st["n_repaired"] == 0
    assert arr[0]["statement"] == 'a "quoted" A'


def test_valid_json_rejects_empty_array_and_counts_missing_keys():
    arr, st = P.parse_partb_response("[]")
    assert arr is None and st["parse_ok_strict"] is False and st["parse_ok_repaired"] is False

    raw = '[{"id":"h1","statement":"a","code":"c"},{"id":"h2","statement":"b"}]'
    arr2, st2 = P.parse_partb_response(raw)
    assert arr2 is not None and st2["n_parsed_strict"] == 2 and st2["n_valid_items_strict"] == 1


def test_trailing_backslash_rejected_safely():
    repaired, n_rep, other = P.repair_invalid_json_single_quote('"abc\\')
    assert repaired == '"abc\\'
    assert n_rep == 0
    assert other == []
