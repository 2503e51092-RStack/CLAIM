#!/usr/bin/env python3
"""
Deterministic Part B JSON response parser (Amendment #2).

Rule ID: strip_think_fences_plus_lone_json_apos_v1

1. Strips <think>...</think> blocks and one outer markdown code fence.
2. Runs strict json.loads() and records strict status verbatim.
3. Runs a state-machine escape scanner that tracks JSON double-quoted string
   state and repairs ONLY lone invalid \\' escapes inside strings to '.
   - Valid 2-char JSON escapes (\\", \\\\, \\/, \\b, \\f, \\n, \\r, \\t, \\u)
     are copied verbatim, so valid \\\\' (escaped backslash + apostrophe) is
     NEVER corrupted into invalid \\' (unlike naive str.replace).
   - Other invalid escapes are copied verbatim and recorded in
     `other_invalid_escapes` so json.loads() still rejects them honestly.
   - Outside strings, all characters are copied verbatim.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

PARSER_RULE_ID = "strip_think_fences_plus_lone_json_apos_v1"
_VALID_JSON_ESCAPES = frozenset('"\\/bfnrtu')
_REQUIRED_ITEM_KEYS = frozenset({"id", "statement", "code"})


def strip_think_and_fences(text: Any) -> str:
    """Remove <think>...</think> blocks and a single outer ```[json] fence."""
    s = re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL | re.IGNORECASE).strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s.strip(), flags=re.IGNORECASE)
    return s.strip()


def repair_invalid_json_single_quote(s: str) -> Tuple[str, int, List[str]]:
    """Repair only lone invalid \\' escapes inside JSON double-quoted strings.

    Returns:
        (repaired_text, n_repaired, other_invalid_escapes)
    """
    out: List[str] = []
    other_invalid: List[str] = []
    n_repaired = 0
    in_string = False
    i = 0
    n = len(s)

    while i < n:
        ch = s[i]
        if not in_string:
            if ch == '"':
                in_string = True
            out.append(ch)
            i += 1
            continue

        # Inside a double-quoted JSON string literal.
        if ch == "\\":
            if i + 1 >= n:
                out.append(ch)
                i += 1
            else:
                nxt = s[i + 1]
                if nxt in _VALID_JSON_ESCAPES:
                    out.append(s[i : i + 2])
                elif nxt == "'":
                    out.append("'")
                    n_repaired += 1
                else:
                    other_invalid.append("\\" + nxt)
                    out.append(s[i : i + 2])
                i += 2
        elif ch == '"':
            in_string = False
            out.append(ch)
            i += 1
        else:
            out.append(ch)
            i += 1

    return "".join(out), n_repaired, other_invalid


def _validate_array(obj: Any) -> Tuple[bool, int, int, Optional[str]]:
    if not isinstance(obj, list) or len(obj) == 0:
        return False, 0, 0, f"Expected non-empty JSON array, got {type(obj).__name__}"
    n_valid = sum(
        1 for item in obj if isinstance(item, dict) and _REQUIRED_ITEM_KEYS.issubset(item.keys())
    )
    return True, len(obj), n_valid, None


def parse_partb_response(raw_text: Any) -> Tuple[Optional[List[dict]], Dict[str, Any]]:
    """Parse one raw LLM response under both strict and repaired rules.

    Returns (parsed_list_from_repaired_pass_or_None, status_dict).
    """
    cleaned = strip_think_and_fences(raw_text)

    # 1. Strict pass (zero repair)
    parse_ok_strict = False
    n_parsed_strict = 0
    n_valid_strict = 0
    err_strict: Optional[str] = None
    strict_obj: Any = None
    try:
        strict_obj = json.loads(cleaned)
        parse_ok_strict, n_parsed_strict, n_valid_strict, err_strict = _validate_array(strict_obj)
    except Exception as exc:
        err_strict = f"{type(exc).__name__}: {exc}"

    # 2. Deterministic state-machine repair pass (lone \' inside JSON strings only)
    repaired_text, n_repaired, other_invalid = repair_invalid_json_single_quote(cleaned)
    parsed_list: Optional[List[dict]] = None
    parse_ok_repaired = False
    n_parsed_repaired = 0
    n_valid_repaired = 0
    err_repaired: Optional[str] = None

    if parse_ok_strict:
        # Strict pass already succeeded; keep strict result verbatim without altering escapes.
        parsed_list = strict_obj
        parse_ok_repaired = True
        n_parsed_repaired = n_parsed_strict
        n_valid_repaired = n_valid_strict
        n_repaired = 0
        other_invalid = []
    else:
        try:
            rep_obj = json.loads(repaired_text)
            ok, n_p, n_v, v_err = _validate_array(rep_obj)
            parse_ok_repaired = ok
            n_parsed_repaired = n_p
            n_valid_repaired = n_v
            err_repaired = v_err
            if ok:
                parsed_list = rep_obj
        except Exception as exc:
            err_repaired = f"{type(exc).__name__}: {exc}"

    status: Dict[str, Any] = {
        "parser_rule": PARSER_RULE_ID,
        "response_text": cleaned,
        "parse_ok": parse_ok_strict,  # backwards-compatible strict flag
        "parse_ok_strict": parse_ok_strict,
        "n_parsed": n_parsed_strict,
        "n_parsed_strict": n_parsed_strict,
        "n_valid_items_strict": n_valid_strict,
        "error": err_strict,
        "error_strict": err_strict,
        "parse_ok_repaired": parse_ok_repaired,
        "n_parsed_repaired": n_parsed_repaired,
        "n_valid_items_repaired": n_valid_repaired,
        "n_repaired": n_repaired,
        "other_invalid_escapes": other_invalid,
        "error_repaired": err_repaired,
    }
    return parsed_list, status
