#!/usr/bin/env python3
"""
Pull-only Daily Experiment Book builder for CLAIM.

Extracts pre-compiled plots (`image/png` / `image/svg+xml`) and their paired
method code and explanations from local and Google Drive `.ipynb` notebooks
without re-executing any notebook code, queues deduplicated chapters in
`aux_files/experiments/book_manifest.json`, and publishes 1 spread per day directly into
`README.md` inside bounded markers:
    <!-- EXPERIMENTS_BOOK_START --> ... <!-- EXPERIMENTS_BOOK_END -->
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import html
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

BOOK_START = "<!-- EXPERIMENTS_BOOK_START -->"
BOOK_END = "<!-- EXPERIMENTS_BOOK_END -->"
DEFAULT_IMG_BASE_URL = "https://raw.githubusercontent.com/2503e51092-RStack/CLAIM/main/"

CLAIM_KEYWORDS = (
    "claim",
    "rclaim",
    "clopper",
    "romano",
    "hypobench",
    "prompt_tic",
    "lcb_bonf",
    "evaluate_hypotheses",
    "validationledger",
)

NOISY_LINE_PREFIXES = (
    "!pip ",
    "!apt",
    "!unzip",
    "from google.colab import",
    "drive.mount(",
)

CURATED_CHAPTER_SPECS: List[Dict[str, Any]] = [
    {
        "slug": "ch01_romano_wolf_sample_savings",
        "title": "Screened Romano-Wolf vs. CLAIM Gate: Matched-Power Sample Savings",
        "match_sha_prefix": "4f615fb4811b",
        "drive_id": "1ewfxe7X3By6CfIwRIMKj01jnA6_R9wBV",
        "source_name": "Optimized_Romano_Wolf_Screen_confirm.ipynb",
        "explanation": (
            "Cal-screen + Romano-Wolf Max-T reaches matched statistical power with 29.6% fewer prompts per split on "
            "transitive signals (176 vs. 250 at 70% recall) and 21.6% fewer prompts on cyclic RPS pairs compared to "
            "exact analytical Clopper-Pearson at m=90."
        ),
    },
    {
        "slug": "ch02_calibration_leniency_sweep",
        "title": "Calibration-Screen Leniency vs. FWER & Signal Power (m=14, N=250)",
        "match_sha_prefix": "614612525301",
        "drive_id": "17_zzbstnUsvvs2BdltGslbX07H3rWQgv",
        "source_name": "CLAIM V26.ipynb",
        "explanation": (
            "Sweeps the calibration screening p-value threshold across null and mixed worlds (m=14, N=250, 20,000 runs). "
            "Relaxed pre-screening recovers test-split power toward pooled Bonferroni while preserving strict worst-null FWER control."
        ),
    },
    {
        "slug": "ch03_nominal_alpha_sensitivity",
        "title": "Nominal Alpha Sweep: Error Control vs. Certification Recall (m=14)",
        "match_sha_prefix": "32a0f8681df8",
        "drive_id": "17_zzbstnUsvvs2BdltGslbX07H3rWQgv",
        "source_name": "CLAIM V26.ipynb",
        "explanation": (
            "Evaluates empirical FWER and per-signal power as nominal family-wise alpha varies under composite null p0=0.55. "
            "Illustrates the conservative margin of double-split Clopper-Pearson relative to nominal alpha budgets."
        ),
    },
    {
        "slug": "ch04_sample_size_scaling",
        "title": "Sample-Size Scaling Curve (N=50..600) Across Gate Variants",
        "match_sha_prefix": "ba0f41b682cc",
        "drive_id": "17_zzbstnUsvvs2BdltGslbX07H3rWQgv",
        "source_name": "CLAIM V26.ipynb",
        "explanation": (
            "Compares CLAIM certification power as pairs per split scale from N=50 upward (20,000 Monte Carlo replications), "
            "quantifying the minimum N needed to clear 80% power once Bonferroni multiplicity (alpha/14) is enforced."
        ),
    },
    {
        "slug": "ch05_optimal_n_vs_alpha",
        "title": "Analytical Sample Planner: Required Pairs N vs. Target Alpha",
        "match_sha_prefix": "57a3d471f658",
        "drive_id": "17_zzbstnUsvvs2BdltGslbX07H3rWQgv",
        "source_name": "CLAIM V26.ipynb",
        "explanation": (
            "Uses calculate_optimal_n across alpha in [0.001, 0.20] for m=14, target power 0.80, null p0=0.55, and true p1=0.65 "
            "to size pre-registered splits before touching test data."
        ),
    },
    {
        "slug": "ch06_claim_power_curves",
        "title": "Exact Certification Power vs. Clean Sample Size & Effect Strength",
        "match_sha_prefix": "1475a67f1f68",
        "drive_id": "1Twx9CLUOv0zOcbdn9qJU8pLvWFNTT0Xd",
        "source_name": "claimv261-running-alh.ipynb",
        "method_cell_index": 6,
        "explanation": (
            "Analytical exact-binomial power curves at composite null p0=0.55 for m in {1, 5, 10}. "
            "For a HypoBench family (m=5), 80% power requires n_req=138 clean pairs at strong signal (p1=0.70) and n_req=311 at moderate signal (p1=0.65)."
        ),
    },
    {
        "slug": "ch07_real_hypobench_comparison",
        "title": "Real HypoBench Hypotheses: Naive/BH Flags vs. CLAIM Cross-Domain Gate",
        "match_sha_prefix": "bc56b3f9ae19",
        "drive_id": "1Twx9CLUOv0zOcbdn9qJU8pLvWFNTT0Xd",
        "source_name": "claimv261-running-alh.ipynb",
        "method_cell_index": 6,
        "explanation": (
            "Audits length-residualized test accuracy on real HypoBench hypotheses: items flagged under BH/Holm near the 0.55 boundary "
            "are rejected by CLAIM, while only hypotheses clearing composite-null LCB and OOD checks survive."
        ),
    },
    {
        "slug": "ch08_wp_shortcut_autopsy",
        "title": "WritingPrompts Shortcut Autopsy: Prompt-Tic Flagging & P3 Retention",
        "match_sha_prefix": "5cfd771e0404",
        "drive_id": "1Twx9CLUOv0zOcbdn9qJU8pLvWFNTT0Xd",
        "source_name": "claimv261-running-alh.ipynb",
        "method_cell_index": 3,
        "explanation": (
            "Label-free shortcut audit on WritingPrompts (n=150 AI, n=150 human): prompt-tic filters flag 100.00% of AI items and "
            "52.67% of human items, leaving 0.00% AI clean retention—automatically triggering CLAIM's mandatory P3 abstention gate (<20% floor)."
        ),
    },
    {
        "slug": "ch09_adaptive_screen_confirm_simE",
        "title": "Simulation E: Screen-and-Confirm & Pooled Bonferroni Across Regimes",
        "match_sha_prefix": "42c8a3589d30",
        "drive_id": "1KT680NVQlEdFfpTfSad95W-Fs9iNd2VL",
        "source_name": "Claim_simE.ipynb",
        "method_cell_index": 4,
        "explanation": (
            "Compares fixed-split alpha/m, adaptive alpha/|S|, lenient cal screening (p<=0.10, p<=0.25), and pooled Bonferroni + per-split>=0.55 "
            "across N in {100, 250} and p_signal in {0.65, 0.70}, keeping empirical FWER <= 0.05 while boosting recall."
        ),
    },
    {
        "slug": "ch10_nested_500_trial_stress_test",
        "title": "500-Trial Nested Stress Test: Transitive Hierarchy vs. RPS Cycles",
        "match_sha_prefix": "66d5c2a1d802",
        "drive_id": "1JfJxVvQclD9IeV8ji47z91byErNoJP-3",
        "source_name": "Romano–Wolf -Screen_confirm.ipynb",
        "explanation": (
            "500 nested multi-split trials across 38 transitive signals, 3 cyclic Rock-Paper-Scissors (RPS) pairs, and 4 exact p=0.55 boundary nulls. "
            "Cal-screen Romano-Wolf Max-T outperforms analytical CLAIM CP and Cal-BTL while respecting strict family-wise error control."
        ),
    },
    {
        "slug": "ch11_prompt_overlap_frontier_v1",
        "title": "Prompt-Overlap Power-Cost Frontier (gamma in [0, 1])",
        "match_sha_prefix": "5358e339557a",
        "drive_id": "1JfJxVvQclD9IeV8ji47z91byErNoJP-3",
        "source_name": "Romano–Wolf -Screen_confirm.ipynb",
        "explanation": (
            "Models partial prompt reuse across candidate arms via shared-prompt overlap gamma in [0, 1]. "
            "Shows how cross-arm prompt sharing reduces model generation calls without breaching pre-OOD FWER."
        ),
    },
    {
        "slug": "ch12_dual_axis_recall_vs_savings",
        "title": "Dual-Axis Frontier: Transitive/RPS Recall vs. Prompt Savings (%)",
        "match_sha_prefix": "2b6305836d6e",
        "drive_id": "1JfJxVvQclD9IeV8ji47z91byErNoJP-3",
        "source_name": "Romano–Wolf -Screen_confirm.ipynb",
        "explanation": (
            "Visualizes the empirical trade-off curve between transitive & RPS signal recall and prompt-budget savings (%) "
            "under paired overlap Copula simulations."
        ),
    },
    {
        "slug": "ch13_patched_prompt_overlap_routing",
        "title": "Patched Prompt-Overlap Frontier & Unified CLAIM/RCLAIM Routing (N=50)",
        "match_sha_prefix": "9c1004a99389",
        "drive_id": "1JfJxVvQclD9IeV8ji47z91byErNoJP-3",
        "source_name": "Romano–Wolf -Screen_confirm.ipynb",
        "explanation": (
            "Compares full/bound pre-OOD FWER, post-OOD null rates, and generator call reductions across overlap gamma at tight N=50 budgets, "
            "paired with the unified CLAIM/RCLAIM routing diagram."
        ),
    },
    {
        "slug": "ch14_efta_calibrated_vs_ood_bands",
        "title": "EFTA Case Study: Calibrated Tabular vs. OOD Miscalibrated Bands",
        "match_sha_prefix": "bd4f12983cb3",
        "drive_id": "1GA6vFXrzUmcQcUUrvDdZyu_Cq0X3UWIl",
        "source_name": "Claim-sim.ipynb",
        "explanation": (
            "Tracks clean calibration accuracy, OOD accuracy, and Clopper-Pearson LCB across four threshold bands (strict_low to wide_band) "
            "for EFTA_beats_conf_err and EFTA_beats_conf_qual against the 0.55 threshold and 0.50 NI floor."
        ),
    },
    {
        "slug": "ch15_consumer_study_sign_distribution",
        "title": "Confounder Residualization: Raw vs. Cross-Fitted Sign Counts",
        "match_sha_prefix": "24d8c5ace9ba",
        "drive_id": "1_uVfpnTIt5vEh2SjvNlgBfB-ljjFHnX4",
        "source_name": "CLAIM Consumer Study.ipynb",
        "explanation": (
            "Evaluates cross-fitted covariate residualization on Synthetic A/B, CO2SMOS Conjoint, and Brazzein Sensory studies under a SHA-locked "
            "adapter contract matching frozen claim_core.py (2fc2fc1f...)."
        ),
    },
    {
        "slug": "ch16_consumer_study_grouped_impact",
        "title": "Cross-Fitted Confounder Impact Across Wins, Ties, and Losses",
        "match_sha_prefix": "1b2689b62111",
        "drive_id": "1_uVfpnTIt5vEh2SjvNlgBfB-ljjFHnX4",
        "source_name": "CLAIM Consumer Study.ipynb",
        "explanation": (
            "Grouped breakdown comparing Raw vs. Cross-Fitted Residualized Wins, Ties, and Losses across all three consumer-study datasets "
            "prior to exact binomial certification."
        ),
    },
    {
        "slug": "ch17_research_gate_error_ecdf",
        "title": "Research Gate + Assurance: Test Absolute Error Density & ECDF",
        "match_sha_prefix": "8741ae7dbd70",
        "drive_id": "149SXUFdxJid-2lkd0xJSxFzNsC_CFGpX",
        "source_name": "Copy of research_gate_assurance_colab.ipynb",
        "explanation": (
            "Locked single-touch test evaluation comparing baseline (MAE 0.0913) against candidate (MAE 0.0539, 41.00% relative error reduction) "
            "using both error histogram/KDE and ECDF dominance."
        ),
    },
]


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return s[:48] or "experiment"


def _colab_url(drive_id: Optional[str]) -> Optional[str]:
    if not drive_id:
        return None
    return f"https://colab.research.google.com/drive/{drive_id}"


def _clean_method_snippet(source: str, max_lines: int = 48) -> str:
    kept: List[str] = []
    for raw_line in source.splitlines():
        stripped = raw_line.strip()
        if any(stripped.startswith(p) for p in NOISY_LINE_PREFIXES):
            continue
        if stripped.startswith("%%"):
            continue
        kept.append(raw_line.rstrip())
    # Trim leading/trailing blank lines
    while kept and not kept[0].strip():
        kept.pop(0)
    while kept and not kept[-1].strip():
        kept.pop()
    if not kept:
        kept = ["# Method cell (no executable Python lines extracted)"]
    if len(kept) > max_lines:
        kept = kept[: max_lines - 1] + ["# ... (full method in source notebook)"]
    # Neutralize accidental triple backticks inside python strings
    return "\n".join(line.replace("```", "'''") for line in kept)


def _is_display_only_cell(source: str) -> bool:
    s = source.strip()
    if "Image(" not in s:
        return False
    lines = [ln for ln in s.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    return len(lines) <= 22 and "plt." not in s and "subplots(" not in s and "sns." not in s


def _extract_title_from_code(source: str) -> Optional[str]:
    patterns = [
        r'suptitle\(\s*[fr]?["\']([^"\'\n]{5,110})["\']',
        r'set_title\(\s*[fr]?["\']([^"\'\n]{5,110})["\']',
        r'plt\.title\(\s*[fr]?["\']([^"\'\n]{5,110})["\']',
        r'^#\s*@title\s+(.{5,110})$',
    ]
    for pat in patterns:
        m = re.search(pat, source, flags=re.MULTILINE)
        if m:
            return m.group(1).strip()
    return None


def _extract_explanation_auto(cells: List[Dict[str, Any]], cell_idx: int, source: str) -> str:
    # 1. Check explicit <!-- @book-explain --> or nearby meaningful markdown
    for j in range(cell_idx, max(-1, cell_idx - 4), -1):
        if cells[j].get("cell_type") != "markdown":
            continue
        md = "".join(cells[j].get("source", []))
        if "Extracted File:" in md or md.strip().startswith("```"):
            continue
        lines = [ln.strip().lstrip("#").strip() for ln in md.splitlines() if ln.strip()]
        if lines:
            text = " ".join(lines[:3])
            if len(text) > 260:
                text = text[:257].rsplit(" ", 1)[0] + "..."
            return text

    # 2. Fallback to stream stdout concise summary
    outs = cells[cell_idx].get("outputs", [])
    stdout_chunks: List[str] = []
    for o in outs:
        if o.get("output_type") == "stream":
            stdout_chunks.extend(o.get("text", []))
    if stdout_chunks:
        cleaned = " | ".join(
            ln.strip() for ln in "".join(stdout_chunks).splitlines() if ln.strip()
        )
        if cleaned:
            return cleaned[:250] + ("..." if len(cleaned) > 250 else "")

    title = _extract_title_from_code(source)
    if title:
        return f"Compiled figure output for: {title}."
    return "Pre-compiled notebook output extracted in pull-only mode."


def _is_claim_notebook(nb: Dict[str, Any], filename: str) -> bool:
    if any(k in filename.lower() for k in ("claim", "romano", "research_gate")):
        return True
    blob = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", [])).lower()
    return any(k in blob for k in CLAIM_KEYWORDS)


def extract_compiled_entries_from_notebook(
    nb_path: pathlib.Path,
    queue_assets_dir: pathlib.Path,
    drive_id: Optional[str] = None,
    require_claim_match: bool = True,
) -> List[Dict[str, Any]]:
    """Pull-only extraction of compiled PNG/SVG outputs from an `.ipynb` file."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    if require_claim_match and not _is_claim_notebook(nb, nb_path.name):
        return []

    cells = nb.get("cells", [])
    entries: List[Dict[str, Any]] = []
    curated_by_sha = {s["match_sha_prefix"]: s for s in CURATED_CHAPTER_SPECS}

    queue_assets_dir.mkdir(parents=True, exist_ok=True)
    for ci, cell in enumerate(cells):
        outs = cell.get("outputs", [])
        for oi, out in enumerate(outs):
            data = out.get("data", {})
            raw_b64 = data.get("image/png")
            if not raw_b64:
                continue
            b64_str = "".join(raw_b64) if isinstance(raw_b64, list) else raw_b64
            png_bytes = base64.b64decode(b64_str)
            sha_full = hashlib.sha256(png_bytes).hexdigest()
            sha_short = sha_full[:12]

            spec = curated_by_sha.get(sha_short)
            method_ci = spec.get("method_cell_index", ci) if spec else ci
            if method_ci < len(cells) and cells[method_ci].get("cell_type") == "code":
                method_src = "".join(cells[method_ci].get("source", []))
            else:
                method_src = "".join(cell.get("source", []))

            if _is_display_only_cell(method_src) and not (spec and "method_cell_index" in spec):
                for back in range(ci - 1, -1, -1):
                    if cells[back].get("cell_type") == "code":
                        cand_src = "".join(cells[back].get("source", []))
                        if not _is_display_only_cell(cand_src) and len(cand_src.splitlines()) >= 6:
                            method_src = cand_src
                            break

            slug = spec["slug"] if spec else f"auto_{_slugify(nb_path.stem)}_{sha_short[:8]}"
            title = (
                spec["title"]
                if spec
                else (_extract_title_from_code(method_src) or f"{nb_path.stem} (cell {ci})")
            )
            explanation = (
                spec["explanation"]
                if spec
                else _extract_explanation_auto(cells, ci, method_src)
            )
            effective_drive_id = (spec.get("drive_id") if spec else None) or drive_id
            source_name = (spec.get("source_name") if spec else None) or nb_path.name

            asset_path = queue_assets_dir / f"{slug}.png"
            asset_path.write_bytes(png_bytes)

            entries.append(
                {
                    "slug": slug,
                    "title": title,
                    "source_name": source_name,
                    "drive_id": effective_drive_id,
                    "colab_url": _colab_url(effective_drive_id),
                    "cell_index": ci,
                    "output_index": oi,
                    "image_sha256": sha_full,
                    "asset_relpath": f"aux_files/experiments/queue_assets/{slug}.png",
                    "published_relpath": f"aux_files/docs/experiments/{slug}.png",
                    "method_code": _clean_method_snippet(method_src),
                    "explanation": explanation,
                    "published_date": None,
                }
            )
    return entries


def ingest_notebooks(
    notebook_paths: List[pathlib.Path],
    manifest_path: pathlib.Path,
    queue_assets_dir: pathlib.Path,
    docs_assets_dir: Optional[pathlib.Path] = None,
    drive_ids: Optional[Dict[pathlib.Path, str]] = None,
    require_claim_match: bool = True,
) -> Dict[str, Any]:
    """Ingest compiled `.ipynb` plots into `book_manifest.json` with SHA-256 deduplication."""
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"version": 1, "chapters": []}

    chapters: List[Dict[str, Any]] = manifest.get("chapters", [])
    by_sha: Dict[str, Dict[str, Any]] = {ch["image_sha256"]: ch for ch in chapters}
    by_slug: Dict[str, Dict[str, Any]] = {ch["slug"]: ch for ch in chapters}
    curated_order = {s["slug"]: idx + 1 for idx, s in enumerate(CURATED_CHAPTER_SPECS)}

    added = 0
    updated = 0
    for nb_path in notebook_paths:
        if not nb_path.exists() or nb_path.suffix.lower() != ".ipynb":
            continue
        did = (drive_ids or {}).get(nb_path)
        extracted = extract_compiled_entries_from_notebook(
            nb_path,
            queue_assets_dir=queue_assets_dir,
            drive_id=did,
            require_claim_match=require_claim_match,
        )
        for item in extracted:
            sha = item["image_sha256"]
            slug = item["slug"]
            if sha in by_sha:
                # Already tracked with identical binary plot
                continue
            if slug in by_slug:
                # Existing chapter got an updated compiled plot (e.g., refreshed notebook)
                existing = by_slug[slug]
                existing["image_sha256"] = sha
                existing["method_code"] = item["method_code"]
                existing["explanation"] = item["explanation"]
                existing["colab_url"] = item["colab_url"] or existing.get("colab_url")
                if existing.get("published_date") and docs_assets_dir is not None:
                    docs_assets_dir.mkdir(parents=True, exist_ok=True)
                    src_img = queue_assets_dir / f"{slug}.png"
                    if src_img.exists():
                        shutil.copy2(src_img, docs_assets_dir / f"{slug}.png")
                by_sha[sha] = existing
                updated += 1
            else:
                chapters.append(item)
                by_sha[sha] = item
                by_slug[slug] = item
                added += 1

    # Keep curated chapters ordered cleanly first, then newly discovered chapters
    chapters.sort(
        key=lambda ch: (
            0 if ch["slug"] in curated_order else 1,
            curated_order.get(ch["slug"], 9999),
            ch["slug"],
        )
    )
    for idx, ch in enumerate(chapters, 1):
        ch["chapter_num"] = idx

    manifest["chapters"] = chapters
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"total": len(chapters), "added": added, "updated": updated}


def _wrap_book_code(code: str, max_lines: int = 26, max_width: int = 56) -> str:
    """Wrap long Python lines so the left 50% README book frame never blows out horizontally."""
    out: List[str] = []
    for raw in code.splitlines():
        if len(raw) <= max_width:
            out.append(raw)
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        pad = " " * min(indent + 4, 16)
        cur = raw
        while len(cur) > max_width:
            cut = max(cur.rfind(", ", indent, max_width), cur.rfind(" ", indent, max_width))
            if cut <= indent + 8:
                out.append(cur[: max_width - 3] + "...")
                cur = ""
                break
            out.append(cur[: cut + (1 if cur[cut] == "," else 0)].rstrip())
            cur = pad + cur[cut + 1 :].lstrip()
        if cur:
            out.append(cur)
    if len(out) > max_lines:
        out = out[: max_lines - 1] + ["# ... (more in source notebook)"]
    return "\n".join(out)


def _render_book_markdown(
    manifest: Dict[str, Any],
    img_base_url: str = DEFAULT_IMG_BASE_URL,
) -> str:
    chapters = manifest.get("chapters", [])
    published = [ch for ch in chapters if ch.get("published_date")]
    total = len(chapters)
    base = img_base_url.rstrip("/") + "/" if img_base_url else ""

    lines: List[str] = [
        BOOK_START,
        "## Daily Experiment Book (Compiled Notebooks)",
        "",
        (
            f"> **Published `{len(published)} / {total}` chapters** • Adds **1 spread per day** "
            "(pull-only from pre-compiled local & Google Drive `.ipynb` outputs). "
            "Left frame: extracted method code. Right frame: compiled plot & explanation."
        ),
        "",
    ]

    if not published:
        lines.extend(["*No chapters published yet. Run `python aux_files/scripts/build_experiment_book.py publish` to publish Chapter 1.*", "", BOOK_END])
        return "\n".join(lines)

    toc_links = []
    for ch in published:
        num = ch["chapter_num"]
        title = ch["title"]
        anchor = re.sub(r"[^a-z0-9\s-]", "", f"chapter {num:02d}  {title}".lower()).replace(" ", "-")
        toc_links.append(f"[Ch. {num:02d}](#{anchor})")
    lines.append("**Chapters:** " + " · ".join(toc_links))
    lines.append("")

    for ch in published:
        num = ch["chapter_num"]
        title = ch["title"]
        pub_date = ch["published_date"]
        source_name = ch["source_name"]
        img_src = f"{base}{ch['published_relpath']}" if base else ch["published_relpath"]
        framed_code = _wrap_book_code(ch["method_code"])

        # Zero indentation before HTML tags prevents CommonMark 4-space indented code blocks
        # from swallowing </td> or the right-hand plot frame.
        lines.extend(
            [
                f"### Chapter {num:02d} — {title}",
                f"Published: `{pub_date}` · Source: `{source_name}`",
                "",
                '<table width="100%">',
                "<tr>",
                '<th width="48%" align="left">Left Page · Method (Code)</th>',
                '<th width="52%" align="left">Right Page · Compiled Plot &amp; Explanation</th>',
                "</tr>",
                "<tr>",
                '<td width="48%" valign="top">',
                "",
                "```python",
                framed_code,
                "```",
                "",
                "</td>",
                '<td width="52%" valign="top">',
                "",
                f'<img src="{html.escape(img_src, quote=True)}" width="100%" alt="Chapter {num:02d}: {html.escape(title, quote=True)}" />',
                "",
                f"**Explanation:** {ch['explanation']}",
                "",
                "</td>",
                "</tr>",
                "</table>",
                "",
            ]
        )

    lines.append(BOOK_END)
    return "\n".join(lines)


def inject_book_into_readme(
    readme_path: pathlib.Path,
    manifest: Dict[str, Any],
    img_base_url: str = DEFAULT_IMG_BASE_URL,
) -> bool:
    """Replace only the bounded `EXPERIMENTS_BOOK` block in `README.md`."""
    content = readme_path.read_text(encoding="utf-8")
    rendered = _render_book_markdown(manifest, img_base_url=img_base_url)
    pattern = re.compile(
        re.escape(BOOK_START) + r".*?" + re.escape(BOOK_END),
        flags=re.DOTALL,
    )
    if pattern.search(content):
        new_content = pattern.sub(lambda _: rendered, content, count=1)
    else:
        anchor = "## Reproduce the Paper"
        if anchor in content:
            new_content = content.replace(anchor, rendered + "\n\n---\n\n" + anchor, 1)
        else:
            new_content = content.rstrip() + "\n\n---\n\n" + rendered + "\n"

    if new_content == content:
        return False
    readme_path.write_text(new_content, encoding="utf-8")
    return True


def publish_daily(
    manifest_path: pathlib.Path,
    readme_path: pathlib.Path,
    repo_root: pathlib.Path,
    today: Optional[str] = None,
    force_next: bool = False,
    img_base_url: str = DEFAULT_IMG_BASE_URL,
) -> Dict[str, Any]:
    """Publish at most 1 unpublished chapter per calendar day into `README.md`."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    chapters: List[Dict[str, Any]] = manifest.get("chapters", [])
    today_str = today or dt.datetime.now(dt.timezone.utc).date().isoformat()

    already_today = any(ch.get("published_date") == today_str for ch in chapters)
    published_now: Optional[str] = None

    if not already_today or force_next:
        next_ch = next((ch for ch in chapters if not ch.get("published_date")), None)
        if next_ch is not None:
            next_ch["published_date"] = today_str
            src_img = repo_root / next_ch["asset_relpath"]
            dst_img = repo_root / next_ch["published_relpath"]
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            if src_img.exists():
                shutil.copy2(src_img, dst_img)
            published_now = next_ch["slug"]
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Sync any already-published assets cleanly
    for ch in chapters:
        if ch.get("published_date"):
            src_img = repo_root / ch["asset_relpath"]
            dst_img = repo_root / ch["published_relpath"]
            if src_img.exists() and not dst_img.exists():
                dst_img.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_img, dst_img)

    readme_changed = inject_book_into_readme(readme_path, manifest, img_base_url=img_base_url)
    return {
        "today": today_str,
        "skipped_same_day": already_today and not force_next,
        "published_slug": published_now,
        "readme_changed": readme_changed,
        "published_count": sum(1 for ch in chapters if ch.get("published_date")),
        "total_count": len(chapters),
    }


def pull_gdrive_service_account(folder_id: str, out_dir: pathlib.Path) -> List[Tuple[pathlib.Path, str]]:
    """Pull `.ipynb` files from a shared Drive folder using `GDRIVE_SA_JSON` (CI safe)."""
    sa_json = os.environ.get("GDRIVE_SA_JSON", "").strip()
    if not sa_json:
        return []
    from google.oauth2 import service_account  # type: ignore
    from googleapiclient.discovery import build  # type: ignore
    from googleapiclient.http import MediaIoBaseDownload  # type: ignore

    creds = service_account.Credentials.from_service_account_info(
        json.loads(sa_json),
        scopes=["https://www.googleapis.com/auth/drive.readonly"],
    )
    service = build("drive", "v3", credentials=creds, cache_discovery=False)
    query = f"'{folder_id}' in parents and trashed = false and name contains '.ipynb'"
    res = service.files().list(q=query, fields="files(id, name, modifiedTime)").execute()
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: List[Tuple[pathlib.Path, str]] = []
    for f in res.get("files", []):
        fid, fname = f["id"], f["name"].replace("/", "_")
        dest = out_dir / f"{fid}__{fname}"
        req = service.files().get_media(fileId=fid)
        fh = io.BytesIO()
        downloader = MediaIoBaseDownload(fh, req)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        dest.write_bytes(fh.getvalue())
        downloaded.append((dest, fid))
    return downloaded


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Pull-only CLAIM Daily Experiment Book CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Scan local/downloaded .ipynb files and update queue manifest")
    p_ing.add_argument("inputs", nargs="+", help="Notebook files or directories to scan recursively")
    p_ing.add_argument("--manifest", default="aux_files/experiments/book_manifest.json")
    p_ing.add_argument("--queue-assets", default="aux_files/experiments/queue_assets")
    p_ing.add_argument("--docs-assets", default="aux_files/docs/experiments")
    p_ing.add_argument("--all-notebooks", action="store_true", help="Include non-CLAIM notebooks too")

    p_pub = sub.add_parser("publish", help="Publish up to 1 queued chapter per day into README.md")
    p_pub.add_argument("--manifest", default="aux_files/experiments/book_manifest.json")
    p_pub.add_argument("--readme", default="README.md")
    p_pub.add_argument("--date", default=None, help="Override YYYY-MM-DD UTC date")
    p_pub.add_argument("--force-next", action="store_true", help="Publish next chapter even if one was already published today")
    p_pub.add_argument("--relative-img", action="store_true", help="Use repo-relative aux_files/docs/experiments/... paths")
    p_pub.add_argument("--img-base-url", default=DEFAULT_IMG_BASE_URL)
    p_pub.add_argument("--pull-gdrive-sa", action="store_true", help="Pull fresh .ipynb files from GDRIVE_FOLDER_ID using GDRIVE_SA_JSON before publishing")

    p_ren = sub.add_parser("render", help="Re-render README.md from current manifest without advancing a day")
    p_ren.add_argument("--manifest", default="aux_files/experiments/book_manifest.json")
    p_ren.add_argument("--readme", default="README.md")
    p_ren.add_argument("--relative-img", action="store_true")
    p_ren.add_argument("--img-base-url", default=DEFAULT_IMG_BASE_URL)

    args = parser.parse_args(argv)
    repo_root = pathlib.Path(__file__).resolve().parents[2]

    if args.cmd == "ingest":
        nb_paths: List[pathlib.Path] = []
        drive_ids: Dict[pathlib.Path, str] = {}
        for raw in args.inputs:
            p = pathlib.Path(raw)
            if p.is_dir():
                for child in sorted(p.rglob("*.ipynb")):
                    nb_paths.append(child)
            elif p.is_file():
                nb_paths.append(p)
        for p in nb_paths:
            m = re.match(r"^([A-Za-z0-9_-]{20,})__", p.name)
            if m:
                drive_ids[p] = m.group(1)
        stats = ingest_notebooks(
            nb_paths,
            manifest_path=repo_root / args.manifest,
            queue_assets_dir=repo_root / args.queue_assets,
            docs_assets_dir=repo_root / args.docs_assets,
            drive_ids=drive_ids,
            require_claim_match=not args.all_notebooks,
        )
        print(json.dumps(stats, indent=2))
        return 0

    if args.cmd == "publish":
        if args.pull_gdrive_sa:
            folder_id = os.environ.get("GDRIVE_FOLDER_ID", "").strip()
            if folder_id and os.environ.get("GDRIVE_SA_JSON", "").strip():
                tmp_dir = repo_root / "work" / "gdrive_book_pull"
                pulled = pull_gdrive_service_account(folder_id, tmp_dir)
                if pulled:
                    ingest_notebooks(
                        [p for p, _ in pulled],
                        manifest_path=repo_root / args.manifest,
                        queue_assets_dir=repo_root / "aux_files/experiments/queue_assets",
                        docs_assets_dir=repo_root / "aux_files/docs/experiments",
                        drive_ids={p: fid for p, fid in pulled},
                    )
        img_base = "" if args.relative_img else args.img_base_url
        res = publish_daily(
            manifest_path=repo_root / args.manifest,
            readme_path=repo_root / args.readme,
            repo_root=repo_root,
            today=args.date,
            force_next=args.force_next,
            img_base_url=img_base,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "render":
        manifest = json.loads((repo_root / args.manifest).read_text(encoding="utf-8"))
        img_base = "" if args.relative_img else args.img_base_url
        changed = inject_book_into_readme(repo_root / args.readme, manifest, img_base_url=img_base)
        print(json.dumps({"readme_changed": changed}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
