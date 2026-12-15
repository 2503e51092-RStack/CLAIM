import base64
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "aux_files" / "scripts"))

import build_experiment_book as B  # noqa: E402

# Minimal valid 1x1 transparent PNG bytes
PNG_1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
PNG_2 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)


def _make_nb(path: pathlib.Path, code: str, png_bytes: bytes, md: str = "# Claim Test Plot") -> None:
    nb = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [md]},
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "source": [code],
                "outputs": [
                    {
                        "output_type": "display_data",
                        "metadata": {},
                        "data": {"image/png": base64.b64encode(png_bytes).decode("ascii")},
                    }
                ],
            },
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(nb), encoding="utf-8")


def test_ingest_deduplicates_identical_png_and_skips_non_claim(tmp_path: pathlib.Path) -> None:
    nb_a = tmp_path / "claim_exp_a.ipynb"
    nb_b = tmp_path / "claim_exp_b_copy.ipynb"
    nb_c = tmp_path / "claim_exp_c.ipynb"
    nb_other = tmp_path / "unrelated_weather.ipynb"

    _make_nb(nb_a, "import claim_core\nprint('ok')", PNG_1, md="# Alpha Experiment")
    _make_nb(nb_b, "import claim_core\nprint('dup copy')", PNG_1, md="# Alpha Copy")
    _make_nb(nb_c, "import claim_fast\nprint('second')", PNG_2, md="# Beta Experiment")
    _make_nb(nb_other, "import math\nprint(math.pi)", PNG_2, md="# Weather Plot")

    manifest_path = tmp_path / "aux_files" / "experiments" / "book_manifest.json"
    queue_dir = tmp_path / "aux_files" / "experiments" / "queue_assets"

    stats = B.ingest_notebooks(
        [nb_a, nb_b, nb_c, nb_other],
        manifest_path=manifest_path,
        queue_assets_dir=queue_dir,
    )
    assert stats == {"total": 2, "added": 2, "updated": 0}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["chapters"]) == 2
    assert (queue_dir / f"{manifest['chapters'][0]['slug']}.png").exists()


def test_publish_one_per_day_and_preserve_readme_bounds(tmp_path: pathlib.Path) -> None:
    nb_1 = tmp_path / "claim_day1.ipynb"
    nb_2 = tmp_path / "claim_day2.ipynb"
    _make_nb(nb_1, "import claim_core\nx = 1", PNG_1, md="# Day One Exp")
    _make_nb(nb_2, "import claim_core\nx = 2", PNG_2, md="# Day Two Exp")

    manifest_path = tmp_path / "aux_files" / "experiments" / "book_manifest.json"
    queue_dir = tmp_path / "aux_files" / "experiments" / "queue_assets"
    readme_path = tmp_path / "README.md"
    readme_path.write_text("# Header\n\nIntro paragraph.\n\n## Reproduce the Paper\nFooter.\n", encoding="utf-8")

    B.ingest_notebooks([nb_1, nb_2], manifest_path=manifest_path, queue_assets_dir=queue_dir)

    # Day 1: publishes exactly 1 chapter
    res1 = B.publish_daily(manifest_path, readme_path, tmp_path, today="2026-12-16", img_base_url="")
    assert res1["published_count"] == 1
    assert res1["skipped_same_day"] is False
    text1 = readme_path.read_text(encoding="utf-8")
    assert text1.startswith("# Header\n\nIntro paragraph.")
    assert text1.rstrip().endswith("## Reproduce the Paper\nFooter.")
    assert '<td width="48%" valign="top">' in text1
    assert '<td width="52%" valign="top">' in text1
    assert "Open in Colab" not in text1
    assert "### Chapter 01" in text1
    assert "### Chapter 02" not in text1

    # Same day re-run: strictly idempotent (1 per day!)
    res1_again = B.publish_daily(manifest_path, readme_path, tmp_path, today="2026-12-16", img_base_url="")
    assert res1_again["skipped_same_day"] is True
    assert res1_again["published_count"] == 1
    assert res1_again["readme_changed"] is False

    # Day 2: unlocks Chapter 02
    res2 = B.publish_daily(manifest_path, readme_path, tmp_path, today="2026-12-17", img_base_url="")
    assert res2["skipped_same_day"] is False
    assert res2["published_count"] == 2
    text2 = readme_path.read_text(encoding="utf-8")
    assert "### Chapter 01" in text2
    assert "### Chapter 02" in text2
    assert (tmp_path / "aux_files" / "docs" / "experiments" / f"{res2['published_slug']}.png").exists()
