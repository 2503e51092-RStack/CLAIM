import json
import os
import subprocess
import sys

import numpy as np
import pytest

import claim_cli


def test_cli_verify_frozen_checksums():
    assert claim_cli.main(["verify"]) == 0


def test_cli_audit_refuses_unsplit_csv(tmp_path):
    rows = ["prompt,output_a,output_b,winner"]
    for i in range(140):
        w = "A" if i < 105 else "B"
        rows.append(f"p{i},short answer {i},another reply {i},{w}")
    csv_path = tmp_path / "unsplit.csv"
    csv_path.write_text("\n".join(rows), encoding="utf-8")

    with pytest.raises(ValueError, match="Refusing to invent an in-process random split"):
        claim_cli.main(["audit", str(csv_path), "--json"])


def test_cli_audit_split_col_and_hashes(tmp_path, capsys):
    rows = ["id,split,output_a,output_b,winner"]
    for i in range(70):
        w = "A" if i < 55 else "B"
        rows.append(f"c_{i},cal,short answer {i},another reply {i},{w}")
    for i in range(70):
        w = "A" if i < 55 else "B"
        rows.append(f"t_{i},test,short answer {i},another reply {i},{w}")
    csv_path = tmp_path / "presplit.csv"
    csv_path.write_text("\n".join(rows), encoding="utf-8")

    rc = claim_cli.main(["audit", str(csv_path), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["in_domain_confirmed"] is True
    assert out["scope_status"] == "IN_DOMAIN_ONLY"
    assert out["length_residualized_in_gate"] is False
    assert len(out["split_hashes"]["cal_sha256"]) == 64
    assert len(out["split_hashes"]["test_sha256"]) == 64


def test_cli_audit_separate_csvs_with_score_col_residualization(tmp_path, capsys):
    # Ground truth is 'A' 50% of the time; output_a is longer when ground truth is 'A',
    # and raw score is length confound + noise (raw score > 0 tracks winner ~100%,
    # while residualized score removes the length confound and drops to chance).
    rng = np.random.default_rng(7)

    def write_split(path, prefix, n):
        rows = ["id,output_a,output_b,winner,score"]
        for i in range(n):
            is_a = (i % 2 == 0)
            a_txt = " ".join(["word"] * (12 if is_a else 4))
            b_txt = " ".join(["word"] * (4 if is_a else 12))
            w = "A" if is_a else "B"
            wd = len(a_txt.split()) - len(b_txt.split())
            raw_score = float(wd + rng.normal(0.0, 1.5))
            rows.append(f"{prefix}_{i},{a_txt},{b_txt},{w},{raw_score:.6f}")
        path.write_text("\n".join(rows), encoding="utf-8")

    tr_p = tmp_path / "train.csv"
    cal_p = tmp_path / "cal.csv"
    tst_p = tmp_path / "test.csv"
    write_split(tr_p, "tr", 80)
    write_split(cal_p, "cal", 70)
    write_split(tst_p, "tst", 70)

    with pytest.raises(ValueError, match="requires a separate training split"):
        claim_cli.main([
            "audit",
            "--cal-csv", str(cal_p),
            "--test-csv", str(tst_p),
            "--score-col", "score",
            "--json",
        ])

    rc = claim_cli.main([
        "audit",
        "--cal-csv", str(cal_p),
        "--test-csv", str(tst_p),
        "--train-csv", str(tr_p),
        "--score-col", "score",
        "--json",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["length_residualized_in_gate"] is True
    assert out["length_sanitizer_fit_split"] == "train"
    assert out["in_domain_confirmed"] is False


def test_cli_plan_template():
    prof = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "profiles", "client_profile_template.json")
    cli_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "claim_cli.py")
    res = subprocess.run([sys.executable, cli_path, "plan", prof], capture_output=True, text=True)
    assert res.returncode == 0
    payload = json.loads(res.stdout)
    assert payload["plan"]["status"] == "VALIDATED"
