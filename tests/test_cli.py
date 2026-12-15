import json
import os
import subprocess
import sys

import claim_cli


def test_cli_verify_frozen_checksums():
    assert claim_cli.main(["verify"]) == 0


def test_cli_audit_csv(tmp_path, capsys):
    rows = ["prompt,output_a,output_b,winner"]
    for i in range(140):
        w = "A" if i < 105 else "B"
        rows.append(f"p{i},short answer {i},another reply {i},{w}")
    csv_path = tmp_path / "eval.csv"
    csv_path.write_text("\n".join(rows), encoding="utf-8")

    rc = claim_cli.main(["audit", str(csv_path), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["in_domain_confirmed"] is True
    assert out["scope_status"] == "IN_DOMAIN_ONLY"


def test_cli_plan_template():
    prof = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "profiles", "client_profile_template.json")
    cli_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "claim_cli.py")
    res = subprocess.run([sys.executable, cli_path, "plan", prof], capture_output=True, text=True)
    assert res.returncode == 0
    payload = json.loads(res.stdout)
    assert payload["plan"]["status"] == "VALIDATED"
