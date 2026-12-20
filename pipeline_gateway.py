"""
3-Layer Evaluation Pipeline Gateway: evalstats -> CLAIM v2.6.2 -> RCLAIM
Reuses frozen claim_core.py & claim_fast.py without modifying them.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from scipy import stats

import claim_core as C
import claim_fast as F

# Live v2.6.2 SHA-256 hashes from /content/CLAIM
FROZEN_SHA256 = {
    "claim_core.py": "c630e0b948ba47a310edd088229f85805b3b4ee7ab7c7000d140cc136d914c28",
    "claim_fast.py": "e104800b6ea704ce03e325a5b25015512c32626942cac11a867558d3428ffde4",
}


class SecurityViolationError(RuntimeError):
    """Raised on frozen core tampering, manifest mutation, splitting, or ledger replay."""


@dataclass(frozen=True)
class ProjectManifest:
    project_id: str
    family_H: tuple[str, ...]
    alpha: float = 0.05
    p0: float = 0.55
    ood_lcb_min: float = 0.50
    ood_delta_max: float = 0.10
    p3_min_retention: float = 0.20
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def m(self) -> int:
        return len(self.family_H)

    @property
    def manifest_sha256(self) -> str:
        payload = json.dumps(
            {
                "project_id": self.project_id,
                "family_H": list(self.family_H),
                "alpha": self.alpha,
                "p0": self.p0,
                "ood_lcb_min": self.ood_lcb_min,
                "ood_delta_max": self.ood_delta_max,
                "p3_min_retention": self.p3_min_retention,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class RCLAIMDiagnostic:
    project_id: str
    manifest_sha256: str
    hypothesis_id: str
    locked_m: int
    claim: Literal[False]
    status: str
    n_clean_test: int
    k_clean_test: int
    acc_cal_clean: float
    acc_test_clean: float
    lcb_test: float
    cp_upper: float
    published_null: bool
    n_req: int | None
    pval_p55: float
    diagnosis_tags: tuple[str, ...]

    def __post_init__(self) -> None:
        assert self.claim is False, "HARD INVARIANT VIOLATED: RCLAIM must NEVER emit claim=True!"


def required_sample_size_bonferroni(
    p_hat: float,
    m: int,
    alpha: float = 0.05,
    p0: float = 0.55,
    target_power: float = 0.80,
) -> int | None:
    if p_hat <= p0 + 1e-6 or p_hat >= 1.0:
        return None
    alpha_m = alpha / max(m, 1)
    z_a = float(stats.norm.ppf(1.0 - alpha_m))
    z_b = float(stats.norm.ppf(target_power))
    num = (z_a * math.sqrt(p0 * (1.0 - p0)) + z_b * math.sqrt(p_hat * (1.0 - p_hat))) ** 2
    lo, hi = 50, max(200, int(math.ceil(num / ((p_hat - p0) ** 2))) * 3)
    while hi < 5_000_000:
        crit = int(stats.binom.isf(alpha_m, hi, p0))
        if float(stats.binom.sf(crit, hi, p_hat)) >= target_power:
            break
        lo, hi = hi, hi * 2
    else:
        return None
    ans = hi
    while lo <= hi:
        mid = (lo + hi) // 2
        crit = int(stats.binom.isf(alpha_m, mid, p0))
        if float(stats.binom.sf(crit, mid, p_hat)) >= target_power:
            ans, hi = mid, mid - 1
        else:
            lo = mid + 1
    return int(ans)


def plan_with_evalstats(p1: float, n: int, m: int, alpha: float = 0.05, p0: float = 0.55) -> dict[str, Any]:
    """Upstream planning layer: sizes at alpha/m and reports single- vs 3-gate joint power."""
    alpha_m = alpha / max(m, 1)
    crit = int(stats.binom.isf(alpha_m, n, p0))
    single_power = float(stats.binom.sf(crit, n, p1))
    return {
        "p1": p1,
        "p0": p0,
        "n": n,
        "m": m,
        "alpha": alpha,
        "alpha_bonf": alpha_m,
        "single_gate_power": round(single_power, 4),
        "joint_3gate_power_approx": round(single_power ** 3, 4),
        "n_req_single_80pct": required_sample_size_bonferroni(p1, m, alpha=alpha, p0=p0, target_power=0.80),
        "note": "Excludes non-statistical gates (leakage, selection bias, OOD shift, ledger).",
    }


def next_experiment_decision(diag: dict[str, Any]) -> dict[str, Any]:
    """Cross-experiment loop router: only STAT/UNDERPOWERED failures may loop to new data."""
    tags = set(diag.get("diagnosis_tags", ()))
    non_stat = tags & {"P3_CLASS_COLLAPSE", "LEAKAGE", "SELECTION", "OOD_SHIFT_DETECTED"}
    if non_stat:
        return {"action": "FIX_UPSTREAM", "allow_loop": False, "reason": sorted(non_stat)}
    if "UNDERPOWERED_SAMPLE" in tags or diag.get("n_req") is not None:
        return {
            "action": "RE_SIZE_NEW_EXPERIMENT",
            "allow_loop": True,
            "n_req": diag.get("n_req"),
            "rule": "Collect NEW data with a pre-registered alpha-spending schedule.",
        }
    return {"action": "PUBLISH_NULL_OR_STOP", "allow_loop": False, "reason": sorted(tags)}


class PipelineGateway:
    """Zero-Trust orchestrator wrapping frozen CLAIM v2.6.2 core + RCLAIM diagnostics."""

    def __init__(self, state_dir: str | Path = "/tmp/pipeline_gateway_state") -> None:
        self._verify_core_integrity()
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _verify_core_integrity() -> None:
        core_dir = Path(inspect.getfile(C)).resolve().parent
        for fname, expected in FROZEN_SHA256.items():
            actual = hashlib.sha256((core_dir / fname).read_bytes()).hexdigest()
            if actual != expected:
                raise SecurityViolationError(f"Frozen core integrity mismatch for {fname}: {actual} != {expected}")

    def _manifest_path(self, project_id: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_.-]", "_", project_id)
        return self.state_dir / f"manifest_{safe}.json"

    def register_project_manifest(self, manifest: ProjectManifest) -> str:
        if manifest.m < 1 or len(set(manifest.family_H)) != manifest.m:
            raise SecurityViolationError("Invalid ProjectManifest family_H.")
        mpath = self._manifest_path(manifest.project_id)
        if mpath.exists():
            existing = json.loads(mpath.read_text(encoding="utf-8"))
            if existing["manifest_sha256"] != manifest.manifest_sha256:
                raise SecurityViolationError(f"Manifest mutation/splitting blocked for '{manifest.project_id}'.")
            return existing["manifest_sha256"]
        record = {
            **asdict(manifest),
            "family_H": list(manifest.family_H),
            "locked_m": manifest.m,
            "manifest_sha256": manifest.manifest_sha256,
            "evaluated_hypotheses": {},
        }
        mpath.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return manifest.manifest_sha256

    def certify_and_diagnose(
        self,
        project_id: str,
        cal_wins: dict[str, Any],
        test_wins: dict[str, Any],
        cal_ids: list[str],
        test_ids: list[str],
        train_ids: list[str] | None = None,
        ood_wins: dict[str, Any] | None = None,
        ood_ids: list[str] | None = None,
        require_ood: bool = False,
        manifest_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Delegates certification directly to frozen claim_core.evaluate_hypotheses(...)."""
        mpath = self._manifest_path(project_id)
        if not mpath.exists():
            raise SecurityViolationError(f"Unregistered project_id '{project_id}'.")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        if manifest_sha256 is not None and manifest["manifest_sha256"] != manifest_sha256:
            raise SecurityViolationError("Manifest SHA-256 mismatch.")

        locked_family = set(manifest["family_H"])
        unknown = set(cal_wins.keys()) - locked_family
        if unknown:
            raise SecurityViolationError(f"Unregistered hypothesis IDs: {sorted(unknown)}")
        burned = set(cal_wins.keys()) & set(manifest["evaluated_hypotheses"].keys())
        if burned:
            raise SecurityViolationError(f"Ledger violation — already evaluated: {sorted(burned)}")

        locked_m = int(manifest["locked_m"])
        alpha = float(manifest["alpha"])
        p0 = float(manifest["p0"])

        # Delegate directly to frozen CLAIM v2.6.2
        df = C.evaluate_hypotheses(
            cal_wins=cal_wins,
            test_wins=test_wins,
            cal_ids=cal_ids,
            test_ids=test_ids,
            train_ids=train_ids,
            ood_wins=ood_wins,
            ood_ids=ood_ids,
            ledger=C.ValidationLedger(),
            require_ood=require_ood,
            family_size=locked_m,
        )

        alpha_bonf = alpha / locked_m
        claim_decisions: dict[str, dict[str, Any]] = {}
        rclaim_diagnostics: dict[str, dict[str, Any]] = {}
        loop_decisions: dict[str, dict[str, Any]] = {}

        for _, row in df.iterrows():
            hid = str(row["hypothesis"])
            claimed = bool(row["claim"]) and str(row["scope_status"]).startswith(("CONFIRMED", "IN_DOMAIN_ONLY"))
            status = str(row["scope_status"])
            n_clean = int(row.get("n_test_clean", len(test_wins[hid])))
            acc_cal = float(row.get("acc_cal_clean", 0.0))
            acc_test = float(row.get("acc_test_clean", 0.0))
            k_clean = int(round(acc_test * n_clean))
            lcb_test = float(row.get("lcb_bonf_test", 0.0))
            pval = float(row.get("p_exact_test", 1.0))

            claim_decisions[hid] = {
                "hypothesis_id": hid,
                "claim": claimed,
                "scope_status": status,
                "locked_m": locked_m,
                "lcb_bonf_test": lcb_test,
                "acc_cal_clean": acc_cal,
                "acc_test_clean": acc_test,
            }

            if not claimed:
                cp_upper = (
                    float(stats.beta.ppf(1.0 - alpha_bonf, k_clean + 1, n_clean - k_clean))
                    if k_clean < n_clean
                    else 1.0
                )
                n_req = required_sample_size_bonferroni(acc_test, locked_m, alpha=alpha, p0=p0)
                tags: list[str] = []
                if "LEAKAGE" in status:
                    tags.append("LEAKAGE")
                if "SELECTION" in status:
                    tags.append("SELECTION")
                if "OOD" in status:
                    tags.append("OOD_SHIFT_DETECTED")
                if acc_test > p0 and (n_req is None or n_clean < n_req):
                    tags.append("UNDERPOWERED_SAMPLE")
                pub_null = (n_clean >= 50) and (cp_upper < 0.52)
                if pub_null:
                    tags.append("PUBLISHED_NULL_CERTIFIED")

                diag = asdict(
                    RCLAIMDiagnostic(
                        project_id=project_id,
                        manifest_sha256=manifest["manifest_sha256"],
                        hypothesis_id=hid,
                        locked_m=locked_m,
                        claim=False,
                        status=status,
                        n_clean_test=n_clean,
                        k_clean_test=k_clean,
                        acc_cal_clean=round(acc_cal, 4),
                        acc_test_clean=round(acc_test, 4),
                        lcb_test=round(lcb_test, 4),
                        cp_upper=round(cp_upper, 4),
                        published_null=pub_null,
                        n_req=n_req,
                        pval_p55=pval,
                        diagnosis_tags=tuple(tags),
                    )
                )
                rclaim_diagnostics[hid] = diag
                loop_decisions[hid] = next_experiment_decision(diag)

            manifest["evaluated_hypotheses"][hid] = {
                "claim": claimed,
                "scope_status": status,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }

        mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {
            "project_id": project_id,
            "manifest_sha256": manifest["manifest_sha256"],
            "locked_m": locked_m,
            "claim_decisions": claim_decisions,
            "rclaim_diagnostics": rclaim_diagnostics,
            "loop_decisions": loop_decisions,
        }


if __name__ == "__main__":
    print("[plan]", plan_with_evalstats(p1=0.65, n=300, m=3))
    gw = PipelineGateway("/tmp/pipeline_gateway_selftest")
    pm = ProjectManifest(project_id="v262_selftest", family_H=("H_pass", "H_null"))
    m_sha = gw.register_project_manifest(pm)

    n = 200
    c_ids = [f"c_{i}" for i in range(n)]
    t_ids = [f"t_{i}" for i in range(n)]
    res = gw.certify_and_diagnose(
        "v262_selftest",
        cal_wins={"H_pass": [1] * 160 + [0] * 40, "H_null": [1] * 85 + [0] * 115},
        test_wins={"H_pass": [1] * 160 + [0] * 40, "H_null": [1] * 85 + [0] * 115},
        cal_ids=c_ids,
        test_ids=t_ids,
        require_ood=False,
        manifest_sha256=m_sha,
    )
    assert res["claim_decisions"]["H_pass"]["claim"] is True
    assert res["claim_decisions"]["H_null"]["claim"] is False
    assert res["rclaim_diagnostics"]["H_null"]["claim"] is False
    print("pipeline_gateway.py self-test PASSED.")
