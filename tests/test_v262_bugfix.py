"""v2.6.2 bug-fix-only release: pin tests (K1-K5 kept fixes, P1-P6 pinned v2.6.1 behaviors)."""
import numpy as np, pandas as pd, pytest
import claim_core as C

def _wins(n=100, k=80): return [1] * k + [0] * (n - k)
def _ids(prefix, n=100): return [f"{prefix}{i}" for i in range(n)]
def _split(n, flag_frac, raw, clean):
    nf = int(n * flag_frac); nc = n - nf; kc = round(clean * nc); kf = round(raw * n) - kc
    fl = np.zeros(n, bool); fl[:nf] = True; w = np.zeros(n, int); w[nf:nf + kc] = 1; w[:kf] = 1; return w, fl

def test_K1_missing_ood_never_sets_cross_domain_confirmed():
    row = C.evaluate_hypotheses({"h": _wins()}, {"h": _wins()}, _ids("c"), _ids("t"),
                                ledger=C.ValidationLedger(), require_ood=False).iloc[0]
    assert row["scope_status"] == "IN_DOMAIN_ONLY" and bool(row["in_domain_confirmed"]) is True
    assert bool(row["cross_domain_confirmed"]) is False and bool(row["ood_blocked"]) is False and bool(row["ood_evaluated"]) is False

def test_K2_explicit_ledger_required_and_persistent(tmp_path):
    kw = dict(cal_wins={"h": _wins()}, test_wins={"h": _wins()}, cal_ids=_ids("c"), test_ids=_ids("t"), require_ood=False)
    ledger = C.ValidationLedger(); C.evaluate_hypotheses(ledger=ledger, **kw)
    path = str(tmp_path / "ledger.json"); ledger.save(path)
    with pytest.raises(RuntimeError, match="split fishing"):
        C.evaluate_hypotheses(ledger=C.ValidationLedger.load(path), **kw)
    with pytest.raises(ValueError, match="ledger must be supplied"):
        C.evaluate_hypotheses(**kw)

def test_K3_family_size_and_metadata_columns():
    row = C.evaluate_hypotheses({"h": _wins()}, {"h": _wins()}, _ids("c"), _ids("t"),
                                ledger=C.ValidationLedger(), require_ood=False, family_size=25).iloc[0]
    assert int(row["family_size"]) == 25 and row["alpha_bonf"] == pytest.approx(round(C.ALPHA / 25, 6))
    assert row["thr"] == C.THR and row["alpha"] == C.ALPHA and row["min_clean_n"] == C.MIN_CLEAN_N
    assert bool(row["frozen_parameters"]) is True and bool(row["ood_evaluated"]) is False and row["ledger_id"] and row["ledger_token"]
    with pytest.raises(ValueError, match="at least the number of hypotheses"):
        C.evaluate_hypotheses({"a": _wins(), "b": _wins()}, {"a": _wins(), "b": _wins()}, _ids("c"), _ids("t"),
                              ledger=C.ValidationLedger(), require_ood=False, family_size=1)

def test_K4_strict_input_validation():
    with pytest.raises(ValueError): C.clopper_pearson_lcb(50.5, 100, 0.05)
    with pytest.raises(ValueError):
        C.evaluate_hypotheses({"h": [1, 0, 1 + 100j]}, {"h": [1, 0, 1]}, ["c0", "c1", "c2"], ["t0", "t1", "t2"],
                              ledger=C.ValidationLedger(), require_ood=False)
    with pytest.raises(TypeError): C.ValidationLedger().check_splits("abcde", ["t0"])
    with pytest.raises(TypeError): C.TextPromptShortcutDetector().flag_shortcuts("single string", ["x"])

def test_K5_sanitizer_protects_id_label_columns_and_rejects_duplicates():
    rng = np.random.default_rng(0); n = 80
    df = pd.DataFrame({"id": np.arange(n), "id_num": np.arange(n), "win": rng.integers(0, 2, n),
                       "words_diff": rng.normal(size=n), "feature_x": rng.normal(size=n), "feature_y": rng.normal(size=n)})
    assert C.TextLengthSanitizer(("words_diff",)).fit(df).feature_cols_ == ["feature_x", "feature_y"]
    dup = pd.DataFrame([[1.0, 2.0, 3.0]], columns=["words_diff", "feature_x", "feature_x"])
    with pytest.raises(ValueError, match="duplicate column"):
        C.TextLengthSanitizer(("words_diff",)).fit(dup, feature_cols=["feature_x"])

def test_P1_selection_guard_straddle_clause_kept_large_n():
    wc, fc = _split(3000, .2, .545, .59); wt, ft = _split(3000, .2, .545, .59)
    d = C.evaluate_hypotheses({"h": wc}, {"h": wt}, _ids("c", 3000), _ids("t", 3000), leakage_flag=fc, test_leakage_flag=ft,
                              ledger=C.ValidationLedger(), require_ood=False).iloc[0]
    assert bool(d["claim"]) is False and bool(d["selection_bias_blocked"]) is True
    assert d["scope_status"].startswith("REJECTED_CAL_SELECTION_BIAS")

def test_P2_tic_detector_pattern_unchanged():
    det = C.TextPromptShortcutDetector()
    flagged = ["Well \u2014 that was unexpected.", "a -- b", "and so...", "a tapestry of"]
    clean = ["The years 1990\u20132000 saw growth.", "Pages 10\u201320 cover this.", "He paid \u20ac5\u201310 per unit.",
             "tapestries of the era", "Wait . . . what?", "a - - b", "tap\u0435stry"]
    assert det.flag_shortcuts(flagged, ["plain"] * len(flagged)).all()
    assert not det.flag_shortcuts(clean, ["plain"] * len(clean)).any()

def test_P3_ood_shift_is_two_sided():
    wc, wt = _split(400, 0, .62, .62)[0], _split(400, 0, .62, .62)[0]; wo = _split(300, 0, .78, .78)[0]
    d = C.evaluate_hypotheses({"h": wc}, {"h": wt}, _ids("c", 400), _ids("t", 400), ood_wins={"h": wo}, ood_ids=_ids("o", 300),
                              ledger=C.ValidationLedger(), require_ood=True).iloc[0]
    assert bool(d["in_domain_confirmed"]) is True and bool(d["cross_domain_confirmed"]) is False
    assert d["scope_status"].startswith("REJECTED_OOD (SHIFT")

def test_P4_ood_leakage_guard_judged_at_thr_not_thr_minus_margin():
    wc, wt = _split(400, 0, .62, .62)[0], _split(400, 0, .62, .62)[0]; wo, fo = _split(400, .2, .52, .46)
    d = C.evaluate_hypotheses({"h": wc}, {"h": wt}, _ids("c", 400), _ids("t", 400), ood_wins={"h": wo}, ood_ids=_ids("o", 400),
                              ood_leakage_flag=fo, ledger=C.ValidationLedger(), require_ood=True).iloc[0]
    assert bool(d["leakage_blocked"]) is False

def test_P5_outputs_rounded_to_four_decimals():
    d = C.evaluate_hypotheses({"h": _wins(261, 167)}, {"h": _wins(261, 167)}, _ids("c", 261), _ids("t", 261),
                              ledger=C.ValidationLedger(), require_ood=False, alpha=C.ALPHA / 25).iloc[0]
    assert d["lcb_bonf_cal"] == round(float(d["lcb_bonf_cal"]), 4)

def test_P6_decision_uses_unrounded_lcb():
    d = C.evaluate_hypotheses({"h": _wins(261, 167)}, {"h": _wins(261, 167)}, _ids("c", 261), _ids("t", 261),
                              ledger=C.ValidationLedger(), require_ood=False, alpha=C.ALPHA / 25).iloc[0]
    assert bool(d["claim"]) is False


def test_ultrafeedback_dataset_pinning(monkeypatch, tmp_path):
    import os, re, sys
    sims_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sims")
    if sims_dir not in sys.path:
        sys.path.insert(0, sims_dir)
    import ultrafeedback_audit as U

    assert re.fullmatch(r"[0-9a-f]{40}", U.DATASET_REV)
    assert U.DATASET_FILE == "data/train-00000-of-00001.parquet"

    calls = {}

    def fake_download(repo_id, filename, **kw):
        calls["repo_id"] = repo_id
        calls["filename"] = filename
        calls["repo_type"] = kw.get("repo_type")
        calls["revision"] = kw.get("revision")
        raise RuntimeError("stop_after_download_check")

    monkeypatch.setattr(U, "hf_hub_download", fake_download)
    with pytest.raises(RuntimeError, match="stop_after_download_check"):
        U.run_audit(str(tmp_path))

    assert calls == {
        "repo_id": U.DATASET_ID,
        "filename": U.DATASET_FILE,
        "repo_type": "dataset",
        "revision": U.DATASET_REV,
    }


def test_ultrafeedback_without_huggingface_hub(monkeypatch, tmp_path):
    import importlib, os, sys
    sims_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sims")
    if sims_dir not in sys.path:
        sys.path.insert(0, sims_dir)
    import ultrafeedback_audit as U

    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    importlib.reload(U)
    try:
        assert U.hf_hub_download is None
        with pytest.raises(ImportError, match=r"pip install '\.\[audit\]'"):
            U.run_audit(str(tmp_path))

        calls = {}
        def fake_download(repo_id, filename, **kw):
            calls["revision"] = kw.get("revision")
            raise RuntimeError("stop_after_download_check")

        monkeypatch.setattr(U, "hf_hub_download", fake_download)
        with pytest.raises(RuntimeError, match="stop_after_download_check"):
            U.run_audit(str(tmp_path))
        assert calls["revision"] == U.DATASET_REV
    finally:
        monkeypatch.undo()
        importlib.reload(U)
