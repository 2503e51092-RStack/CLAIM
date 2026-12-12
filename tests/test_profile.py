import copy, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "profiles"))
import profile_check as P

TEMPLATE = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "profiles", "client_profile_template.json")))

def test_template_is_valid_and_reference_config():
    e, w, n, plan = P.check(copy.deepcopy(TEMPLATE))
    assert not e and plan["status"] == "VALIDATED"
    assert abs(plan["minimum_detectable_true_win_rate"] - 0.68) < 0.01   # N=250, m=14 (Table 1)

def test_changed_constant_needs_evidence():
    p = copy.deepcopy(TEMPLATE); p["constants"]["thr"] = 0.52
    e, w, n, plan = P.check(p)
    assert not e and plan["status"] == "NOT VALIDATED"
    p["validation_evidence"]["simulations_rerun_for_this_profile"] = True
    assert P.check(p)[3]["status"] == "VALIDATED"

def test_bad_values_and_domains():
    p = copy.deepcopy(TEMPLATE); p["constants"]["alpha"] = 1.5
    assert P.check(p)[0]
    p = copy.deepcopy(TEMPLATE); p["leakage_filter"]["label_free"] = False
    assert P.check(p)[0]
    p = copy.deepcopy(TEMPLATE); p["domain"] = "vision"
    assert P.check(p)[3]["status"] == "NOT VALIDATED"

def test_simulation_controls_error_at_template():
    res = P.simulate(copy.deepcopy(TEMPLATE), 5000)
    assert res["all_null_at_threshold"]["family_wise_false_claim"]["cal"] <= 0.06
    assert res["all_null_at_threshold"]["family_wise_false_claim"]["cross_domain"] <= 0.01

def test_fingerprint_changes_with_content():
    p = copy.deepcopy(TEMPLATE); f = P.fingerprint(p); p["constants"]["alpha"] = 0.1
    assert P.fingerprint(p) != f

def test_tier_validation_and_input_guards():
    # 1. Binomial sawtooth clearance: p=0.65, m=14, thr=0.55, alpha=0.05, min_n=20, target=0.80 -> >= 385
    assert P.min_pairs(0.65, 14, 0.55, 0.05, 20, 0.80) >= 385

    # 2. Tier 1: require_ood=False requires simulation evidence
    p_ood = copy.deepcopy(TEMPLATE)
    p_ood["constants"]["require_ood"] = False
    p_ood["validation_evidence"]["simulations_rerun_for_this_profile"] = False
    assert P.check(p_ood)[3]["status"] == "NOT VALIDATED"
    p_ood["validation_evidence"]["simulation_summary"] = "MC 20k reps FWER <= 0.05"
    assert P.check(p_ood)[3]["status"] == "VALIDATED"

    # 3. Tier 2: non-text domain validates once simulation_summary & ablations_for_changed_gates are filled
    p_dom = copy.deepcopy(TEMPLATE)
    p_dom["domain"] = "vision"
    p_dom["validation_evidence"]["simulations_rerun_for_this_profile"] = False
    assert P.check(p_dom)[3]["status"] == "NOT VALIDATED"
    p_dom["validation_evidence"]["simulation_summary"] = "MC 20k reps"
    assert P.check(p_dom)[3]["status"] == "NOT VALIDATED"  # empty template [] must not count as ablation evidence
    p_dom["validation_evidence"]["ablations_for_changed_gates"] = ["Vision ablation table"]
    assert P.check(p_dom)[3]["status"] == "VALIDATED"

    # 4. Tier 2: clustered=True and judge.used=True with gold_audit_items=0 stay NOT VALIDATED without evidence
    p_clu = copy.deepcopy(TEMPLATE)
    p_clu["dependence"]["clustered"] = True
    p_clu["dependence"]["correction"] = "design_effect"
    p_clu["validation_evidence"]["simulations_rerun_for_this_profile"] = False
    assert P.check(p_clu)[3]["status"] == "NOT VALIDATED"

    p_jdg = copy.deepcopy(TEMPLATE)
    p_jdg["judge"]["used"] = True
    p_jdg["judge"]["gold_audit_items"] = 0
    assert P.check(p_jdg)[3]["status"] == "NOT VALIDATED"

    # 5. Input validation guards return non-empty errors list
    for mut in [
        lambda d: d["design"].update({"n_hypotheses_m": True}),
        lambda d: d["design"].update({"pairs_per_split_planned": -5}),
        lambda d: d["design"].update({"expected_true_win_rate": 1.5}),
        lambda d: d["constants"].update({"thr": 0.04, "ood_ni_margin": 0.05}),
    ]:
        bad = copy.deepcopy(TEMPLATE)
        mut(bad)
        errs, _, _, _ = P.check(bad)
        assert errs
