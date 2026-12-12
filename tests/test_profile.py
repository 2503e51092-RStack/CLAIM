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
