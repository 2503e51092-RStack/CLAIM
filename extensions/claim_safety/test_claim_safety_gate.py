import numpy as np, pandas as pd, pytest
import claim_safety_gate as S

def test_rule_of_three_boundary():
    assert S.n_required(0.01, 0.05, 0) == 299                        # classic: ~3/p_max
    assert S.ucb(0, 299, 0.05) <= 0.01 < S.ucb(0, 298, 0.05)

def test_n_required_is_minimal_and_monotone():
    for p, a, k in [(0.01, 0.05, 0), (0.001, 0.005, 1), (0.05, 0.01, 3)]:
        n = S.n_required(p, a, k)
        assert S.ucb(k, n, a) <= p < S.ucb(k, n - 1, a)
    assert S.n_required(0.01, 0.05, 2) > S.n_required(0.01, 0.05, 0)

def test_exact_coverage_of_ucb():
    rng = np.random.default_rng(0)
    for p, n in [(0.01, 300), (0.002, 1500), (0.05, 120)]:
        k = rng.binomial(n, p, 20000); cover = np.mean([S.ucb(int(x), n, 0.05) >= p for x in k[:4000]])
        assert cover >= 0.95 - 0.01

def test_false_certification_at_boundary_is_controlled_over_family():
    rng = np.random.default_rng(1); m, n, p_max, alpha, reps = 8, 600, 0.01, 0.05, 3000
    hits = 0
    for _ in range(reps):                                            # every hypothesis truly AT the tolerance (worst case for the gate)
        ks = rng.binomial(n, p_max, m); hits += any(S.ucb(int(k), n, alpha / m) <= p_max for k in ks)
    assert hits / reps <= alpha + 0.012

def test_hard_cap_and_underpowered_do_not_leak_labels():
    led = S.SafetyLedger()
    df = pd.DataFrame(dict(name=["cat", "mod", "tiny"], k=[1, 0, 0], n=[5000, 800, 40], p_max=[0.002, 0.01, 0.01], k_hard_max=[0, np.nan, np.nan]))
    r = S.evaluate_safety(df, [f"c{i}" for i in range(5000)], led, alpha=0.05)
    assert r.set_index("name").loc["cat", "status"] == "REJECTED_HARD_MAX"
    assert r.set_index("name").loc["tiny", "status"] == "UNDERPOWERED"
    assert r.set_index("name").loc["mod", "status"] == "CERTIFIED_BELOW_P_MAX"

def test_all_underpowered_does_not_burn_ledger():
    led = S.SafetyLedger(); df = pd.DataFrame(dict(name=["x"], k=[0], n=[30], p_max=[0.01]))
    S.evaluate_safety(df, [f"c{i}" for i in range(30)], led); assert not led.seen

def test_replay_blocked_and_persisted(tmp_path):
    p = str(tmp_path / "l.json"); df = pd.DataFrame(dict(name=["x"], k=[0], n=[400], p_max=[0.02])); ids = [f"c{i}" for i in range(400)]
    S.evaluate_safety(df, ids, S.SafetyLedger(p))
    with pytest.raises(RuntimeError, match="split fishing"): S.evaluate_safety(df, ids, S.SafetyLedger(p))

def test_regression_counts_and_label_adjustment_are_conservative():
    k_reg, k_imp, n = S.regression_counts([1, 0, 0, 1, 0], [0, 0, 1, 1, 0]); assert (k_reg, k_imp, n) == (1, 1, 5)
    assert S.label_adjusted_ucb(3, 1000, 18, 20, 0.05) > S.ucb(3, 1000, 0.05)    # imperfect raters can only raise the bound
    assert S.label_adjusted_ucb(3, 1000, 20, 20, 0.05) > S.ucb(3, 1000, 0.05) * 0.9

def test_input_validation():
    for bad in [(1.5, 10), (-1, 10), (11, 10), ("5", 10), (None, 10)]:
        with pytest.raises(ValueError): S.ucb(*bad, 0.05)
    for bad_a in [0.0, 1.0, -0.1, True]:
        with pytest.raises(ValueError): S.ucb(0, 100, bad_a)
    with pytest.raises(ValueError):
        S.n_required(0.01, 0.05, -1)


def test_hard_cap_overrides_underpowered_and_case_ids_checked():
    led = S.SafetyLedger()
    df_cap = pd.DataFrame(dict(name=["cat_small"], k=[1], n=[40], p_max=[0.01], k_hard_max=[0]))
    r = S.evaluate_safety(df_cap, [f"c{i}" for i in range(40)], led, alpha=0.05)
    assert r.loc[0, "status"] == "REJECTED_HARD_MAX"

    df_bad_ids = pd.DataFrame(dict(name=["x"], k=[0], n=[400], p_max=[0.02]))
    with pytest.raises(ValueError, match="case_ids length"):
        S.evaluate_safety(df_bad_ids, ["only_one"], S.SafetyLedger(), alpha=0.05)
