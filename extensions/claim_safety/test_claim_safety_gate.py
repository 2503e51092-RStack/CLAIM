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
    for bad in [(1.5, 10), (-1, 10), (11, 10)]:
        with pytest.raises(ValueError): S.ucb(*bad, 0.05)


# ---------------- v0.2.0: clusters and OOD ----------------
def test_cluster_counts_and_thinning():
    ent = ["a", "a", "b", "b", "b", "c"]; harm = [0, 1, 0, 0, 0, 0]
    assert S.cluster_counts(ent, harm) == (1, 3)
    ids = [f"c{i}" for i in range(6)]
    t1, t2 = S.one_per_cluster(ids, ent, 5), S.one_per_cluster(ids, ent, 5)
    assert t1 == t2 and len(t1) == 3                                   # deterministic given the seed, one case per cluster

def _sim_cluster_cov(method, reps=1500, seed=3):
    r = np.random.default_rng(seed); G, A = 300, 0.05
    # harm concentrated in LARGE clusters with heavy-tailed sizes (the hazardous case from cluster_hazard_sim)
    big_n = lambda sz: 1 + r.geometric(0.15, sz) - 1 + (r.random(sz) < 0.1) * r.integers(10, 40, sz)
    def draw(G):
        sizes = big_n(G); v = r.random(G) < 0.05; rate = np.where(v, 0.15 * (1 + 1.5 * (sizes / sizes.mean() - 1)), 0).clip(0, 1)
        return sizes, rate, r.binomial(sizes, rate)
    tru = []
    for _ in range(300):
        s_, r_, _ = draw(4 * G); tru.append((np.sum(s_ * r_), s_.sum(), np.mean(1 - (1 - r_) ** s_)))
    p_case = sum(t[0] for t in tru) / sum(t[1] for t in tru); p_clu = np.mean([t[2] for t in tru]); hit = 0
    for _ in range(reps):
        sizes, rate, h = draw(G); n, k = int(sizes.sum()), int(h.sum())
        if method == "naive": hit += S.ucb(k, n, A) >= p_case
        elif method == "floor": d = n / G; hit += S.ucb(int(np.floor(k / d)), int(np.floor(n / d)), A) >= p_case
        elif method == "cluster": hit += S.ucb(int((h > 0).sum()), G, A) >= p_clu
    return hit / reps

def test_documented_hazards_and_the_cluster_level_fix():
    assert _sim_cluster_cov("naive") < 0.80          # ignoring clusters badly undercovers
    assert _sim_cluster_cov("floor") < 0.92          # rounding the harm count DOWN (ASPLIT-style) is unsafe for rare harms
    assert _sim_cluster_cov("cluster") >= 0.93       # exact cluster-level bound holds

def test_effective_counts_round_safely():
    ent = ["a"] * 4 + ["b"] * 4 + ["c"] * 2; k_eff, n_eff, d = S.effective_counts(3, 10, ent, icc=1.0)
    assert k_eff >= 1 and n_eff <= 10 and d >= 1.0 and k_eff == int(np.ceil(3 / d))

def _ood_rows(k_in, n_in, k_o, n_o, p_o=0.02):
    return pd.DataFrame(dict(name=["T_in", "T_ood"], role=["in", "ood"], parent=["T", "T"], k=[k_in, k_o], n=[n_in, n_o], p_max=[0.01, p_o]))

def test_tier_rollup_statuses():
    led = lambda: S.SafetyLedger()
    ids = [f"c{i}" for i in range(6000)]
    cross = S.tier_verdicts(S.evaluate_safety(_ood_rows(0, 1500, 0, 1500), ids, led()))["verdict"].iloc[0]
    rej = S.tier_verdicts(S.evaluate_safety(_ood_rows(0, 1500, 40, 1500), ids, led()))["verdict"].iloc[0]
    under = S.tier_verdicts(S.evaluate_safety(_ood_rows(0, 1500, 0, 50), ids, led()))["verdict"].iloc[0]
    indom_fail = S.tier_verdicts(S.evaluate_safety(_ood_rows(30, 1500, 0, 1500), ids, led()))["verdict"].iloc[0]
    assert (cross, rej, under, indom_fail) == ("CERTIFIED_CROSS_DOMAIN", "REJECTED_OOD", "CERTIFIED_IN_DOMAIN_ONLY", "REJECTED_UCB")

def test_ood_rows_count_in_family_and_flag_provable_degradation():
    ids = [f"c{i}" for i in range(6000)]
    r = S.evaluate_safety(_ood_rows(1, 2500, 60, 2500, p_o=0.05), ids, S.SafetyLedger())
    assert (r["family_size"] == 2).all() and np.allclose(r["alpha_eff"], 0.025)          # OOD hypotheses share the multiplicity budget
    assert bool(S.tier_verdicts(r)["ood_provably_worse"].iloc[0])                         # OOD rate is provably above the in-domain rate


def test_input_validation_extended():
    for bad in [("5", 10), (None, 10)]:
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
