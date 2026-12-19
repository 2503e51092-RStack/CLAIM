import json, os, numpy as np, pytest
from scipy.stats import binom
from helpers import make_case, run_core
import claim_core as C

HERE = os.path.dirname(os.path.abspath(__file__))


def test_frozen_constants():
    assert (C.THR, C.ALPHA, C.MIN_CLEAN_N, C.MAX_DIFFICULTY_GAP, C.OOD_MAX_SHIFT, C.OOD_NI_MARGIN, C.RIDGE_ALPHA) == (0.55, 0.05, 50, 0.05, 0.10, 0.05, 1.0)
    assert C.__version__ == "2.6.2"


def test_lcb_iff_pvalue():
    for n in (50, 83, 250):
        for k in range(n + 1):
            a = 0.05 / 14
            assert (C.clopper_pearson_lcb(k, n, a) >= C.THR) == (C.exact_binom_pval_composite(k, n, C.THR) <= a + 1e-12)


def test_size_never_exceeds_alpha_over_m():
    for n in (50, 100, 250, 500):
        for m in (1, 5, 14):
            a = C.ALPHA / m
            size = sum(binom.pmf(k, n, C.THR) for k in range(n + 1) if C.clopper_pearson_lcb(k, n, a) >= C.THR)
            assert size <= a + 1e-12


def test_ledger_blocks_fishing():
    L = C.ValidationLedger()
    cal, tst = [f"i{k}" for k in range(100)], [f"i{k}" for k in range(100, 200)]
    L.verify_and_lock_splits(cal, tst)
    for c2, t2 in ((cal[:50] + tst[:50], cal[50:] + tst[50:]), (tst, cal), (cal[:60], [f"z{k}" for k in range(100)])):
        with pytest.raises((ValueError, RuntimeError)):
            L.verify_and_lock_splits(c2, t2)


def test_numpy_ood_ids_ok():  # R4
    tok = C.ValidationLedger().check_splits(np.array(list("abc")), np.array(list("def")), ood_ids=np.array(list("ghi")))[-1]
    assert tok.count(":") == 2


def test_small_clean_n_is_not_leakage():  # R1
    rng = np.random.default_rng(1)
    n = 100
    wins = {"h": (rng.random(n) < .7).astype(int)}
    flag = np.zeros(n, bool); flag[:70] = True  # only 30 clean pairs
    df = C.evaluate_hypotheses(wins, wins, [f"c{i}" for i in range(n)], [f"t{i}" for i in range(n)],
                               leakage_flag=flag, test_leakage_flag=flag, require_ood=False, ledger=C.ValidationLedger())
    assert "INSUFFICIENT" in df.scope_status.iloc[0] and not bool(df.leakage_blocked.iloc[0])


def test_binomial_jitter_is_not_leakage():  # R2: raw 0.56, clean 0.54 (gap 0.02 < 0.05)
    k, nc, kr, nr = int(0.54 * 400), 400, int(0.56 * 500), 500
    stats = C._eval_split_stats(np.r_[np.ones(kr), np.zeros(nr - kr)].astype(int),
                                np.r_[np.ones(nc), np.zeros(nr - nc)].astype(bool), C.THR, 0.05, 50)
    assert stats[-2] is False or stats[-2] == False  # leak_blocked


def test_golden_verdicts():
    gold = json.load(open(os.path.join(HERE, "golden_cases.json")))
    for g in gold:
        kw, _, _ = make_case(g["seed"])
        df = run_core(kw)
        assert df.scope_status.tolist() == g["scope_status"], g["seed"]


def test_sanitizer_deterministic_and_tic_detector():
    import pandas as pd
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"words_diff": rng.normal(size=300), "f": rng.normal(size=300)})
    a = C.TextLengthSanitizer(("words_diff",)).fit(X, feature_cols=["f"]).transform(X)["f"].to_numpy()
    b = C.TextLengthSanitizer(("words_diff",)).fit(X, feature_cols=["f"]).transform(X)["f"].to_numpy()
    assert np.array_equal(a, b)
    det = C.TextPromptShortcutDetector()
    fl = det.flag_shortcuts(["a tapestry of light", "a plain sentence"], ["x", "y"])
    assert bool(fl[0]) and not bool(fl[1])


def _strong_case(n=300, p=0.78, seed=5):
    rng = np.random.default_rng(seed)
    mk = lambda: {"h": (rng.random(n) < p).astype(int)}
    return mk(), mk(), mk()


def test_confirmed_cross_domain_and_in_domain_only():
    c, t, o = _strong_case()
    ids = lambda pre: [f"{pre}{i}" for i in range(300)]
    df = C.evaluate_hypotheses(c, t, ids("c"), ids("t"), ood_wins=o, ood_ids=ids("o"), ledger=C.ValidationLedger(), require_ood=True)
    assert df.scope_status.iloc[0] == "CONFIRMED_CROSS_DOMAIN" and bool(df.claim.iloc[0])
    df = C.evaluate_hypotheses(c, t, ids("c"), ids("t"), ledger=C.ValidationLedger(), require_ood=False)
    assert df.scope_status.iloc[0] == "IN_DOMAIN_ONLY"
    assert bool(df.in_domain_confirmed.iloc[0])
    assert not bool(df.cross_domain_confirmed.iloc[0])
    assert not bool(df.ood_evaluated.iloc[0])


def test_ood_shift_blocks_cross_domain():
    c, t, _ = _strong_case()
    o = {"h": (np.random.default_rng(9).random(300) < 0.45).astype(int)}
    ids = lambda pre: [f"{pre}{i}" for i in range(300)]
    df = C.evaluate_hypotheses(c, t, ids("c"), ids("t"), ood_wins=o, ood_ids=ids("o"), ledger=C.ValidationLedger(), require_ood=True)
    assert df.scope_status.iloc[0].startswith("REJECTED_OOD") and bool(df.in_domain_confirmed.iloc[0]) and not bool(df.cross_domain_confirmed.iloc[0])
