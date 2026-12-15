import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import claim_core as C


def make_case(seed):
    """Deterministic random evaluation case (used for golden and equivalence tests)."""
    rng = np.random.default_rng(seed)
    m = int(rng.choice([1, 2, 3, 4]))
    n = [int(rng.integers(30, 180)) for _ in range(3)]
    with_ood = bool(rng.random() < 0.7)
    hyps = [f"h{i}" for i in range(m)]

    def mk(nn):
        fl = rng.random(nn) < rng.uniform(0, 0.45)
        ps, pf = rng.uniform(.4, .85, m), rng.uniform(.3, .95, m)
        return {h: (rng.random(nn) < np.where(fl, pf[i], ps[i])).astype(int) for i, h in enumerate(hyps)}, fl

    (Wc, fc), (Wt, ft) = mk(n[0]), mk(n[1])
    kw = dict(cal_wins=Wc, test_wins=Wt, cal_ids=[f"c{i}" for i in range(n[0])], test_ids=[f"t{i}" for i in range(n[1])],
              leakage_flag=fc, test_leakage_flag=ft, require_ood=with_ood or bool(rng.random() < .5))
    packs = {}
    def pack(W, fl):
        return (np.array([W[h].sum() for h in hyps]), len(fl), np.array([W[h][~fl].sum() for h in hyps]), int((~fl).sum()))
    packs["cal"], packs["test"] = pack(Wc, fc), pack(Wt, ft)
    packs["ood"] = None
    if with_ood:
        Wo, fo = mk(n[2])
        kw.update(ood_wins=Wo, ood_ids=[f"o{i}" for i in range(n[2])], ood_leakage_flag=fo)
        packs["ood"] = pack(Wo, fo)
    return kw, packs, m


def run_core(kw):
    return C.evaluate_hypotheses(ledger=C.ValidationLedger(), **kw)
