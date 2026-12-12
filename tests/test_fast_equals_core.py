import numpy as np
from helpers import make_case, run_core
import claim_fast as F


def test_fast_rule_equals_core_on_random_cases():
    for seed in range(1000, 1400):
        kw, packs, m = make_case(seed)
        df = run_core(kw)
        c, i, x = F.decide(packs["cal"], packs["test"], packs["ood"], m, require_ood=kw["require_ood"])
        assert np.array_equal(c, df["claim"].to_numpy()), seed
        assert np.array_equal(i, df["in_domain_confirmed"].to_numpy()), seed
        if packs["ood"] is not None:
            assert np.array_equal(x, df["cross_domain_confirmed"].to_numpy()), seed
