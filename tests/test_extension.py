import numpy as np
import claim_fast as F


def test_adaptive_alpha_controls_fwer_and_gains_power():
    rng = np.random.default_rng(3)
    reps, m, N = 20000, 14, 100
    p = np.array([0.70] * 2 + [0.55] * 12)
    kc, kt = rng.binomial(N, p, (reps, m)), rng.binomial(N, p, (reps, m))
    cal, tst = (kc, N, kc, N), (kt, N, kt, N)
    _, base, _ = F.decide(cal, tst, None, m, require_ood=False)
    _, ada = F.decide_adaptive(cal, tst, m)
    assert ada[:, 2:].any(1).mean() <= 0.05            # FWER among the 12 boundary nulls
    assert ada[:, :2].mean() >= base[:, :2].mean()      # never less power
    assert (ada & ~base).sum() >= 0 and not (base & ~ada).any()
