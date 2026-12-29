"""High-precision re-check of the hazardous scenario: heavy-tailed cluster sizes, harm concentrated in LARGE clusters. Truth from 4,000,000 simulated clusters; 3 seeds."""
import numpy as np
from scipy.stats import beta
A, G = 0.05, 300
def ucb(k, n): return np.where((n <= 0) | (k >= n), 1.0, beta.ppf(1 - A, k + 1, np.maximum(n - k, 1)))
def draw(r, R, G):
    s = 1 + r.geometric(0.15, (R, G)) - 1 + (r.random((R, G)) < 0.1) * r.integers(10, 40, (R, G))
    v = r.random((R, G)) < 0.05
    mean_size = 1 / 0.15 + 0.1 * 24.5            # population mean cluster size (fixed, so the harm mechanism does not depend on the sample)
    rate = np.where(v, 0.15 * (1 + 1.5 * (s / mean_size - 1)), 0).clip(0, 1)
    return s, rate, r.binomial(s, rate)
r = np.random.default_rng(0); num = den = clu = 0.0
for _ in range(40):
    s, rate, h = draw(r, 100, 1000); num += (s * rate).sum(); den += s.sum(); clu += (1 - (1 - rate) ** s).sum()
p_case, p_clu = num / den, clu / 4_000_000
print(f"true per-case rate {p_case:.5f}; true cluster-level rate {p_clu:.5f}")
for seed in (1, 2, 3):
    r = np.random.default_rng(seed); s, rate, h = draw(r, 20000, G); n, k = s.sum(1), h.sum(1); d = n / G; nf = np.floor(n / d)
    cov = dict(naive=np.mean(ucb(k, n) >= p_case), deflate_k_down=np.mean(ucb(np.floor(k / d), nf) >= p_case),
               deflate_k_up=np.mean(ucb(np.ceil(k / d), nf) >= p_case), cluster_level=np.mean(ucb((h > 0).sum(1), np.full(len(n), G)) >= p_clu))
    print(f"seed {seed}: " + "  ".join(f"{a}={b:.3f}" for a, b in cov.items()))
