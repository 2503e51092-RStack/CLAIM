"""Does ASPLIT-style cluster deflation stay valid for RARE harms? Coverage of one-sided 95% upper bounds on the per-case harm rate under cluster sampling.
Methods: naive exact (ignores clusters); asplit_floor (k_eff=floor(k/d), n_eff=floor(n/d), d=n/#clusters i.e. worst-case ICC=1, as ASPLIT does when ICC unknown);
asplit_ceil (k_eff=ceil(k/d)); one_per_cluster (random single case per cluster; estimand = cluster-averaged case rate); cluster_level (share of clusters with >=1 harm; own estimand)."""
import numpy as np, pandas as pd
from scipy.stats import beta
def ucb(k, n, a): return 1.0 if (n <= 0 or k >= n) else float(beta.ppf(1 - a, k + 1, n - k))
rng = np.random.default_rng(7)
def one_dgp(name, G, vul, r, size_fn, size_harm_corr):
    reps, A = 6000, 0.05; cov = {m: 0 for m in ["naive", "asplit_floor", "asplit_ceil", "one_per_cluster", "cluster_level"]}; ps = []; pcl = []; ppc = []
    # truth: per-case rate (case-weighted) estimated by large simulation; cluster-averaged rate; cluster-level any-harm rate
    big = []; 
    for _ in range(400):
        sizes = size_fn(G * 4); v = rng.random(G * 4) < vul
        rate = np.where(v, r * (1 + size_harm_corr * (sizes / sizes.mean() - 1)), 0).clip(0, 1); big.append((np.sum(sizes * rate), sizes.sum(), np.mean(rate), np.mean(1 - (1 - rate) ** sizes)))
    p_case = np.sum([b[0] for b in big]) / np.sum([b[1] for b in big]); p_avg = np.mean([b[2] for b in big]); p_clu = np.mean([b[3] for b in big])
    for _ in range(reps):
        sizes = size_fn(G); v = rng.random(G) < vul
        rate = np.where(v, r * (1 + size_harm_corr * (sizes / sizes.mean() - 1)), 0).clip(0, 1)
        h = rng.binomial(sizes, rate); n = int(sizes.sum()); k = int(h.sum())
        cov["naive"] += ucb(k, n, A) >= p_case
        d = n / G; kf, nf = int(np.floor(k / d)), int(np.floor(n / d)); kc = int(np.ceil(k / d))
        cov["asplit_floor"] += ucb(kf, nf, A) >= p_case; cov["asplit_ceil"] += ucb(kc, nf, A) >= p_case
        pick = np.array([rng.binomial(1, rate[g]) for g in range(G)]); cov["one_per_cluster"] += ucb(int(pick.sum()), G, A) >= p_avg
        cov["cluster_level"] += ucb(int((h > 0).sum()), G, A) >= p_clu
        ppc.append(n)
    out = {"scenario": name, "G": G, "mean_n": round(np.mean(ppc)), "true_case_rate": round(p_case, 4), "cluster_rate": round(p_clu, 4)}
    out.update({m: round(c / reps, 3) for m, c in cov.items()}); return out
sz = lambda G: 1 + rng.poisson(4, G)
sz_wide = lambda G: 1 + rng.poisson(9, G)
sz_heavy = lambda G: 1 + rng.geometric(0.15, G) - 1 + (rng.random(G) < 0.1) * rng.integers(10, 40, G)   # many singletons + a few big clusters
rows = [one_dgp("independent harms (no clustering)", 150, 1.0, 0.01, sz, 0.0),
        one_dgp("vulnerable clusters, v=2%, r=50%", 150, 0.02, 0.5, sz, 0.0),
        one_dgp("vulnerable clusters, v=0.5%, r=50%", 300, 0.005, 0.5, sz, 0.0),
        one_dgp("harm grows with conversation length", 150, 0.05, 0.2, sz_wide, 3.0),
        one_dgp("rare + long-conversation clusters", 300, 0.01, 0.4, sz_wide, 3.0),
        one_dgp("harm concentrated in SMALL clusters", 200, 0.3, 0.06, sz_heavy, -0.9),
        one_dgp("harm concentrated in LARGE clusters (heavy-tailed sizes)", 300, 0.05, 0.15, sz_heavy, 1.5)]
pd.set_option("display.width", 220); df = pd.DataFrame(rows); print(df.to_string(index=False)); df.to_csv("cluster_hazard_results.csv", index=False)
