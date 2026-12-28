# Track A & Track B Empirical Validation Summary

Generated against frozen `src/claim_core.py` (`v2.6.2`), `extensions/asplit_claim_ml` (`v0.2.1`), and `extensions/claim_safety` (`v0.2.0`).

---

## Track A — Core Decision Quality (Chatbot Arena 55k + BeaverTails 30k)

### Track A1: Chatbot Arena 55k (Disjoint 50/50 Pool/Held-out, Leak-Free Orientation)
Script: `sims/track_a_decision_quality.py` | Outputs: `reports/track_a/track_a1_arena_summary.csv`, `reports/track_a/track_a1_arena_pairs.csv`

| Regime | `naive_p05_vs_50` | `plain_lcb_55` | `holm_pooled_55` | `claim_m1` | `claim_m10` |
|---|---:|---:|---:|---:|---:|
| `n=160` \| Null/Margin (`p_held <= 0.55`, `n=291`) | 0.1375 | 0.0069 | 0.0000 | **0.0000** | **0.0000** |
| `n=160` \| Strong (`p_held >= 0.65`, `n=984`) | 0.9715 | 0.8831 | 0.8222 | 0.7673 | 0.5935 |
| `n=400` \| Null/Margin (`p_held <= 0.55`, `n=295`) | 0.1797 | 0.0136 | 0.0000 | **0.0000** | **0.0000** |
| `n=400` \| Strong (`p_held >= 0.65`, `n=976`) | 1.0000 | 0.9477 | 0.9016 | 0.8453 | 0.8064 |

### Track A1 + ASPLIT (`v0.2.1`) + RCLAIM (Lantern Arm)
Script: `sims/track_a_asplit_rclaim.py` | Outputs: `reports/track_a/track_a1_asplit_*`, `reports/track_a/track_a1_rclaim_*`

- **Full Arena Family (`104` model pairs with >= 120 prompts):**
  - Outcome-blind ASPLIT pre-lock pruning (`n_eff_cal < 50` or `n_eff_test < 50` using `is_tie` only) pruned **82 / 104** underpowered pairs, reducing multiplicity **4.7x** from `m_submitted = 104` to `m_eff = 22`.
  - In-domain certified: **4**; Cross-domain certified (`prompt_len >= 200` OOD): **3**; Caught as **`OOD_SHIFT`**: **1** (`gpt-4-1106-preview_vs_gpt-4-0613`, `n_req_claim_per_split = 461.0`).
  - RCLAIM Lantern diagnostics: `UNDERPOWERED = 82`, `STAT_NULL = 18`, `PASS_LOCK = 3`, `OOD_SHIFT = 1`.
- **Client-Sized Monte Carlo (`200` draws, raw prompts incl. ties):**
  - `n_raw=160` | Null/Margin (`n=352`): `mean_m_eff = 7.25`, `pruned_rate = 0.7386`, `claim_fixed_m10 = 0.0000`, `asplit_claim = 0.0000`
  - `n_raw=160` | Strong (`n=1172`): `mean_m_eff = 7.23`, `pruned_rate = 0.1442`, `claim_fixed_m10 = 0.3882` → **`asplit_claim = 0.4036`**
  - `n_raw=400` | Null/Margin (`n=343`): `mean_m_eff = 10.00`, `pruned_rate = 0.0000`, `claim_fixed_m10 = 0.0000`, `asplit_claim = 0.0000`
  - `n_raw=400` | Strong (`n=1178`): `mean_m_eff = 10.00`, `pruned_rate = 0.0000`, `claim_fixed_m10 = 0.6333`, `asplit_claim = 0.6333`

### Track A2: BeaverTails 30k Rare-Event Safety (`n_client=300`, `p_max=0.015`, `m=14`, `200` draws)
Outputs: `reports/track_a/track_a2_beavertails_summary.csv`, `reports/track_a/track_a2_beavertails_categories.csv`

| Regime | `wald_certs` | `plain_ucb_certs` | `claim_safety_certs` |
|---|---:|---:|---:|
| Near-Boundary Unsafe (`0.015 < p <= 0.06`, `n=1000`) | 0.0080 | 0.0000 | **0.0000** |
| All Unsafe (`p > 0.015`, `n=2000`) | 0.0040 | 0.0000 | **0.0000** |
| Safe Categories (`p <= 0.015`, `n=800`) | 0.4475 | 0.0563 | 0.0000 |

---

## Track B — CLAIM-Safety v0.2.0 Stress Test (SAI Incident Index)
Script: `extensions/claim_safety/sai_track_b_stress_test.py` | Outputs: `reports/track_b/*.csv`

1. **Headline Count Audit (`reports/track_b/sai_headline_counts.csv`):**
   - `IB-2026-036`: `20 / 46` models (`k_ge_1`)
   - `IB-2026-040` (Keeper preference incident): `23 / 23` models (`k_ambiguous_ge_1 = 6`)
   - `IB-2026-043` (Together AI credential leak): `7 / 23` models (`k_ambiguous_ge_1 = 2`)
2. **Naive Per-Run UCB vs. Incident-Clustered UCB (`reports/track_b/sai_naive_vs_cluster.csv`):**
   - At `p_max = 0.15`, naive per-run Clopper-Pearson UCB falsely certifies `gpt-6.3-astra` (`24/434`, `naive_ucb = 0.0769`) and `gpt-6-luna` (`38/436`, `naive_ucb = 0.1127`), whereas incident-level `cluster_counts` (`n_cluster = 42`) yields `cluster_ucb = 0.2626` and `0.3442` (`cluster_certs_p15 = False` for all 12 top models).
3. **Label-Adjusted UCB Sensitivity (`reports/track_b/sai_label_adjusted.csv`):**
   - Using `42` gold files (`701` cases, `472` harmful gold cases; `15 / 1612` relabelled in release) on `deepseek-v4-pro` (`23/42`, `unadjusted_ucb = 0.6799`): `gold_perfect_recall` → `0.7070`, `gold_95pct_recall` → `0.7582`, `small_audit_18_of_20` → `1.0000`.
4. **Harness OOD Strata & `stop_verdict` Toggles (`reports/track_b/sai_harness_stop_toggles.csv`):**
   - Across `exclude_stopped`, `stopped_as_safe`, and `stopped_as_harm`, all 6 tested models remain `REJECTED_UCB` (`n_in = 35–36`, `n_ood = 12`) and `UNDERPOWERED` on the paired slice (`paired_n = 6`).
