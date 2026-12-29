"""CLAIM-Safety v0.2.0: rare-harm exact Clopper-Pearson UCB gate with cluster and OOD roll-up."""
from .claim_safety_gate import (
    SafetyLedger,
    __version__,
    cluster_counts,
    effective_counts,
    evaluate_safety,
    label_adjusted_ucb,
    lcb,
    n_required,
    one_per_cluster,
    plan,
    regression_counts,
    tier_verdicts,
    ucb,
)

__all__ = [
    "SafetyLedger",
    "__version__",
    "cluster_counts",
    "effective_counts",
    "evaluate_safety",
    "label_adjusted_ucb",
    "lcb",
    "n_required",
    "one_per_cluster",
    "plan",
    "regression_counts",
    "tier_verdicts",
    "ucb",
]
