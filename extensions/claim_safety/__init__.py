"""CLAIM-Safety v0.1.0: rare-harm exact Clopper-Pearson UCB gate (standalone extension)."""
from .claim_safety_gate import (
    SafetyLedger,
    __version__,
    evaluate_safety,
    label_adjusted_ucb,
    lcb,
    n_required,
    plan,
    regression_counts,
    ucb,
)

__all__ = [
    "SafetyLedger",
    "__version__",
    "evaluate_safety",
    "label_adjusted_ucb",
    "lcb",
    "n_required",
    "plan",
    "regression_counts",
    "ucb",
]
