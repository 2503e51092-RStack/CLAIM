#!/usr/bin/env python3
"""
CLAIM v2.6.2 (fixed Text-Only Core; v2.6.1 plus audit fixes):
Locked specification for pairwise NLP/LLM evaluation:
1. Statistical Gate: Exact composite-null Binomial test (H0: p <= 0.55,
   p_exact <= alpha / m <=> LCB_{1 - alpha/m} >= 0.55) on clean pairs (n_clean >= 50).
2. Confounder Hygiene: Train-fitted [1%, 99%] Winsorization + linear (deg=1)
   length residualization (`words_diff` / token count), subtracting only centered
   confounder effects to preserve signal intercept.
3. Leakage Defense: Label-independent prompt-tic filter (Elara, tapestry,
   em-dashes, ellipses, Unicode-normalized) + clean-subset inference with
   selection-bias guard.
4. OOD & Split Hygiene: Single-shot (cal, test, ood) ValidationLedger lock +
   OOD non-inferiority (LCB_OOD >= 0.50, |acc_cal_clean - acc_ood_clean| <= 0.10);
   supports `require_ood=False` -> `IN_DOMAIN_ONLY` (e.g., WP_aigc_detect).

Changes from v2.6.1 (see FIXES.md): explicit ledger required, family_size recorded,
cross-domain is false without OOD, gate parameters recorded in every result, selection
guard uses the same gap margin in both directions, OOD shift is one-sided drop, and
input validation rejects complex wins, fractional counts, and string ID lists.
"""

__version__ = "2.6.2"

import hashlib
import json
import re
import unicodedata
import uuid
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy.stats import beta, binom

# ------------------------------------------------------------------------------
# 1. Pre-Registered Pipeline Constants (LOCKED)
# ------------------------------------------------------------------------------
Q0 = 0.50
DELTA = 0.05
THR = Q0 + DELTA           # 0.55 composite null boundary: H0: p <= 0.55
ALPHA = 0.05
MIN_CLEAN_N = 50           # Hard minimum clean evaluation unit gate
WINSOR_Q_LOW = 0.01
WINSOR_Q_HIGH = 0.99
RIDGE_ALPHA = 1.0          # L2 penalty stabilizing linear confounder fit
MAX_DIFFICULTY_GAP = 0.05  # Max allowed acc_clean - acc_raw
OOD_MAX_SHIFT = 0.10       # Symmetric |acc_cal_clean - acc_ood_clean| <= 0.10
OOD_NI_MARGIN = 0.05       # Non-inferiority tolerance: LCB_OOD >= 0.50


# ------------------------------------------------------------------------------
# 2. Linear (deg=1) Confounder Sanitizer (Train-Fitted [1%, 99%] + Residualization)
# ------------------------------------------------------------------------------
@dataclass
class LinearSanitizerParams:
    median_impute: float
    res_low_cap: float
    res_high_cap: float
    slope_vec: List[float]


class TextLengthSanitizer:
    """
    Linear (deg=1) confounder residualizer fitted strictly on TRAIN:
    - Standardizes length confounders (e.g., `words_diff`, token count) on TRAIN.
    - Fits L2-regularized linear slopes and subtracts ONLY centered confounder
      effects before clipping residuals to TRAIN [1%, 99%] bounds.
    """

    def __init__(
        self,
        confounder_cols: Sequence[str] = ("words_diff",),
        ridge_alpha: float = RIDGE_ALPHA,
        q_low: float = WINSOR_Q_LOW,
        q_high: float = WINSOR_Q_HIGH,
    ):
        if isinstance(confounder_cols, (str, bytes)):
            raise TypeError("confounder_cols must be a sequence of column names, not a string.")
        if len(confounder_cols) == 0:
            raise ValueError("At least one confounder column must be specified.")
        if len(set(confounder_cols)) != len(confounder_cols):
            raise ValueError("confounder_cols contains duplicates.")
        if ridge_alpha < 0.0:
            raise ValueError("`ridge_alpha` must be >= 0.")
        if not (0.0 <= q_low < q_high <= 1.0):
            raise ValueError("`q_low` and `q_high` must satisfy 0.0 <= q_low < q_high <= 1.0.")

        self.confounder_cols = list(confounder_cols)
        self.ridge_alpha = ridge_alpha
        self.q_low = q_low
        self.q_high = q_high

        self.confounder_stats_: Dict[str, Tuple[float, float, float]] = {}
        self.z_means_: Optional[np.ndarray] = None
        self.params_: Dict[str, LinearSanitizerParams] = {}

    @staticmethod
    def _impute_strict(arr: np.ndarray, fallback_median: float) -> np.ndarray:
        vals = np.asarray(arr, dtype=float)
        return np.where(np.isfinite(vals), vals, fallback_median)

    @staticmethod
    def _is_valid_numeric_series(s: pd.Series) -> bool:
        return bool(pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype))

    def _build_linear_design(self, X: pd.DataFrame) -> np.ndarray:
        cols = []
        for c_col in self.confounder_cols:
            if c_col not in X.columns:
                raise KeyError(f"Confounder column '{c_col}' missing from input DataFrame.")
            if not self._is_valid_numeric_series(X[c_col]):
                raise TypeError(f"Confounder column '{c_col}' must be non-boolean numeric.")
            med, mean_c, std_c = self.confounder_stats_[c_col]
            c_vals = self._impute_strict(X[c_col].to_numpy(), med)
            cols.append((c_vals - mean_c) / std_c)
        return np.column_stack(cols)

    def fit(self, X_train: pd.DataFrame, feature_cols: Optional[Sequence[str]] = None) -> "TextLengthSanitizer":
        if len(X_train) == 0:
            raise ValueError("X_train cannot be empty.")
        if X_train.columns.duplicated().any():
            raise ValueError("X_train contains duplicate column names.")
        if feature_cols is not None and isinstance(feature_cols, (str, bytes)):
            raise TypeError("feature_cols must be a sequence of column names, not a string.")
        if feature_cols is not None:
            if len(set(feature_cols)) != len(feature_cols):
                raise ValueError("feature_cols contains duplicates.")
            overlap = set(feature_cols) & set(self.confounder_cols)
            if overlap:
                raise ValueError(f"feature_cols overlap confounder_cols: {sorted(overlap)}")

        self.confounder_stats_ = {}
        self.z_means_ = None
        self.params_ = {}
        self.feature_cols_: List[str] = []

        for c_col in self.confounder_cols:
            if c_col not in X_train.columns:
                raise KeyError(f"Confounder column '{c_col}' missing from X_train.")
            if not self._is_valid_numeric_series(X_train[c_col]):
                raise TypeError(f"Confounder column '{c_col}' must be non-boolean numeric.")
            raw_c = np.asarray(X_train[c_col].to_numpy(), dtype=float)
            finite_c = raw_c[np.isfinite(raw_c)]
            if len(finite_c) == 0:
                raise ValueError(f"Confounder column '{c_col}' has zero finite values in X_train.")
            med_c = float(np.median(finite_c))
            imputed_c = self._impute_strict(raw_c, med_c)
            mean_c = float(np.mean(imputed_c))
            std_c = float(np.std(imputed_c))
            if std_c < 1e-12:
                std_c = 1.0
            self.confounder_stats_[c_col] = (med_c, mean_c, std_c)

        Z = self._build_linear_design(X_train)
        self.z_means_ = np.mean(Z, axis=0)
        Z_centered = Z - self.z_means_
        gram = Z_centered.T @ Z_centered + self.ridge_alpha * np.eye(Z_centered.shape[1])

        if feature_cols is not None:
            target_cols = list(feature_cols)
        else:
            protected_exact = {"id", "win", "winner", "label", "y", "target", "split", "pair_id"}
            def _protected(col: str) -> bool:
                name = str(col).lower()
                return (
                    name in protected_exact
                    or name.startswith("id_")
                    or name.endswith("_id")
                    or name in {str(c).lower() for c in self.confounder_cols}
                )
            target_cols = [
                c for c in X_train.columns
                if not _protected(c) and self._is_valid_numeric_series(X_train[c])
            ]
            if not target_cols:
                raise ValueError(
                    "No numeric feature columns selected; pass feature_cols explicitly."
                )
        self.feature_cols_ = list(target_cols)
        if len(target_cols) == 0:
            raise ValueError("No valid numeric feature columns available to sanitize.")

        for col in target_cols:
            if col not in X_train.columns:
                raise KeyError(f"Feature column '{col}' missing from X_train.")
            if not self._is_valid_numeric_series(X_train[col]):
                raise TypeError(f"Feature column '{col}' must be non-boolean numeric.")
            raw_vals = np.asarray(X_train[col].to_numpy(), dtype=float)
            finite_vals = raw_vals[np.isfinite(raw_vals)]
            if len(finite_vals) == 0:
                raise ValueError(f"Feature column '{col}' has zero finite values in X_train.")

            med_val = float(np.median(finite_vals))
            vals = self._impute_strict(raw_vals, med_val)
            try:
                slopes = np.linalg.solve(gram, Z_centered.T @ (vals - np.mean(vals)))
            except np.linalg.LinAlgError as exc:
                raise ValueError(
                    "Confounder design is singular; remove collinear confounders or use ridge_alpha > 0."
                ) from exc
            train_res = vals - (Z_centered @ slopes)
            res_lo = float(np.quantile(train_res, self.q_low))
            res_hi = float(np.quantile(train_res, self.q_high))
            self.params_[col] = LinearSanitizerParams(med_val, res_lo, res_hi, [float(b) for b in slopes])
        return self

    def transform(self, X: pd.DataFrame, clip: bool = True) -> pd.DataFrame:
        """Residualize features.

        clip=True winsorizes residuals to train quantile caps. Use clip=False when
        the next step binarizes by residual sign, because one-sided train caps can
        otherwise flip the sign of an out-of-range score.
        """
        if self.z_means_ is None:
            raise RuntimeError("Sanitizer must be fitted before calling transform().")
        if X.columns.duplicated().any():
            raise ValueError("Input DataFrame contains duplicate column names.")
        if len(X) == 0:
            return pd.DataFrame(index=X.index, columns=list(self.params_.keys()), dtype=float)

        Z_centered = self._build_linear_design(X) - self.z_means_
        out = pd.DataFrame(index=X.index)

        for col, p in self.params_.items():
            if col not in X.columns:
                raise KeyError(f"Feature column '{col}' missing from input DataFrame.")
            vals = self._impute_strict(X[col].to_numpy(), p.median_impute)
            raw_residual = vals - (Z_centered @ np.array(p.slope_vec, dtype=float))
            out[col] = np.clip(raw_residual, p.res_low_cap, p.res_high_cap) if clip else raw_residual
        return out


# ------------------------------------------------------------------------------
# 3. Label-Independent Prompt-Tic Leakage Filter
# ------------------------------------------------------------------------------
class TextPromptShortcutDetector:
    """
    Label-independent prompt-tic detector for pairwise text benchmarks
    (Elara, tapestry, em-dashes, ellipses, and common LLM-ism markers).
    """

    DEFAULT_REGEX = re.compile(
        r"(\b(?:elara|clara|tapestry|testament|symphony|whispered|shiver|gaze|ethereal|unspoken|heartbeat|echoed)\b|—|--|\.\.\.|…)",
        re.IGNORECASE,
    )

    def __init__(self, pattern: re.Pattern = DEFAULT_REGEX):
        self.pattern = pattern

    @staticmethod
    def _normalize_text(text: Any) -> str:
        if text is None or (isinstance(text, float) and not np.isfinite(text)):
            return ""
        if isinstance(text, bytes):
            text = text.decode("utf-8", errors="replace")
        s = unicodedata.normalize("NFKC", str(text))
        return "".join(ch for ch in s if unicodedata.category(ch) != "Cf")

    def flag_shortcuts(self, texts_a: Sequence[Any], texts_b: Sequence[Any]) -> np.ndarray:
        if isinstance(texts_a, (str, bytes)) or isinstance(texts_b, (str, bytes)):
            raise TypeError("texts_a and texts_b must be sequences of texts, not a single string.")
        if len(texts_a) != len(texts_b):
            raise ValueError(f"Pair length mismatch: len(texts_a)={len(texts_a)} != len(texts_b)={len(texts_b)}.")
        return np.array(
            [
                bool(self.pattern.search(self._normalize_text(a)) or self.pattern.search(self._normalize_text(b)))
                for a, b in zip(texts_a, texts_b)
            ],
            dtype=bool,
        )


# ------------------------------------------------------------------------------
# 4. Single-Shot ValidationLedger & Frozen Statistical Gate
# ------------------------------------------------------------------------------
@dataclass
class ClaimResult:
    hypothesis: str
    n_cal_total: int
    n_cal_clean: int
    k_cal_clean: int
    acc_cal_raw: float
    acc_cal_clean: float
    cal_selection_gap: float
    p_exact_cal: float
    alpha_bonf: float
    lcb_bonf_cal: float
    n_test_clean: int
    acc_test_raw: float
    acc_test_clean: float
    p_exact_test: float
    lcb_bonf_test: float
    n_ood_clean: Optional[int]
    acc_ood_clean: Optional[float]
    lcb_bonf_ood: Optional[float]
    ood_shift_abs: Optional[float]
    leakage_blocked: bool
    selection_bias_blocked: bool
    ood_blocked: bool
    claim: bool
    in_domain_confirmed: bool
    cross_domain_confirmed: bool
    scope_status: str
    thr: float = THR
    alpha: float = ALPHA
    family_size: int = 1
    min_clean_n: int = MIN_CLEAN_N
    require_ood: bool = True
    ood_evaluated: bool = False
    frozen_parameters: bool = True
    ledger_id: str = ""
    ledger_token: str = ""


def _validate_count(value: Any, name: str) -> int:
    if isinstance(value, bool) or isinstance(value, np.bool_):
        raise ValueError(f"{name} must be an integer count, got {value!r}.")
    if isinstance(value, (int, np.integer)):
        return int(value)
    raise ValueError(f"{name} must be an integer count, got {value!r}.")


def clopper_pearson_lcb(k: int, n: int, alpha_family: float) -> float:
    """One-sided Clopper-Pearson lower bound at level alpha_family.

    alpha_family is the per-hypothesis level actually used, for example alpha/m.
    """
    if not np.isfinite(alpha_family) or not (0.0 < alpha_family < 1.0):
        raise ValueError(f"alpha_family must be in (0, 1), got {alpha_family}.")
    k, n = _validate_count(k, "k"), _validate_count(n, "n")
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts k={k}, n={n}.")
    if k == 0 or n == 0:
        return 0.0
    return float(beta.ppf(alpha_family, k, n - k + 1))


def exact_binom_pval_composite(k: int, n: int, p0: float = THR) -> float:
    if not np.isfinite(p0) or not (0.0 < p0 < 1.0):
        raise ValueError(f"p0 must be in (0, 1), got {p0}.")
    k, n = _validate_count(k, "k"), _validate_count(n, "n")
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts k={k}, n={n}.")
    if k == 0 or n == 0:
        return 1.0
    return float(binom.sf(k - 1, n, p0))


class ValidationLedger:
    """Single-shot (cal, test, ood) split lock preventing replay, role rotation, and subset fishing.

    IDs are stored only as SHA-256 hashes, so a ledger can be persisted with
    save()/load() and reused across processes without storing raw row IDs.
    """

    def __init__(self, ledger_id: Optional[str] = None) -> None:
        self.ledger_id = ledger_id or uuid.uuid4().hex
        self._evaluated_eval_ids: set[str] = set()
        self._seen_train_ids: set[str] = set()

    @staticmethod
    def _hash_id(value: Any) -> str:
        return hashlib.sha256(str(value).encode("utf-8")).hexdigest()

    @staticmethod
    def _hash_ids(ids: Sequence[str]) -> str:
        canonical = json.dumps(sorted(str(x) for x in ids), separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _validate_id_list(ids: Sequence[str], name: str) -> set[str]:
        if isinstance(ids, (str, bytes)):
            raise TypeError(f"{name} must be a sequence of IDs, not a single string.")
        if len(ids) == 0:
            raise ValueError(f"{name} cannot be empty.")
        hashed = []
        for x in ids:
            if x is None or (isinstance(x, float) and not np.isfinite(x)):
                raise ValueError(f"{name} contains a missing ID.")
            text = str(x).strip()
            if not text or text.lower() in {"nan", "none", "<na>"}:
                raise ValueError(f"{name} contains a missing ID.")
            hashed.append(ValidationLedger._hash_id(text))
        s = set(hashed)
        if len(s) != len(hashed):
            raise ValueError(f"Duplicate IDs detected within {name}.")
        return s

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ledger_id": self.ledger_id,
            "evaluated_eval_id_hashes": sorted(self._evaluated_eval_ids),
            "seen_train_id_hashes": sorted(self._seen_train_ids),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ValidationLedger":
        ledger = cls(ledger_id=str(data.get("ledger_id") or uuid.uuid4().hex))
        ledger._evaluated_eval_ids = set(data.get("evaluated_eval_id_hashes", []))
        ledger._seen_train_ids = set(data.get("seen_train_id_hashes", []))
        return ledger

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)
            f.write("\n")

    @classmethod
    def load(cls, path: str) -> "ValidationLedger":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def check_splits(
        self,
        cal_ids: Sequence[str],
        test_ids: Sequence[str],
        train_ids: Optional[Sequence[str]] = None,
        ood_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[set[str], set[str], set[str], set[str], str]:
        s_cal = self._validate_id_list(cal_ids, "cal_ids")
        s_test = self._validate_id_list(test_ids, "test_ids")
        if s_cal & s_test:
            raise ValueError(f"Split leakage: {len(s_cal & s_test)} overlapping IDs between CAL and TEST.")

        s_ood: set[str] = set()
        if ood_ids is not None:
            s_ood = self._validate_id_list(ood_ids, "ood_ids")
            if (s_ood & s_cal) or (s_ood & s_test):
                raise ValueError("Split leakage: OOD overlaps with CAL or TEST.")

        s_tr: set[str] = set()
        if train_ids is not None:
            s_tr = self._validate_id_list(train_ids, "train_ids")
            if (s_tr & s_cal) or (s_tr & s_test) or (s_tr & s_ood):
                raise ValueError("Split leakage: TRAIN overlaps with CAL, TEST, or OOD.")
            if s_tr & self._evaluated_eval_ids:
                raise RuntimeError("Split leakage: TRAIN overlaps previously evaluated IDs.")

        all_new_eval = s_cal | s_test | s_ood
        if all_new_eval & self._seen_train_ids:
            raise RuntimeError("Split leakage: evaluation IDs overlap previously registered TRAIN IDs.")
        if all_new_eval & self._evaluated_eval_ids:
            raise RuntimeError("Evaluation split fishing detected: IDs already evaluated in a prior call.")

        ood_token = self._hash_ids(ood_ids) if ood_ids is not None else "NO_OOD"  # R4 (v2.6.1): safe for NumPy arrays
        token = f"{self._hash_ids(cal_ids)}:{self._hash_ids(test_ids)}:{ood_token}"
        return s_cal, s_test, s_ood, s_tr, token

    def verify_and_lock_splits(
        self,
        cal_ids: Sequence[str],
        test_ids: Sequence[str],
        train_ids: Optional[Sequence[str]] = None,
        ood_ids: Optional[Sequence[str]] = None,
    ) -> str:
        s_cal, s_test, s_ood, s_tr, token = self.check_splits(cal_ids, test_ids, train_ids, ood_ids)
        self._evaluated_eval_ids |= (s_cal | s_test | s_ood)
        self._seen_train_ids |= s_tr
        return token


def _validate_binary_wins(arr: Any, expected_len: int, hyp: str, split_name: str) -> np.ndarray:
    if isinstance(arr, (str, bytes)):
        raise ValueError(f"Hypothesis '{hyp}' {split_name} wins must be a sequence of binary values.")
    raw = np.asarray(arr)
    if raw.ndim != 1 or len(raw) != expected_len:
        raise ValueError(f"Hypothesis '{hyp}' {split_name} wins must be 1D of length {expected_len}.")
    if np.issubdtype(raw.dtype, np.bool_):
        return raw.astype(int)
    if np.issubdtype(raw.dtype, np.complexfloating) or not np.issubdtype(raw.dtype, np.number):
        raise ValueError(f"Hypothesis '{hyp}' {split_name} wins must be numeric/bool binary.")
    vals = raw.astype(float)
    if not np.all(np.isfinite(vals)) or not np.all((vals == 0.0) | (vals == 1.0)):
        raise ValueError(f"Hypothesis '{hyp}' {split_name} wins must contain finite {{0, 1}} values.")
    return vals.astype(int)


def _validate_flag_array(flag: Optional[Sequence[bool]], expected_len: int, name: str) -> np.ndarray:
    if flag is None:
        return np.zeros(expected_len, dtype=bool)
    if isinstance(flag, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of booleans or {{0, 1}}.")
    arr = np.asarray(flag)
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(f"{name} must contain booleans or {{0, 1}}.")
    if arr.ndim != 1 or len(arr) != expected_len:
        raise ValueError(f"{name} must be 1D of length {expected_len}.")
    if not np.issubdtype(arr.dtype, np.bool_):
        vals = arr.astype(float)
        if not np.all(np.isfinite(vals) & ((vals == 0.0) | (vals == 1.0))):
            raise ValueError(f"{name} must contain booleans or {{0, 1}}.")
        return vals.astype(bool)
    return arr


def _eval_split_stats(
    wins: np.ndarray,
    clean_mask: np.ndarray,
    thr: float,
    alpha_m: float,
    min_clean_n: int,
    ni_margin: float = 0.0,
) -> Tuple[int, int, float, float, float, float, float, bool, bool, bool]:
    wins = np.asarray(wins, dtype=int)
    clean_mask = np.asarray(clean_mask, dtype=bool)
    acc_raw = float(wins.mean())
    w_clean = wins[clean_mask]
    n_clean = int(clean_mask.sum())
    k_clean = int(w_clean.sum()) if n_clean > 0 else 0
    acc_clean = (k_clean / n_clean) if n_clean > 0 else 0.0
    sel_gap = acc_clean - acc_raw

    if n_clean < min_clean_n:
        # R1 (v2.6.1): do NOT report leakage when the real problem is too few clean pairs.
        return n_clean, k_clean, acc_raw, acc_clean, sel_gap, 1.0, 0.0, False, False, False

    p_exact = exact_binom_pval_composite(k_clean, n_clean, thr - ni_margin)
    lcb = clopper_pearson_lcb(k_clean, n_clean, alpha_m)
    stat_pass = (lcb >= (thr - ni_margin)) and (p_exact <= alpha_m)

    # R2 (v2.6.1): leakage needs a real drop (> MAX_DIFFICULTY_GAP), not binomial jitter straddling thr.
    leak_blocked = bool(
        (acc_raw >= thr)
        and (acc_clean < thr)
        and ((acc_raw - acc_clean) > MAX_DIFFICULTY_GAP)
    )
    sel_blocked = bool((sel_gap > MAX_DIFFICULTY_GAP) or (acc_raw < thr <= acc_clean))
    return n_clean, k_clean, acc_raw, acc_clean, sel_gap, p_exact, lcb, stat_pass, leak_blocked, sel_blocked


def evaluate_hypotheses(
    cal_wins: Dict[str, Any],
    test_wins: Dict[str, Any],
    cal_ids: Sequence[str],
    test_ids: Sequence[str],
    leakage_flag: Optional[Sequence[bool]] = None,
    test_leakage_flag: Optional[Sequence[bool]] = None,
    ood_leakage_flag: Optional[Sequence[bool]] = None,
    train_ids: Optional[Sequence[str]] = None,
    ood_wins: Optional[Dict[str, Any]] = None,
    ood_ids: Optional[Sequence[str]] = None,
    ledger: Optional[ValidationLedger] = None,
    require_ood: bool = True,
    thr: float = THR,
    alpha: float = ALPHA,
    min_clean_n: int = MIN_CLEAN_N,
    family_size: Optional[int] = None,
) -> pd.DataFrame:
    """Evaluate hypotheses. A ledger must be supplied explicitly.

    alpha is the family-wise level. family_size is the pre-registered family
    size m; it defaults to the number of hypotheses in this call and must not
    be smaller than that number. Use family_size when auditing one hypothesis
    from a larger pre-registered family instead of pre-dividing alpha.
    """
    if ledger is None:
        raise ValueError(
            "ledger must be supplied explicitly; pass a ValidationLedger and reuse "
            "or persist it across calls so split replay is blocked."
        )
    if not np.isfinite(thr) or not np.isfinite(alpha) or not (0.0 < thr < 1.0) or not (0.0 < alpha < 1.0):
        raise ValueError("Invalid thr or alpha.")
    min_clean_n = _validate_count(min_clean_n, "min_clean_n")
    if min_clean_n < 1:
        raise ValueError("min_clean_n must be at least 1.")
    if (ood_wins is not None) != (ood_ids is not None):
        raise ValueError("`ood_wins` and `ood_ids` must either both be provided or both be None.")

    hypotheses = list(cal_wins.keys())
    if len(hypotheses) == 0 or set(test_wins.keys()) != set(hypotheses):
        raise ValueError("`cal_wins` must be non-empty and match `test_wins` keys.")
    if ood_wins is not None and set(ood_wins.keys()) != set(hypotheses):
        raise ValueError("`ood_wins` keys must match `cal_wins` keys.")
    m = len(hypotheses) if family_size is None else _validate_count(family_size, "family_size")
    if m < len(hypotheses):
        raise ValueError("family_size must be at least the number of hypotheses in this call.")

    active_ledger = ledger
    active_ledger.check_splits(cal_ids=cal_ids, test_ids=test_ids, train_ids=train_ids, ood_ids=ood_ids)

    n_cal_total, n_test_total = len(cal_ids), len(test_ids)
    n_ood_total = len(ood_ids) if ood_ids is not None else 0

    cal_clean_mask = ~_validate_flag_array(leakage_flag, n_cal_total, "leakage_flag")
    test_clean_mask = ~_validate_flag_array(test_leakage_flag, n_test_total, "test_leakage_flag")
    ood_clean_mask = (
        ~_validate_flag_array(ood_leakage_flag, n_ood_total, "ood_leakage_flag")
        if ood_ids is not None
        else np.zeros(0, dtype=bool)
    )

    v_cal = {h: _validate_binary_wins(cal_wins[h], n_cal_total, h, "cal") for h in hypotheses}
    v_test = {h: _validate_binary_wins(test_wins[h], n_test_total, h, "test") for h in hypotheses}
    v_ood = (
        {h: _validate_binary_wins(ood_wins[h], n_ood_total, h, "ood") for h in hypotheses}
        if ood_wins is not None
        else {}
    )

    ledger_token = active_ledger.verify_and_lock_splits(
        cal_ids=cal_ids, test_ids=test_ids, train_ids=train_ids, ood_ids=ood_ids
    )
    frozen_parameters = bool(thr == THR and alpha == ALPHA and min_clean_n == MIN_CLEAN_N)

    alpha_m = alpha / m
    results: List[ClaimResult] = []

    for hyp in hypotheses:
        n_cal_c, k_cal_c, acc_cal_r, acc_cal_c, cal_gap, p_cal, lcb_cal, cal_pass, cal_leak, cal_sel = _eval_split_stats(
            v_cal[hyp], cal_clean_mask, thr, alpha_m, min_clean_n
        )
        n_test_c, _, acc_test_r, acc_test_c, test_gap, p_test, lcb_test, test_pass, test_leak, test_sel = (
            _eval_split_stats(v_test[hyp], test_clean_mask, thr, alpha_m, min_clean_n)
        )

        has_ood = ood_wins is not None
        if has_ood:
            n_ood_c, _, _, acc_ood_c, ood_gap, _, lcb_ood, ood_ni, ood_leak, ood_sel = _eval_split_stats(
                v_ood[hyp], ood_clean_mask, thr, alpha_m, min_clean_n, ni_margin=OOD_NI_MARGIN
            )
            ood_shift_abs = abs(acc_cal_c - acc_ood_c)
            ood_blocked = bool(not (ood_ni and (ood_shift_abs <= OOD_MAX_SHIFT) and not ood_leak and not ood_sel))
        else:
            n_ood_c, acc_ood_c, lcb_ood, ood_shift_abs = None, None, None, None
            ood_leak, ood_sel, ood_gap = False, False, 0.0
            # No OOD evaluation means cross-domain is not confirmed, even when
            # the caller only asked for an in-domain verdict. ood_blocked only
            # says whether missing OOD blocks the requested scope.
            ood_blocked = bool(require_ood)

        claim = bool(cal_pass and not cal_leak and not cal_sel)
        in_dom = bool(claim and test_pass and not test_leak and not test_sel)
        cross_dom = bool(in_dom and has_ood and not ood_blocked)

        if n_cal_c < min_clean_n:
            scope = f"REJECTED_CAL_INSUFFICIENT_CLEAN_N ({n_cal_c} < {min_clean_n})"
        elif cal_leak:
            scope = "REJECTED_CAL_LEAKAGE"
        elif cal_sel:
            scope = f"REJECTED_CAL_SELECTION_BIAS (gap {cal_gap:.3f})"
        elif not cal_pass:
            scope = "REJECTED_CAL_STAT"
        elif n_test_c < min_clean_n:
            scope = f"REJECTED_TEST_INSUFFICIENT_CLEAN_N ({n_test_c} < {min_clean_n})"
        elif test_leak:
            scope = "REJECTED_TEST_LEAKAGE"
        elif test_sel:
            scope = f"REJECTED_TEST_SELECTION_BIAS (gap {test_gap:.3f})"
        elif not test_pass:
            scope = f"REJECTED_TEST_STAT (LCB {lcb_test:.3f} < {thr:.2f})"
        elif not has_ood:
            scope = "REJECTED_OOD (OOD_MISSING)" if require_ood else "IN_DOMAIN_ONLY"
        elif ood_blocked:
            if n_ood_c is not None and n_ood_c < min_clean_n:
                scope = f"REJECTED_OOD_INSUFFICIENT_CLEAN_N ({n_ood_c} < {min_clean_n})"
            elif ood_leak:
                scope = "REJECTED_OOD_LEAKAGE"
            elif ood_sel:
                scope = f"REJECTED_OOD_SELECTION_BIAS (gap {ood_gap:.3f})"
            elif ood_shift_abs is not None and ood_shift_abs > OOD_MAX_SHIFT:
                scope = f"REJECTED_OOD (SHIFT {ood_shift_abs:.3f} > {OOD_MAX_SHIFT})"
            else:
                scope = f"REJECTED_OOD (LCB_OOD {lcb_ood:.3f} < {thr - OOD_NI_MARGIN:.2f})"
        else:
            scope = "CONFIRMED_CROSS_DOMAIN"

        results.append(
            ClaimResult(
                hypothesis=hyp,
                n_cal_total=n_cal_total,
                n_cal_clean=n_cal_c,
                k_cal_clean=k_cal_c,
                acc_cal_raw=round(acc_cal_r, 4),
                acc_cal_clean=round(acc_cal_c, 4),
                cal_selection_gap=round(cal_gap, 4),
                p_exact_cal=round(p_cal, 6),
                alpha_bonf=round(alpha_m, 6),
                lcb_bonf_cal=round(lcb_cal, 4),
                n_test_clean=n_test_c,
                acc_test_raw=round(acc_test_r, 4),
                acc_test_clean=round(acc_test_c, 4),
                p_exact_test=round(p_test, 6),
                lcb_bonf_test=round(lcb_test, 4),
                n_ood_clean=n_ood_c,
                acc_ood_clean=round(acc_ood_c, 4) if acc_ood_c is not None else None,
                lcb_bonf_ood=round(lcb_ood, 4) if lcb_ood is not None else None,
                ood_shift_abs=round(ood_shift_abs, 4) if ood_shift_abs is not None else None,
                leakage_blocked=bool(cal_leak or test_leak or ood_leak),
                selection_bias_blocked=bool(cal_sel or test_sel or ood_sel),
                ood_blocked=ood_blocked,
                claim=claim,
                in_domain_confirmed=in_dom,
                cross_domain_confirmed=cross_dom,
                scope_status=scope,
                thr=float(thr),
                alpha=float(alpha),
                family_size=int(m),
                min_clean_n=int(min_clean_n),
                require_ood=bool(require_ood),
                ood_evaluated=bool(has_ood),
                frozen_parameters=frozen_parameters,
                ledger_id=active_ledger.ledger_id,
                ledger_token=ledger_token,
            )
        )

    return pd.DataFrame([asdict(r) for r in results])
