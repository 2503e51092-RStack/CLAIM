#!/usr/bin/env python3
"""
CLAIM v2.7.0 Sanitizer Module — Option A Hardened Fail-Closed Secondary Diagnostic
(frozen v2.6.2 `src/claim_core.py`, `src/claim_fast.py`, and `src/claim_cli.py`
remain completely untouched).

Formal Null Hypothesis & Estimand (post-attack spec change, 2026-12-29):
  - Null: "pairwise win share of length-adjusted scores <= 0.55, conditional on
    the train-fitted linear term, among raw non-ties."
  - Because the downstream gate is an exact binomial sign test on `san > 0`,
    it certifies a win share, NOT a mean "quality edge beyond length" (which
    requires untestable symmetry assumptions). Report mean adjusted difference
    with an interval only as a secondary descriptive result.
  - Exactness assumptions:
      1. Train split is disjoint from eval split (enforced by ledger).
      2. Eval pairs are independent.
      3. The raw-tie rule (`|raw| < tie_tol` excluded) is fixed in advance.

Implements uncentered slope-only linear residualization with fail-closed guards:
  1. Uncentered slope-only residualization (keeps intercept): fits
     `score = intercept + confounder @ slope + eps` strictly on `train`
     and returns `score - confounder @ slope`.
  2. Pairwise raw-tie preservation (both fit and transform):
     - `fit(..., drop_raw_ties=True)` (default) excludes raw ties
       (`|raw| < tie_tol`) from slope estimation.
     - `transform(..., preserve_raw_ties=True)` (default) keeps raw ties and
       non-finite raw entries as `NaN`; `clip=False` is the default.
     - `binarize_pairwise_v270` marks every raw tie (`|raw| < tol` or
       non-finite) as `non_tie=False`.
  3. Discrete / ordinal / coarse-lattice score guard (Guard #1, deliberately
     conservative refusal; not required for type-I validity of the win-share
     null among fixed raw non-ties):
       - `n_unique_fit < MIN_UNIQUE_CONTINUOUS` (20), OR
       - top-1 mass >= `MAX_SINGLE_VALUE_MASS` (0.25) or top-2 mass >=
         `MAX_TOP2_VALUE_MASS` (0.50) (blocks jittered-binary bypasses), OR
       - >= 99% of values lie on a coarse uniform lattice anchored at the sample
         mode with mode positive gap `step / scale_eff >= 0.15` (blocks integer
         and float-scaled Poisson/Skellam count-diffs, even with jittered outliers).
  4. Constant / unidentifiable confounder guard (Code Bug 8 fix):
     Zero-variance confounder columns are excluded from `lstsq` (slope = 0.0)
     so a constant non-zero confounder cannot steal the intercept. If a
     confounder is constant and non-zero on `train` (or constant zero on
     `train` but non-zero on `eval`), slope identification is impossible and
     the feature fails closed (`certifiable=False`).
  5. Finite-train, ridge-bias, & leverage-adjusted slope uncertainty guard
     (Guard #2): requires `n_fit >= MIN_FIT_N` (`1000`), `ridge_alpha == 0.0`
     for certification (unless `allow_ridge=True` for diagnostics), and
     `(|mean(C)| @ slope_se_vec) / min(resid_sd, mad_sd) <= MAX_SLOPE_SHIFT_Z`
     (`0.05`) on both `train` and `eval`.
  6. Heavy-tail / outlier scale guard (Guard #4, deliberately conservative
     refusal): checks `tail_scale_ratio = resid_sd / mad_sd <= MAX_TAIL_SCALE_RATIO`
     (`1.50`), where `mad_sd = 1.4826 * median(|r - median(r)|)`.
     Residual skewness telemetry (`resid_skewness`, `resid_mean_med_gap_z`,
     `skewed_resid_warning`) is always recorded; hard refusal is opt-in via
     `fit(..., reject_skewed=True)` under the locked 2026-12-29 win-share null.
  7. Residual-SD-scaled nonlinearity guard (Guard #3, deliberately conservative
     refusal / interpretation guard): tests `[1, C]` vs
     `[1, C, c_std^2, sign(c)*log1p(|c|)]` via F-test and measures
     `nonlin_rms_z = sqrt(mean((yhat_nl - yhat_lin)^2)) / min(resid_sd, mad_sd)`.
  8. Eval confounder missingness & distribution-shift guard (V4 fail-closed +
     V1 interpretation safeguard):
     - `transform()` refuses missing/non-finite eval confounders unless
       `allow_missing_confounders=True`.
     - If `eval_C` shifts in mean (`|z| > 0.50`) or exceeds train `[q01, q99]`
       on `> 5%` of rows, `transform()` still returns the output (with a
       `UserWarning`), records `last_transform_warnings_[col]`, and marks
       `last_transform_certifiable_[col] = False` (because mild unflagged
       curvature plus length shift can still reflect length under the null).
       Hard refusal is opt-in via `transform(..., reject_eval_shift=True)`.
  9. Strict type & fail-closed `transform()` guard (Code Bug 9 fix):
     Enforces `_is_valid_numeric_series` on every feature in `transform()` and
     refuses any feature with `certifiable=False` unless `allow_uncertifiable=True`.

Explicit Scope & Non-Claims:
  - `claim_v270` is a **fail-closed secondary diagnostic** for continuous,
    light-tailed, homoskedastic, i.i.d. linear features with `n_fit >= 1000`.
  - It does **not** certify a mean "quality edge beyond length" and does not
    solve length bias in general (it intentionally refuses discrete count-diffs,
    Likert scales, heavy-tailed features, nonlinear effects, small-N benchmarks
    such as HypoBench `n=200`, and high-leverage splits).
  - Clustered training sets remain explicitly out of scope.
  - `src/claim_cli.py` remains untouched on frozen v2.6.2 `claim_core.py`.
"""
from __future__ import annotations

import decimal
import re
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist

__version__ = "2.7.0"

TIE_TOL = 1e-12
MIN_FIT_N = 1000
MAX_SLOPE_SHIFT_Z = 0.05
MIN_UNIQUE_CONTINUOUS = 20
MAX_SINGLE_VALUE_MASS = 0.25
MAX_TOP2_VALUE_MASS = 0.50
INT_LATTICE_FRAC = 0.99
INT_LATTICE_MIN_STEP_Z = 0.15
MAX_TAIL_SCALE_RATIO = 1.50
MAX_RESID_SKEWNESS = 0.50
MAX_MEAN_MED_GAP_Z = 0.15
MAD_TO_SD = 1.482602218505602
RIDGE_ALPHA = 0.0
WINSOR_Q_LOW = 0.01
WINSOR_Q_HIGH = 0.99
NONLIN_ALPHA = 0.001
NONLIN_MIN_RMS_Z = 0.05
FLOAT_CMP_TOL = 1e-12


@dataclass
class SanitizerV270Params:
    intercept: float
    slope_vec: List[float]
    intercept_se: float
    slope_se_vec: List[float]
    resid_sd: float
    mad_sd: float
    tail_scale_ratio: float
    resid_skewness: float
    resid_mean_med_gap_z: float
    slope_leverage_bias_z: float
    median_impute: float
    res_low_cap: float
    res_high_cap: float
    n_total: int
    n_finite: int
    n_ties_dropped: int
    n_fit: int
    n_unique_fit: int
    discrete_score_warning: bool
    small_train_warning: bool
    leverage_warning: bool
    heavy_tail_warning: bool
    skewed_resid_warning: bool
    unidentifiable_confounder_warning: bool
    ridge_warning: bool
    nonlin_f_stat: float
    nonlin_p_value: float
    nonlin_delta_r2: float
    nonlin_rms_z: float
    linear_assumption_flagged: bool
    certifiable: bool
    constant_confounder_mask: List[bool]
    train_c_mean_vec: List[float]
    train_c_std_vec: List[float]
    train_c_q01_vec: List[float]
    train_c_q99_vec: List[float]


class TextLengthSanitizerV270:
    """Train-fitted intercept + length-slope sanitizer returning `score - C @ slope`."""

    def __init__(
        self,
        confounder_cols: Sequence[str] = ("words_diff",),
        ridge_alpha: float = RIDGE_ALPHA,
        q_low: float = WINSOR_Q_LOW,
        q_high: float = WINSOR_Q_HIGH,
        tie_tol: float = TIE_TOL,
        min_fit_n: int = MIN_FIT_N,
        max_slope_shift_z: float = MAX_SLOPE_SHIFT_Z,
        nonlin_alpha: float = NONLIN_ALPHA,
        nonlin_min_rms_z: float = NONLIN_MIN_RMS_Z,
        max_tail_scale_ratio: float = MAX_TAIL_SCALE_RATIO,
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
        if not np.isfinite(tie_tol) or tie_tol < 0.0:
            raise ValueError("`tie_tol` must be finite and >= 0.")
        if min_fit_n < 4:
            raise ValueError("`min_fit_n` must be >= 4.")
        if max_slope_shift_z <= 0.0:
            raise ValueError("`max_slope_shift_z` must be > 0.")
        if max_tail_scale_ratio <= 1.0:
            raise ValueError("`max_tail_scale_ratio` must be > 1.0.")

        self.confounder_cols = list(confounder_cols)
        self.ridge_alpha = float(ridge_alpha)
        self.q_low = float(q_low)
        self.q_high = float(q_high)
        self.tie_tol = float(tie_tol)
        self.min_fit_n = int(min_fit_n)
        self.max_slope_shift_z = float(max_slope_shift_z)
        self.nonlin_alpha = float(nonlin_alpha)
        self.nonlin_min_rms_z = float(nonlin_min_rms_z)
        self.max_tail_scale_ratio = float(max_tail_scale_ratio)

        self.confounder_medians_: Dict[str, float] = {}
        self.feature_cols_: List[str] = []
        self.params_: Dict[str, SanitizerV270Params] = {}
        self.last_transform_warnings_: Dict[str, List[str]] = {}
        self.last_transform_certifiable_: Dict[str, bool] = {}
        self.fitted_: bool = False

    @staticmethod
    def _is_valid_numeric_series(s: pd.Series) -> bool:
        return bool(
            pd.api.types.is_numeric_dtype(s.dtype)
            and not pd.api.types.is_bool_dtype(s.dtype)
            and not pd.api.types.is_complex_dtype(s.dtype)
        )

    @staticmethod
    def _impute(arr: np.ndarray, fallback: float) -> np.ndarray:
        vals = np.asarray(arr, dtype=float)
        return np.where(np.isfinite(vals), vals, fallback)

    @staticmethod
    def _robust_mad_sd(resid: np.ndarray) -> float:
        if len(resid) == 0:
            return 0.0
        med = float(np.median(resid))
        mad = float(np.median(np.abs(resid - med)))
        return float(MAD_TO_SD * mad)

    @staticmethod
    def _effective_scale(resid_sd: float, mad_sd: float) -> float:
        if mad_sd > 1e-18 and resid_sd > 1e-18:
            return min(resid_sd, mad_sd)
        return max(resid_sd, mad_sd)

    @staticmethod
    def _leverage_bias_z(C_mat: np.ndarray, slope_se_vec: Sequence[float], scale_eff: float) -> float:
        if len(C_mat) == 0 or scale_eff <= 1e-18:
            return 0.0
        mean_abs = np.abs(np.mean(C_mat, axis=0))
        se = np.asarray(slope_se_vec, dtype=float)
        return float((mean_abs @ se) / scale_eff)

    @staticmethod
    def _check_discrete_support(y_fit: np.ndarray) -> Tuple[int, bool, str]:
        """Pre-fit check for binary/sign, low-cardinality ordinal, or point-mass dominated scores."""
        rounded = np.round(y_fit, 9)
        _, counts = np.unique(rounded, return_counts=True)
        n_unique = int(len(counts))
        n_fit = len(y_fit)
        sorted_counts = np.sort(counts)[::-1]
        top1_mass = float(sorted_counts[0] / n_fit) if n_fit else 1.0
        top2_mass = float(sorted_counts[:2].sum() / n_fit) if n_fit else 1.0

        if n_unique < MIN_UNIQUE_CONTINUOUS:
            return n_unique, True, f"low_cardinality({n_unique}<{MIN_UNIQUE_CONTINUOUS})"
        if top1_mass >= MAX_SINGLE_VALUE_MASS or top2_mass >= MAX_TOP2_VALUE_MASS:
            return n_unique, True, f"point_mass_dominated(top1={top1_mass:.3f},top2={top2_mass:.3f})"
        return n_unique, False, ""

    @staticmethod
    def _check_integer_lattice(y_fit: np.ndarray, scale_eff: float) -> Tuple[bool, str]:
        """Post-fit check for coarse uniform lattices (integers or float-scaled count diffs).

        Uses the mode positive gap among rounded unique values and anchors at the
        sample mode so a few jittered outliers cannot defeat detection.
        Deliberately conservative refusal under the win-share null.
        """
        if scale_eff <= 1e-18 or len(y_fit) == 0:
            return False, ""
        # Fast exact-integer check (unchanged behavior for unscaled Poisson/Skellam)
        int_frac = float(np.mean(np.abs(y_fit - np.round(y_fit)) <= 1e-9))
        int_step_z = 1.0 / scale_eff
        if int_frac >= INT_LATTICE_FRAC and int_step_z >= INT_LATTICE_MIN_STEP_Z:
            return True, f"integer_lattice(int_frac={int_frac:.3f},step_z={int_step_z:.3f})"

        # General coarse uniform lattice check (mode gap + mode anchor; jitter-resistant)
        y_round = np.round(y_fit, 9)
        u_vals, u_counts = np.unique(y_round, return_counts=True)
        if len(u_vals) < 2:
            return False, ""
        pos_diffs = np.diff(u_vals)
        pos_diffs = pos_diffs[pos_diffs > 1e-9]
        if len(pos_diffs) == 0:
            return False, ""
        gap_bins, gap_counts = np.unique(np.round(pos_diffs, 6), return_counts=True)
        mode_step = float(gap_bins[int(np.argmax(gap_counts))])
        if mode_step <= 1e-9:
            return False, ""
        step_z = mode_step / scale_eff
        if step_z < INT_LATTICE_MIN_STEP_Z:
            return False, ""
        anchor = float(u_vals[int(np.argmax(u_counts))])
        k = (y_fit - anchor) / mode_step
        on_grid = float(np.mean(np.abs(k - np.round(k)) <= 1e-5))
        if on_grid >= INT_LATTICE_FRAC:
            return True, f"coarse_lattice(step={mode_step:.6g},on_grid={on_grid:.3f},step_z={step_z:.3f})"
        return False, ""

    def _raw_confounder_matrix(self, X: pd.DataFrame, fail_on_missing: bool = False) -> np.ndarray:
        cols = []
        for c_col in self.confounder_cols:
            if c_col not in X.columns:
                raise KeyError(f"Confounder column '{c_col}' missing from input DataFrame.")
            if not self._is_valid_numeric_series(X[c_col]):
                raise TypeError(f"Confounder column '{c_col}' must be non-boolean numeric.")
            raw_c = np.asarray(X[c_col].to_numpy(), dtype=float)
            bad_n = int((~np.isfinite(raw_c)).sum())
            if fail_on_missing and bad_n > 0:
                raise ValueError(
                    f"Confounder column '{c_col}' has {bad_n} missing/non-finite value(s) in eval. "
                    "Pass allow_missing_confounders=True for diagnostic imputation only."
                )
            cols.append(self._impute(raw_c, self.confounder_medians_[c_col]))
        return np.column_stack(cols)

    def _nonlinearity_test(
        self, C_fit: np.ndarray, y_fit: np.ndarray, yhat_lin: np.ndarray, rss_lin: float, scale_eff: float
    ) -> Tuple[float, float, float, float]:
        """F-test & scale-normalized RMS shift vs `[1, C_active, c_std^2, sign(c)*log1p(|c|)]`."""
        n_fit = len(y_fit)
        tss = float(np.sum((y_fit - float(np.mean(y_fit))) ** 2))
        if tss <= 1e-18 or scale_eff <= 1e-18:
            return 0.0, 1.0, 0.0, 0.0

        active_cols = []
        extra_cols = []
        for j in range(C_fit.shape[1]):
            cj = C_fit[:, j]
            sd = float(np.std(cj))
            if sd <= 1e-12:
                continue
            active_cols.append(cj)
            cs = (cj - float(np.mean(cj))) / sd
            extra_cols.append(cs ** 2)
            extra_cols.append(np.sign(cj) * np.log1p(np.abs(cj)))
        if not extra_cols:
            return 0.0, 1.0, 0.0, 0.0

        X_nl = np.column_stack([np.ones(n_fit)] + active_cols + extra_cols)
        p_lin = 1 + len(active_cols)
        p_nl = X_nl.shape[1]
        df1 = p_nl - p_lin
        df2 = n_fit - p_nl
        if df1 <= 0 or df2 <= 0:
            return 0.0, 1.0, 0.0, 0.0

        beta_nl, *_ = np.linalg.lstsq(X_nl, y_fit, rcond=None)
        yhat_nl = X_nl @ beta_nl
        res_nl = y_fit - yhat_nl
        rss_nl = float(res_nl @ res_nl)
        gain = max(0.0, rss_lin - rss_nl)
        delta_r2 = gain / tss
        f_stat = (gain / df1) / max(rss_nl / df2, 1e-18)
        p_val = float(f_dist.sf(f_stat, df1, df2))
        rms_z = float(np.sqrt(np.mean((yhat_nl - yhat_lin) ** 2)) / max(scale_eff, 1e-18))
        return float(f_stat), p_val, float(delta_r2), rms_z

    def fit(
        self,
        X_train: pd.DataFrame,
        feature_cols: Optional[Sequence[str]] = None,
        drop_raw_ties: bool = True,
        allow_small_train: bool = False,
        allow_discrete: bool = False,
        allow_nonlinear: bool = False,
        allow_heavy_tails: bool = False,
        reject_skewed: bool = False,
        allow_ridge: bool = False,
    ) -> "TextLengthSanitizerV270":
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

        # Guard #0: Ridge penalty introduces systematic slope shrinkage bias under unequal lengths.
        ridge_warn = self.ridge_alpha > 0.0
        if ridge_warn and not allow_ridge:
            raise ValueError(
                f"ridge_alpha={self.ridge_alpha} > 0 is not certifiable because L2 shrinkage "
                "attenuates the length slope and leaks length bias under unequal lengths. "
                "Use ridge_alpha=0.0 or pass allow_ridge=True for diagnostic inspection only."
            )
        if ridge_warn:
            warnings.warn(
                f"ridge_alpha={self.ridge_alpha} > 0 introduces shrinkage bias; marked non-certifiable.",
                UserWarning,
                stacklevel=2,
            )

        self.confounder_medians_ = {}
        self.params_ = {}
        for c_col in self.confounder_cols:
            if c_col not in X_train.columns:
                raise KeyError(f"Confounder column '{c_col}' missing from X_train.")
            if not self._is_valid_numeric_series(X_train[c_col]):
                raise TypeError(f"Confounder column '{c_col}' must be non-boolean numeric.")
            raw_c = np.asarray(X_train[c_col].to_numpy(), dtype=float)
            finite_c = raw_c[np.isfinite(raw_c)]
            if len(finite_c) == 0:
                raise ValueError(f"Confounder column '{c_col}' has zero finite values in X_train.")
            self.confounder_medians_[c_col] = float(np.median(finite_c))

        C_all = self._raw_confounder_matrix(X_train)

        if feature_cols is not None:
            target_cols = list(feature_cols)
        else:
            protected_exact = {"id", "win", "winner", "label", "y", "target", "split", "pair_id"}
            conf_lower = {str(c).lower() for c in self.confounder_cols}
            target_cols = [
                c for c in X_train.columns
                if str(c).lower() not in protected_exact
                and not str(c).lower().startswith("id_")
                and not str(c).lower().endswith("_id")
                and str(c).lower() not in conf_lower
                and self._is_valid_numeric_series(X_train[c])
            ]
            if not target_cols:
                raise ValueError("No numeric feature columns selected; pass feature_cols explicitly.")

        self.feature_cols_ = list(target_cols)
        n_conf = C_all.shape[1]

        for col in target_cols:
            if col not in X_train.columns:
                raise KeyError(f"Feature column '{col}' missing from X_train.")
            if not self._is_valid_numeric_series(X_train[col]):
                raise TypeError(f"Feature column '{col}' must be non-boolean numeric.")

            raw_vals = np.asarray(X_train[col].to_numpy(), dtype=float)
            n_total = len(raw_vals)
            finite_mask = np.isfinite(raw_vals)
            n_finite = int(finite_mask.sum())
            if n_finite == 0:
                raise ValueError(f"Feature column '{col}' has zero finite values in X_train.")

            if drop_raw_ties:
                fit_mask = finite_mask & (np.abs(raw_vals) > 0.0) & (np.abs(raw_vals) >= self.tie_tol)
                n_ties_dropped = int((finite_mask & ~fit_mask).sum())
            else:
                fit_mask = finite_mask
                n_ties_dropped = 0
            n_fit = int(fit_mask.sum())

            p_full = 1 + n_conf
            if n_fit < p_full + 1:
                raise ValueError(
                    f"Feature '{col}' has insufficient non-tie rows (n_fit={n_fit}) for {p_full} parameters."
                )

            y_fit = raw_vals[fit_mask]
            C_fit = C_all[fit_mask]

            # Guard #1a: discrete / sign-valued / ordinal / point-mass dominated scores.
            n_unique_fit, discrete_warn, disc_reason = self._check_discrete_support(y_fit)
            if discrete_warn and not allow_discrete:
                raise ValueError(
                    f"Feature '{col}' is discrete/sign-valued/ordinal ({disc_reason}). "
                    "Linear residualization cannot debias discrete scores. "
                    "Provide continuous scores or pass allow_discrete=True for diagnostics only."
                )
            if discrete_warn:
                warnings.warn(
                    f"Feature '{col}' is discrete/ordinal ({disc_reason}); marked non-certifiable.",
                    UserWarning,
                    stacklevel=2,
                )

            # Guard #2a: minimum training sample count.
            small_warn = n_fit < self.min_fit_n
            if small_warn and not allow_small_train:
                raise ValueError(
                    f"Feature '{col}' has n_fit={n_fit} < min_fit_n={self.min_fit_n}. "
                    "Small training splits leave residual slope error that inflates false rejects. "
                    "Supply >= min_fit_n non-tie train rows or pass allow_small_train=True for diagnostics."
                )
            if small_warn:
                warnings.warn(
                    f"Feature '{col}' fitted on small train split (n_fit={n_fit} < {self.min_fit_n}); "
                    "marked non-certifiable.",
                    UserWarning,
                    stacklevel=2,
                )

            # Code Bug 8 fix: identify zero-variance confounder columns before lstsq
            # so a constant non-zero confounder cannot steal the intercept.
            c_stds = np.std(C_fit, axis=0)
            c_means = np.mean(C_fit, axis=0)
            const_mask = [bool(sd <= 1e-12) for sd in c_stds]
            active_idx = [j for j, is_const in enumerate(const_mask) if not is_const]
            unident_nonzero = any(
                const_mask[j] and abs(float(c_means[j])) > self.tie_tol for j in range(n_conf)
            )
            if unident_nonzero and not allow_small_train:
                raise ValueError(
                    f"Feature '{col}' has a constant non-zero confounder in train "
                    "(length slope is unidentifiable from the intercept). "
                    "Pass allow_small_train=True for diagnostic inspection only."
                )
            if unident_nonzero:
                warnings.warn(
                    f"Feature '{col}' has a constant non-zero confounder; slope unidentifiable, marked non-certifiable.",
                    UserWarning,
                    stacklevel=2,
                )

            p_dim = 1 + len(active_idx)
            if active_idx:
                C_act = C_fit[:, active_idx]
                X_design = np.column_stack([np.ones(n_fit), C_act])
                if self.ridge_alpha > 0.0:
                    gram = X_design.T @ X_design
                    pen = np.diag([0.0] + [self.ridge_alpha] * len(active_idx))
                    try:
                        gram_reg = gram + pen
                        coef = np.linalg.solve(gram_reg, X_design.T @ y_fit)
                        inv_reg = np.linalg.inv(gram_reg)
                        cov_scale = inv_reg @ gram @ inv_reg
                    except np.linalg.LinAlgError as exc:
                        raise ValueError("Confounder design is singular.") from exc
                else:
                    coef, *_ = np.linalg.lstsq(X_design, y_fit, rcond=None)
                    cov_scale = np.linalg.pinv(X_design.T @ X_design)
                intercept = float(coef[0])
                slopes_act = coef[1:].astype(float)
                yhat_lin = X_design @ coef
            else:
                intercept = float(np.mean(y_fit))
                slopes_act = np.zeros(0, dtype=float)
                yhat_lin = np.full(n_fit, intercept, dtype=float)
                cov_scale = np.array([[1.0 / n_fit]], dtype=float)

            slopes = np.zeros(n_conf, dtype=float)
            resid_lin = y_fit - yhat_lin
            rss_lin = float(resid_lin @ resid_lin)
            s2 = rss_lin / max(n_fit - p_dim, 1)
            resid_sd = float(np.sqrt(max(s2, 0.0)))
            mad_sd = self._robust_mad_sd(resid_lin)
            scale_eff = self._effective_scale(resid_sd, mad_sd)
            tail_ratio = (
                float(resid_sd / mad_sd)
                if (mad_sd > 1e-18 and resid_sd > 1e-18)
                else (float("inf") if resid_sd > 1e-18 else 1.0)
            )

            se_act = np.sqrt(np.maximum(np.diag(cov_scale) * s2, 0.0))
            slope_se = [0.0] * n_conf
            for k_act, j in enumerate(active_idx):
                slopes[j] = float(slopes_act[k_act])
                slope_se[j] = float(se_act[1 + k_act])

            # Guard #1b: coarse integer lattice (e.g. Poisson / Skellam count-diff).
            if not discrete_warn:
                lat_warn, lat_reason = self._check_integer_lattice(y_fit, scale_eff)
                if lat_warn:
                    discrete_warn = True
                    if not allow_discrete:
                        raise ValueError(
                            f"Feature '{col}' is a discrete integer lattice ({lat_reason}). "
                            "Linear residualization cannot debias integer count-difference scores. "
                            "Pass allow_discrete=True for diagnostic inspection only."
                        )
                    warnings.warn(
                        f"Feature '{col}' is a discrete integer lattice ({lat_reason}); marked non-certifiable.",
                        UserWarning,
                        stacklevel=2,
                    )

            # Guard #4: heavy-tail / outlier scale distortion (`resid_sd / mad_sd`).
            # Only evaluated for continuous (non-discrete) scores because MAD can be 0
            # identically on binary/discrete distributions already caught by Guard #1.
            heavy_tail_warn = bool(
                (not discrete_warn)
                and resid_sd > 1e-18
                and (tail_ratio > self.max_tail_scale_ratio)
            )
            if heavy_tail_warn and not allow_heavy_tails:
                raise ValueError(
                    f"Feature '{col}' fails the heavy-tail / outlier scale guard "
                    f"(resid_sd/mad_sd={tail_ratio:.3f} > max_tail_scale_ratio={self.max_tail_scale_ratio:.2f}). "
                    "Heavy tails or tail heteroskedasticity invalidate Gaussian leverage/nonlinearity bounds. "
                    "Pass allow_heavy_tails=True for diagnostic inspection only."
                )
            if heavy_tail_warn:
                warnings.warn(
                    f"Feature '{col}' fails heavy-tail guard (resid_sd/mad_sd={tail_ratio:.3f}); marked non-certifiable.",
                    UserWarning,
                    stacklevel=2,
                )

            # Guard #4b: residual symmetry telemetry (opt-in refusal under the locked
            # 2026-12-29 win-share null; pass reject_skewed=True to refuse skewed residuals).
            resid_mean = float(np.mean(resid_lin))
            resid_med = float(np.median(resid_lin))
            pop_sd = float(np.std(resid_lin))
            resid_skew = (
                float(np.mean(((resid_lin - resid_mean) / pop_sd) ** 3))
                if pop_sd > 1e-18
                else 0.0
            )
            mean_med_gap_z = (
                float(abs(resid_mean - resid_med) / scale_eff)
                if scale_eff > 1e-18
                else 0.0
            )
            skewed_warn = bool(
                (not discrete_warn)
                and pop_sd > 1e-18
                and (abs(resid_skew) > MAX_RESID_SKEWNESS or mean_med_gap_z > MAX_MEAN_MED_GAP_Z)
            )
            if skewed_warn and reject_skewed:
                raise ValueError(
                    f"Feature '{col}' fails the opt-in residual symmetry guard "
                    f"(skewness={resid_skew:.3f}, |mean-median|/scale={mean_med_gap_z:.3f}). "
                    "Skewed mean-zero residuals can shift the pairwise win share past 0.55 without a mean edge."
                )

            # Guard #2b: leverage-adjusted slope uncertainty bound on train (using scale_eff).
            bias_z = self._leverage_bias_z(C_fit, slope_se, scale_eff)
            lev_warn = bias_z > self.max_slope_shift_z
            if lev_warn and not allow_small_train:
                raise ValueError(
                    f"Feature '{col}' fails the leverage-adjusted slope uncertainty guard "
                    f"(slope_leverage_bias_z={bias_z:.4f} > max_slope_shift_z={self.max_slope_shift_z:.4f}; "
                    f"n_fit={n_fit}). Collect more training data or pass allow_small_train=True for diagnostics only."
                )
            if lev_warn:
                warnings.warn(
                    f"Feature '{col}' exceeds leverage bound ({bias_z:.4f} > {self.max_slope_shift_z:.4f}); "
                    "marked non-certifiable.",
                    UserWarning,
                    stacklevel=2,
                )

            kept_res = y_fit - (C_fit @ slopes)
            res_lo = float(np.quantile(kept_res, self.q_low))
            res_hi = float(np.quantile(kept_res, self.q_high))
            med_val = float(np.median(y_fit))

            # Guard #3: scale-normalized nonlinearity F-test.
            f_stat, p_nonlin, delta_r2, rms_z = self._nonlinearity_test(
                C_fit, y_fit, yhat_lin, rss_lin, scale_eff
            )
            nl_flag = bool((p_nonlin <= self.nonlin_alpha) and (rms_z >= self.nonlin_min_rms_z))
            if nl_flag and not allow_nonlinear:
                raise ValueError(
                    f"Feature '{col}' shows a significant nonlinear length effect "
                    f"(rms_z={rms_z:.4f} >= {self.nonlin_min_rms_z:.4f}, delta_R2={delta_r2:.4f}, "
                    f"F={f_stat:.2f}, p={p_nonlin:.2e}). Pass allow_nonlinear=True for diagnostics only."
                )
            if nl_flag:
                warnings.warn(
                    f"Feature '{col}' shows a significant nonlinear length effect "
                    f"(rms_z={rms_z:.4f}, F={f_stat:.2f}, p={p_nonlin:.2e}); marked non-certifiable.",
                    UserWarning,
                    stacklevel=2,
                )

            certifiable = not (
                discrete_warn
                or small_warn
                or lev_warn
                or heavy_tail_warn
                or unident_nonzero
                or ridge_warn
                or nl_flag
            )
            self.params_[col] = SanitizerV270Params(
                intercept=intercept,
                slope_vec=[float(b) for b in slopes],
                intercept_se=float(se_act[0]),
                slope_se_vec=slope_se,
                resid_sd=resid_sd,
                mad_sd=mad_sd,
                tail_scale_ratio=tail_ratio,
                resid_skewness=resid_skew,
                resid_mean_med_gap_z=mean_med_gap_z,
                slope_leverage_bias_z=bias_z,
                median_impute=med_val,
                res_low_cap=res_lo,
                res_high_cap=res_hi,
                n_total=n_total,
                n_finite=n_finite,
                n_ties_dropped=n_ties_dropped,
                n_fit=n_fit,
                n_unique_fit=n_unique_fit,
                discrete_score_warning=discrete_warn,
                small_train_warning=small_warn,
                leverage_warning=lev_warn,
                heavy_tail_warning=heavy_tail_warn,
                skewed_resid_warning=skewed_warn,
                unidentifiable_confounder_warning=unident_nonzero,
                ridge_warning=ridge_warn,
                nonlin_f_stat=f_stat,
                nonlin_p_value=p_nonlin,
                nonlin_delta_r2=delta_r2,
                nonlin_rms_z=rms_z,
                linear_assumption_flagged=nl_flag,
                certifiable=certifiable,
                constant_confounder_mask=const_mask,
                train_c_mean_vec=[float(m) for m in c_means],
                train_c_std_vec=[float(sd) for sd in c_stds],
                train_c_q01_vec=[float(np.quantile(C_fit[:, j], 0.01)) for j in range(n_conf)],
                train_c_q99_vec=[float(np.quantile(C_fit[:, j], 0.99)) for j in range(n_conf)],
            )

        self.fitted_ = True
        return self

    def transform(
        self,
        X: pd.DataFrame,
        clip: bool = False,
        preserve_raw_ties: bool = True,
        allow_uncertifiable: bool = False,
        allow_missing_confounders: bool = False,
        reject_eval_shift: bool = False,
    ) -> pd.DataFrame:
        """Return `score - confounder @ slope` (keeping the intercept)."""
        if not self.fitted_:
            raise RuntimeError("Sanitizer must be fitted before calling transform().")
        if X.columns.duplicated().any():
            raise ValueError("Input DataFrame contains duplicate column names.")
        self.last_transform_warnings_ = {}
        self.last_transform_certifiable_ = {}
        if len(X) == 0:
            return pd.DataFrame(index=X.index, columns=list(self.params_.keys()), dtype=float)

        C_raw = self._raw_confounder_matrix(X, fail_on_missing=not allow_missing_confounders)
        out = pd.DataFrame(index=X.index)

        for col, p in self.params_.items():
            if col not in X.columns:
                raise KeyError(f"Feature column '{col}' missing from input DataFrame.")
            # Code Bug 9 fix: reject boolean/non-numeric feature series in transform() just like fit().
            if not self._is_valid_numeric_series(X[col]):
                raise TypeError(f"Feature column '{col}' must be non-boolean numeric.")

            if not p.certifiable and not allow_uncertifiable:
                reasons = []
                if p.discrete_score_warning:
                    reasons.append("discrete")
                if p.small_train_warning:
                    reasons.append("small_train")
                if p.leverage_warning:
                    reasons.append("train_leverage")
                if p.heavy_tail_warning:
                    reasons.append("heavy_tail")
                if p.unidentifiable_confounder_warning:
                    reasons.append("unidentifiable_confounder")
                if p.ridge_warning:
                    reasons.append("ridge")
                if p.linear_assumption_flagged:
                    reasons.append("nonlinear")
                raise ValueError(
                    f"Feature '{col}' is not certifiable ({', '.join(reasons)}). "
                    "Pass allow_uncertifiable=True for diagnostic inspection only."
                )

            raw_vals = np.asarray(X[col].to_numpy(), dtype=float)
            raw_tie_or_nan = (~np.isfinite(raw_vals)) | (np.abs(raw_vals) == 0.0) | (np.abs(raw_vals) < self.tie_tol)
            eval_C = C_raw[~raw_tie_or_nan] if (preserve_raw_ties and (~raw_tie_or_nan).any()) else C_raw

            # If a confounder was constant (e.g. 0.0) in train, slope was unidentifiable;
            # refuse if eval has non-zero values on that confounder!
            if not allow_uncertifiable and len(eval_C) > 0:
                for j, is_const in enumerate(p.constant_confounder_mask):
                    if is_const and float(np.max(np.abs(eval_C[:, j]))) > self.tie_tol:
                        raise ValueError(
                            f"Feature '{col}' eval split has non-zero values on confounder "
                            f"'{self.confounder_cols[j]}', which was constant in train (slope unidentifiable). "
                            "Pass allow_uncertifiable=True for diagnostics only."
                        )

            scale_eff = self._effective_scale(p.resid_sd, p.mad_sd)
            eval_bias_z = self._leverage_bias_z(eval_C, p.slope_se_vec, scale_eff)
            if eval_bias_z > self.max_slope_shift_z and not allow_uncertifiable:
                raise ValueError(
                    f"Feature '{col}' eval split fails the leverage-adjusted slope uncertainty guard "
                    f"(eval_bias_z={eval_bias_z:.4f} > max_slope_shift_z={self.max_slope_shift_z:.4f}). "
                    "Pass allow_uncertifiable=True for diagnostics only."
                )

            # V1 interpretation warning: mild curvature + eval length shift can still reflect
            # length under the win-share null; warn when eval confounders shift materially vs train.
            shift_msgs: List[str] = []
            if len(eval_C) > 0:
                for j, is_const in enumerate(p.constant_confounder_mask):
                    if is_const:
                        continue
                    tr_sd = p.train_c_std_vec[j]
                    if tr_sd <= 1e-12:
                        continue
                    col_j = eval_C[:, j]
                    mean_shift_z = abs(float(np.mean(col_j)) - p.train_c_mean_vec[j]) / tr_sd
                    out_frac = float(np.mean((col_j < p.train_c_q01_vec[j]) | (col_j > p.train_c_q99_vec[j])))
                    if mean_shift_z > 0.50 or out_frac > 0.05:
                        msg = (
                            f"eval_confounder_shift({self.confounder_cols[j]}: "
                            f"mean_shift_z={mean_shift_z:.2f},outside_train_q01_q99={out_frac:.3f})"
                        )
                        shift_msgs.append(msg)
            self.last_transform_warnings_[col] = shift_msgs
            self.last_transform_certifiable_[col] = bool(p.certifiable and not shift_msgs)
            if shift_msgs:
                if reject_eval_shift and not allow_uncertifiable:
                    raise ValueError(
                        f"Feature '{col}' eval split fails opt-in confounder-shift guard: {'; '.join(shift_msgs)}. "
                        "A mild unflagged nonlinear length effect plus eval shift can still bias the adjusted win share."
                    )
                warnings.warn(
                    f"Feature '{col}' interpretation warning (marked non-certifiable in last_transform_certifiable_): "
                    f"{'; '.join(shift_msgs)}. "
                    "A mild nonlinear length effect may still influence the adjusted win share.",
                    UserWarning,
                    stacklevel=2,
                )

            slopes = np.asarray(p.slope_vec, dtype=float)
            vals = self._impute(raw_vals, p.median_impute)
            residual = vals - (C_raw @ slopes)
            if clip:
                residual = np.clip(residual, p.res_low_cap, p.res_high_cap)
            if preserve_raw_ties:
                residual = np.where(raw_tie_or_nan, np.nan, residual)
            out[col] = residual
        return out


def binarize_pairwise_v270(
    raw_scores: Sequence[float],
    sanitized_scores: Sequence[float],
    first_is_a: Sequence[bool],
    tol: float = TIE_TOL,
) -> Tuple[np.ndarray, np.ndarray]:
    """Binarize pairwise residualized scores while keeping every raw tie missing."""
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError("`tol` must be finite and >= 0.")
    raw = np.asarray(raw_scores, dtype=float)
    san = np.asarray(sanitized_scores, dtype=float)
    if isinstance(first_is_a, np.ndarray) and first_is_a.dtype == np.bool_:
        first = first_is_a
    else:
        first_obj = np.asarray(first_is_a, dtype=object)
        if first_obj.shape != raw.shape:
            raise ValueError(
                f"Shape mismatch: raw={raw.shape}, sanitized={san.shape}, first_is_a={first_obj.shape}."
            )
        for item in first_obj.flat:
            if not isinstance(item, (bool, np.bool_)):
                raise TypeError(
                    f"`first_is_a` must contain strictly boolean values, got {type(item).__name__}: {item!r}."
                )
        first = first_obj.astype(bool)
    if not (raw.shape == san.shape == first.shape):
        raise ValueError(
            f"Shape mismatch: raw={raw.shape}, sanitized={san.shape}, first_is_a={first.shape}."
        )
    raw_ok = np.isfinite(raw) & (np.abs(raw) > 0.0) & (np.abs(raw) >= tol)
    san_ok = np.isfinite(san) & (np.abs(san) > 0.0) & (np.abs(san) >= tol)
    non_tie = raw_ok & san_ok
    wins = np.where(non_tie, ((san > 0.0) == first).astype(int), -1)
    return wins, non_tie


# ------------------------------------------------------------------------------
# Hardened v2.7.0 ValidationLedger & Gate Helpers (Fixes #1, #3, #4, #6, #7)
# ------------------------------------------------------------------------------
_SHA256_HEX_CHARS = frozenset("0123456789abcdef")


_NUMERIC_ID_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _canonicalize_id_v270(value: Any) -> str:
    """Canonicalize IDs with arbitrary-precision exactness (no float collisions)."""
    if value is None or isinstance(value, (bool, np.bool_)):
        if value is None:
            raise ValueError("ID cannot be None.")
        return f"bool:{value}"
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Byte ID must be valid UTF-8.") from exc
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not np.isfinite(fval):
            raise ValueError("ID cannot be non-finite float.")
        if fval == 0.0:
            return "0"
        if fval.is_integer():
            return str(int(fval))
        return repr(fval)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "<na>", "inf", "-inf"}:
        raise ValueError("ID cannot be empty or missing.")
    # Exact arbitrary-precision canonicalization for numeric strings (handles
    # zero-padding "003", scientific notation "3e0", and >2^53 long strings).
    if _NUMERIC_ID_RE.match(text):
        try:
            with decimal.localcontext() as ctx:
                ctx.prec = max(64, len(text) + 16)
                d = decimal.Decimal(text)
            if d.is_finite():
                if d == 0:
                    return "0"
                if abs(d.adjusted()) <= 1000:
                    with decimal.localcontext() as ctx:
                        ctx.prec = max(64, len(text) + abs(d.adjusted()) + 16)
                        if d == d.to_integral_value():
                            return format(d.quantize(decimal.Decimal(1)), "f")
                        return format(d.normalize(), "f")
                return str(d.normalize())
        except (decimal.InvalidOperation, ValueError, OverflowError):
            pass
    return text


class ValidationLedgerV270:
    """Hardened v2.7.0 single-shot split lock (fixes int/float bypass and strict from_dict)."""

    def __init__(self, ledger_id: Optional[str] = None) -> None:
        import uuid

        self.ledger_id = str(ledger_id) if ledger_id is not None else uuid.uuid4().hex
        if not self.ledger_id.strip():
            raise ValueError("ledger_id cannot be empty.")
        self._evaluated_eval_ids: set[str] = set()
        self._seen_train_ids: set[str] = set()

    @staticmethod
    def _hash_canonical(text: str) -> str:
        import hashlib

        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @classmethod
    def _validate_id_list(cls, ids: Sequence[Any], name: str) -> set[str]:
        if isinstance(ids, (str, bytes)):
            raise TypeError(f"{name} must be a sequence of IDs, not a single string.")
        if len(ids) == 0:
            raise ValueError(f"{name} cannot be empty.")
        hashed: List[str] = []
        for x in ids:
            canon = _canonicalize_id_v270(x)
            hashed.append(cls._hash_canonical(canon))
        s = set(hashed)
        if len(s) != len(hashed):
            raise ValueError(f"Duplicate IDs detected within {name}.")
        return s

    @staticmethod
    def _hash_ids(ids: Sequence[Any]) -> str:
        import hashlib
        import json

        canonical = json.dumps(sorted(_canonicalize_id_v270(x) for x in ids), separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _validate_hash_list(raw: Any, key: str) -> set[str]:
        if not isinstance(raw, list):
            raise ValueError(f"Ledger field '{key}' must be a list of SHA-256 hex strings.")
        out: set[str] = set()
        for item in raw:
            if not isinstance(item, str) or len(item) != 64 or not set(item.lower()).issubset(_SHA256_HEX_CHARS):
                raise ValueError(f"Ledger field '{key}' contains an invalid SHA-256 hash: {item!r}.")
            out.add(item.lower())
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ledger_id": self.ledger_id,
            "evaluated_eval_id_hashes": sorted(self._evaluated_eval_ids),
            "seen_train_id_hashes": sorted(self._seen_train_ids),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ValidationLedgerV270":
        if not isinstance(data, dict):
            raise ValueError("Ledger JSON must be a dictionary.")
        required = ("ledger_id", "evaluated_eval_id_hashes", "seen_train_id_hashes")
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"Ledger JSON missing required key(s): {', '.join(missing)}.")
        lid = data["ledger_id"]
        if not isinstance(lid, str) or not lid.strip():
            raise ValueError("Ledger field 'ledger_id' must be a non-empty string.")
        ledger = cls(ledger_id=lid)
        ledger._evaluated_eval_ids = cls._validate_hash_list(
            data["evaluated_eval_id_hashes"], "evaluated_eval_id_hashes"
        )
        ledger._seen_train_ids = cls._validate_hash_list(
            data["seen_train_id_hashes"], "seen_train_id_hashes"
        )
        return ledger

    def save(self, path: str) -> None:
        import json

        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)
            f.write("\n")

    @classmethod
    def load(cls, path: str) -> "ValidationLedgerV270":
        import json

        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def check_splits(
        self,
        cal_ids: Sequence[Any],
        test_ids: Sequence[Any],
        train_ids: Optional[Sequence[Any]] = None,
        ood_ids: Optional[Sequence[Any]] = None,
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

        ood_token = self._hash_ids(ood_ids) if ood_ids is not None else "NO_OOD"
        token = f"{self._hash_ids(cal_ids)}:{self._hash_ids(test_ids)}:{ood_token}"
        return s_cal, s_test, s_ood, s_tr, token

    def verify_and_lock_splits(
        self,
        cal_ids: Sequence[Any],
        test_ids: Sequence[Any],
        train_ids: Optional[Sequence[Any]] = None,
        ood_ids: Optional[Sequence[Any]] = None,
    ) -> str:
        s_cal, s_test, s_ood, s_tr, token = self.check_splits(cal_ids, test_ids, train_ids, ood_ids)
        self._evaluated_eval_ids |= (s_cal | s_test | s_ood)
        self._seen_train_ids |= s_tr
        return token


@dataclass
class ClaimResultV270:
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
    test_selection_gap: float
    p_exact_test: float
    lcb_bonf_test: float
    n_ood_clean: Optional[int]
    acc_ood_raw: Optional[float]
    acc_ood_clean: Optional[float]
    ood_selection_gap: Optional[float]
    lcb_bonf_ood: Optional[float]
    ood_drop: Optional[float]
    ood_shift_abs: Optional[float]
    leakage_blocked: bool
    selection_bias_blocked: bool
    ood_blocked: bool
    cal_screen_passed: bool
    in_domain_confirmed: bool
    cross_domain_confirmed: bool
    scope_status: str
    thr: float
    alpha: float
    family_size: int
    min_clean_n: int
    max_difficulty_gap: float
    ood_max_shift: float
    ood_ni_margin: float
    two_sided_ood_shift: bool
    require_ood: bool
    ood_evaluated: bool
    frozen_parameters: bool
    ledger_id: str
    ledger_token: str


def _eval_split_stats_v270(
    wins: np.ndarray,
    clean_mask: np.ndarray,
    thr: float,
    alpha_m: float,
    min_clean_n: int,
    ni_margin: float = 0.0,
    max_difficulty_gap: float = 0.05,
) -> Tuple[int, int, float, float, float, float, float, bool, bool, bool]:
    import claim_core as _C

    wins = np.asarray(wins, dtype=int)
    clean_mask = np.asarray(clean_mask, dtype=bool)
    acc_raw = float(wins.mean())
    w_clean = wins[clean_mask]
    n_clean = int(clean_mask.sum())
    k_clean = int(w_clean.sum()) if n_clean > 0 else 0
    acc_clean = (k_clean / n_clean) if n_clean > 0 else 0.0
    sel_gap = acc_clean - acc_raw

    if n_clean < min_clean_n:
        return n_clean, k_clean, acc_raw, acc_clean, sel_gap, 1.0, 0.0, False, False, False

    # Fix #1: use the effective threshold (thr - ni_margin) consistently across stat, leakage, and selection guards.
    eff_thr = thr - ni_margin
    p_exact = _C.exact_binom_pval_composite(k_clean, n_clean, eff_thr)
    lcb = _C.clopper_pearson_lcb(k_clean, n_clean, alpha_m)
    stat_pass = (lcb >= eff_thr) and (p_exact <= alpha_m)

    leak_blocked = bool(
        (acc_raw >= eff_thr)
        and (acc_clean < eff_thr)
        and ((acc_raw - acc_clean) > max_difficulty_gap)
    )
    sel_blocked = bool((sel_gap > max_difficulty_gap) or (acc_raw < eff_thr <= acc_clean))
    return n_clean, k_clean, acc_raw, acc_clean, sel_gap, p_exact, lcb, stat_pass, leak_blocked, sel_blocked


def evaluate_hypotheses_v270(
    cal_wins: Dict[str, Any],
    test_wins: Dict[str, Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
    leakage_flag: Optional[Sequence[bool]] = None,
    test_leakage_flag: Optional[Sequence[bool]] = None,
    ood_leakage_flag: Optional[Sequence[bool]] = None,
    train_ids: Optional[Sequence[Any]] = None,
    ood_wins: Optional[Dict[str, Any]] = None,
    ood_ids: Optional[Sequence[Any]] = None,
    ledger: Optional[ValidationLedgerV270] = None,
    require_ood: bool = True,
    thr: float = 0.55,
    alpha: float = 0.05,
    min_clean_n: int = 50,
    family_size: Optional[int] = None,
    max_difficulty_gap: float = 0.05,
    ood_max_shift: float = 0.10,
    ood_ni_margin: float = 0.05,
    two_sided_ood_shift: bool = False,
) -> pd.DataFrame:
    """Hardened v2.7.0 gate fixing #1 (OOD guard threshold), #3 (one-sided drop), #4 (frozen_parameters), #6 (ledger), and #7 (all selection gaps)."""
    from dataclasses import asdict
    import claim_core as _C

    if ledger is None:
        raise ValueError("ledger must be supplied explicitly (ValidationLedgerV270).")
    if not isinstance(ledger, ValidationLedgerV270):
        raise TypeError("ledger must be a ValidationLedgerV270 instance.")
    if not np.isfinite(thr) or not np.isfinite(alpha) or not (0.0 < thr < 1.0) or not (0.0 < alpha < 1.0):
        raise ValueError("Invalid thr or alpha.")
    min_clean_n = _C._validate_count(min_clean_n, "min_clean_n")
    if min_clean_n < 1:
        raise ValueError("min_clean_n must be at least 1.")
    if (ood_wins is not None) != (ood_ids is not None):
        raise ValueError("`ood_wins` and `ood_ids` must either both be provided or both be None.")

    hypotheses = list(cal_wins.keys())
    if len(hypotheses) == 0 or set(test_wins.keys()) != set(hypotheses):
        raise ValueError("`cal_wins` must be non-empty and match `test_wins` keys.")
    if ood_wins is not None and set(ood_wins.keys()) != set(hypotheses):
        raise ValueError("`ood_wins` keys must match `cal_wins` keys.")
    m = len(hypotheses) if family_size is None else _C._validate_count(family_size, "family_size")
    if m < len(hypotheses):
        raise ValueError("family_size must be at least the number of hypotheses in this call.")

    ledger.check_splits(cal_ids=cal_ids, test_ids=test_ids, train_ids=train_ids, ood_ids=ood_ids)

    n_cal_total, n_test_total = len(cal_ids), len(test_ids)
    n_ood_total = len(ood_ids) if ood_ids is not None else 0

    cal_clean_mask = ~_C._validate_flag_array(leakage_flag, n_cal_total, "leakage_flag")
    test_clean_mask = ~_C._validate_flag_array(test_leakage_flag, n_test_total, "test_leakage_flag")
    ood_clean_mask = (
        ~_C._validate_flag_array(ood_leakage_flag, n_ood_total, "ood_leakage_flag")
        if ood_ids is not None
        else np.zeros(0, dtype=bool)
    )

    v_cal = {h: _C._validate_binary_wins(cal_wins[h], n_cal_total, h, "cal") for h in hypotheses}
    v_test = {h: _C._validate_binary_wins(test_wins[h], n_test_total, h, "test") for h in hypotheses}
    v_ood = (
        {h: _C._validate_binary_wins(ood_wins[h], n_ood_total, h, "ood") for h in hypotheses}
        if ood_wins is not None
        else {}
    )

    ledger_token = ledger.verify_and_lock_splits(
        cal_ids=cal_ids, test_ids=test_ids, train_ids=train_ids, ood_ids=ood_ids
    )

    # Fix #4: include every gate threshold/option in frozen_parameters.
    frozen_parameters = bool(
        thr == _C.THR
        and alpha == _C.ALPHA
        and min_clean_n == _C.MIN_CLEAN_N
        and max_difficulty_gap == _C.MAX_DIFFICULTY_GAP
        and ood_max_shift == _C.OOD_MAX_SHIFT
        and ood_ni_margin == _C.OOD_NI_MARGIN
        and require_ood is True
        and two_sided_ood_shift is False
    )

    alpha_m = alpha / m
    results: List[ClaimResultV270] = []

    for hyp in hypotheses:
        n_cal_c, k_cal_c, acc_cal_r, acc_cal_c, cal_gap, p_cal, lcb_cal, cal_pass, cal_leak, cal_sel = _eval_split_stats_v270(
            v_cal[hyp], cal_clean_mask, thr, alpha_m, min_clean_n, max_difficulty_gap=max_difficulty_gap
        )
        n_test_c, _, acc_test_r, acc_test_c, test_gap, p_test, lcb_test, test_pass, test_leak, test_sel = _eval_split_stats_v270(
            v_test[hyp], test_clean_mask, thr, alpha_m, min_clean_n, max_difficulty_gap=max_difficulty_gap
        )

        has_ood = ood_wins is not None
        if has_ood:
            n_ood_c, _, acc_ood_r, acc_ood_c, ood_gap, _, lcb_ood, ood_ni, ood_leak, ood_sel = _eval_split_stats_v270(
                v_ood[hyp],
                ood_clean_mask,
                thr,
                alpha_m,
                min_clean_n,
                ni_margin=ood_ni_margin,
                max_difficulty_gap=max_difficulty_gap,
            )
            # Fix #3: one-sided drop (acc_cal_c - acc_ood_c) by default, matching docstring contract.
            ood_drop = acc_cal_c - acc_ood_c
            ood_shift_abs = abs(ood_drop)
            shift_metric = ood_shift_abs if two_sided_ood_shift else ood_drop
            ood_blocked = bool(
                not (
                    ood_ni
                    and (shift_metric <= ood_max_shift + FLOAT_CMP_TOL)
                    and not ood_leak
                    and not ood_sel
                )
            )
        else:
            n_ood_c, acc_ood_r, acc_ood_c, ood_gap, lcb_ood = None, None, None, None, None
            ood_drop, ood_shift_abs = None, None
            ood_leak, ood_sel = False, False
            ood_blocked = bool(require_ood)

        cal_screen_passed = bool(cal_pass and not cal_leak and not cal_sel)
        in_dom = bool(cal_screen_passed and test_pass and not test_leak and not test_sel)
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
            elif two_sided_ood_shift and ood_shift_abs is not None and ood_shift_abs > ood_max_shift + FLOAT_CMP_TOL:
                scope = f"REJECTED_OOD (SHIFT {ood_shift_abs:.3f} > {ood_max_shift})"
            elif not two_sided_ood_shift and ood_drop is not None and ood_drop > ood_max_shift + FLOAT_CMP_TOL:
                scope = f"REJECTED_OOD (DROP {ood_drop:.3f} > {ood_max_shift})"
            else:
                scope = f"REJECTED_OOD (LCB_OOD {lcb_ood:.3f} < {thr - ood_ni_margin:.2f})"
        else:
            scope = "CONFIRMED_CROSS_DOMAIN"

        results.append(
            ClaimResultV270(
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
                test_selection_gap=round(test_gap, 4),
                p_exact_test=round(p_test, 6),
                lcb_bonf_test=round(lcb_test, 4),
                n_ood_clean=n_ood_c,
                acc_ood_raw=round(acc_ood_r, 4) if acc_ood_r is not None else None,
                acc_ood_clean=round(acc_ood_c, 4) if acc_ood_c is not None else None,
                ood_selection_gap=round(ood_gap, 4) if ood_gap is not None else None,
                lcb_bonf_ood=round(lcb_ood, 4) if lcb_ood is not None else None,
                ood_drop=round(ood_drop, 4) if ood_drop is not None else None,
                ood_shift_abs=round(ood_shift_abs, 4) if ood_shift_abs is not None else None,
                leakage_blocked=bool(cal_leak or test_leak or ood_leak),
                selection_bias_blocked=bool(cal_sel or test_sel or ood_sel),
                ood_blocked=ood_blocked,
                cal_screen_passed=cal_screen_passed,
                in_domain_confirmed=in_dom,
                cross_domain_confirmed=cross_dom,
                scope_status=scope,
                thr=float(thr),
                alpha=float(alpha),
                family_size=int(m),
                min_clean_n=int(min_clean_n),
                max_difficulty_gap=float(max_difficulty_gap),
                ood_max_shift=float(ood_max_shift),
                ood_ni_margin=float(ood_ni_margin),
                two_sided_ood_shift=bool(two_sided_ood_shift),
                require_ood=bool(require_ood),
                ood_evaluated=bool(has_ood),
                frozen_parameters=frozen_parameters,
                ledger_id=ledger.ledger_id,
                ledger_token=ledger_token,
            )
        )

    return pd.DataFrame([asdict(r) for r in results])
