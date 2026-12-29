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
  7. Residual-SD-scaled nonlinearity guard (Guard #3, deliberately conservative
     refusal / interpretation guard): tests `[1, C]` vs
     `[1, C, c_std^2, sign(c)*log1p(|c|)]` via F-test and measures
     `nonlin_rms_z = sqrt(mean((yhat_nl - yhat_lin)^2)) / min(resid_sd, mad_sd)`.
  8. Eval confounder missingness & distribution-shift guard (V4 fail-closed +
     V1 interpretation warning):
     - `transform()` refuses missing/non-finite eval confounders unless
       `allow_missing_confounders=True`.
     - `transform()` emits a `UserWarning` and records shift telemetry in
       `last_transform_warnings_` if `eval_C` shifts in mean (`|z| > 0.50`) or
       exceeds train `[q01, q99]` on `> 5%` of rows (because mild curvature plus
       length shift can still reflect length even under the win-share null).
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

import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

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
MAD_TO_SD = 1.482602218505602
RIDGE_ALPHA = 0.0
WINSOR_Q_LOW = 0.01
WINSOR_Q_HIGH = 0.99
NONLIN_ALPHA = 0.001
NONLIN_MIN_RMS_Z = 0.05


@dataclass
class SanitizerV270Params:
    intercept: float
    slope_vec: List[float]
    intercept_se: float
    slope_se_vec: List[float]
    resid_sd: float
    mad_sd: float
    tail_scale_ratio: float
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
        if tie_tol < 0.0:
            raise ValueError("`tie_tol` must be >= 0.")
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
        self.fitted_: bool = False

    @staticmethod
    def _is_valid_numeric_series(s: pd.Series) -> bool:
        return bool(pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype))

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
                fit_mask = finite_mask & (np.abs(raw_vals) >= self.tie_tol)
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
    ) -> pd.DataFrame:
        """Return `score - confounder @ slope` (keeping the intercept)."""
        if not self.fitted_:
            raise RuntimeError("Sanitizer must be fitted before calling transform().")
        if X.columns.duplicated().any():
            raise ValueError("Input DataFrame contains duplicate column names.")
        self.last_transform_warnings_ = {}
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
            raw_tie_or_nan = (~np.isfinite(raw_vals)) | (np.abs(raw_vals) < self.tie_tol)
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
            if shift_msgs:
                warnings.warn(
                    f"Feature '{col}' interpretation warning: {'; '.join(shift_msgs)}. "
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
    raw = np.asarray(raw_scores, dtype=float)
    san = np.asarray(sanitized_scores, dtype=float)
    first = np.asarray(first_is_a, dtype=bool)
    if not (raw.shape == san.shape == first.shape):
        raise ValueError(
            f"Shape mismatch: raw={raw.shape}, sanitized={san.shape}, first_is_a={first.shape}."
        )
    raw_ok = np.isfinite(raw) & (np.abs(raw) >= tol)
    san_ok = np.isfinite(san) & (np.abs(san) >= tol)
    non_tie = raw_ok & san_ok
    wins = ((san > 0.0) == first).astype(int)
    return wins, non_tie
