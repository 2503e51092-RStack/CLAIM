#!/usr/bin/env python3
"""
CLAIM v2.7.0 Sanitizer Module (hardened; frozen v2.6.2 `src/claim_core.py`,
`src/claim_fast.py`, and `src/claim_cli.py` remain untouched).

Implements uncentered slope-only linear residualization with fail-closed guards:
  1. Uncentered slope-only residualization (keeps intercept): fits
     `score = intercept + confounder @ slope + eps` strictly on `train`
     (optionally L2-penalizing slopes only, never the intercept) and returns
     `score - confounder @ slope`, preserving the intercept even when one side
     is systematically longer (`E[words_diff] != 0`).
  2. Pairwise raw-tie preservation (both fit and transform):
     - `fit(..., drop_raw_ties=True)` (default) excludes raw ties
       (`|raw| < tie_tol`) from slope estimation so sparse features do not
       attenuate the fitted slope (B2: keeping 50% length-independent ties gave
       win share 0.941 vs 0.500 when excluded).
     - `transform(..., preserve_raw_ties=True)` (default) keeps raw ties and
       non-finite raw entries as `NaN`; `clip=False` is the default so train
       quantile caps cannot flip residual signs.
     - `binarize_pairwise_v270` marks every raw tie (`|raw| < tol` or
       non-finite) as `non_tie=False`.
  3. Discrete / sign-valued score guard (review #1): linear residualization
     cannot debias binary/sign-valued scores (`<= 2` unique non-tie values).
     `fit(...)` raises `ValueError` unless `allow_discrete=True`, in which case
     `discrete_score_warning=True` and `certifiable=False`.
  4. Finite-train & leverage-adjusted slope uncertainty guard (B3, review #2):
     requires `n_fit >= MIN_FIT_N` (`1000`) AND
     `(|mean(C)| @ slope_se_vec) / resid_sd <= MAX_SLOPE_SHIFT_Z` (`0.05`) on
     both `train` (in `fit`) and `eval` (in `transform`). At `mean_wd=30, sd=5,
     n_train=1000`, `bias_z=0.190` (false rejects `0.100-0.225`) and is refused.
  5. Residual-SD-scaled nonlinearity guard (B4, review #3): tests `[1, C]` vs
     `[1, C, c_std^2, sign(c)*log1p(|c|)]` via F-test and measures
     `nonlin_rms_z = sqrt(mean((yhat_nl - yhat_lin)^2)) / resid_sd`. When
     `p <= NONLIN_ALPHA` (`0.001`) and `nonlin_rms_z >= NONLIN_MIN_RMS_Z` (`0.05`),
     flags `linear_assumption_flagged=True`, sets `certifiable=False`, and
     raises `ValueError` unless `allow_nonlinear=True`.
  6. Fail-closed `transform`: refuses any feature with `certifiable=False`
     unless `allow_uncertifiable=True` is explicitly passed for diagnostics.

Explicit Assumptions & Scope:
  1. Linear length effect on continuous `score` (linear residualization does
     not fix nonlinear length bias; flagged features are refused).
  2. Length (`words_diff`) is not a proxy for true quality.
  3. Excluding raw ties from the slope fit assumes ties are independent of length.
  4. `src/claim_cli.py` remains untouched on frozen v2.6.2 `claim_core.py`.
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
MIN_UNIQUE_CONTINUOUS = 3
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
    nonlin_f_stat: float
    nonlin_p_value: float
    nonlin_delta_r2: float
    nonlin_rms_z: float
    linear_assumption_flagged: bool
    certifiable: bool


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

        self.confounder_cols = list(confounder_cols)
        self.ridge_alpha = float(ridge_alpha)
        self.q_low = float(q_low)
        self.q_high = float(q_high)
        self.tie_tol = float(tie_tol)
        self.min_fit_n = int(min_fit_n)
        self.max_slope_shift_z = float(max_slope_shift_z)
        self.nonlin_alpha = float(nonlin_alpha)
        self.nonlin_min_rms_z = float(nonlin_min_rms_z)

        self.confounder_medians_: Dict[str, float] = {}
        self.feature_cols_: List[str] = []
        self.params_: Dict[str, SanitizerV270Params] = {}
        self.fitted_: bool = False

    @staticmethod
    def _is_valid_numeric_series(s: pd.Series) -> bool:
        return bool(pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype))

    @staticmethod
    def _impute(arr: np.ndarray, fallback: float) -> np.ndarray:
        vals = np.asarray(arr, dtype=float)
        return np.where(np.isfinite(vals), vals, fallback)

    @staticmethod
    def _leverage_bias_z(C_mat: np.ndarray, slope_se_vec: Sequence[float], resid_sd: float) -> float:
        if len(C_mat) == 0 or resid_sd <= 1e-18:
            return 0.0
        mean_abs = np.abs(np.mean(C_mat, axis=0))
        se = np.asarray(slope_se_vec, dtype=float)
        return float((mean_abs @ se) / resid_sd)

    def _raw_confounder_matrix(self, X: pd.DataFrame) -> np.ndarray:
        cols = []
        for c_col in self.confounder_cols:
            if c_col not in X.columns:
                raise KeyError(f"Confounder column '{c_col}' missing from input DataFrame.")
            if not self._is_valid_numeric_series(X[c_col]):
                raise TypeError(f"Confounder column '{c_col}' must be non-boolean numeric.")
            cols.append(self._impute(X[c_col].to_numpy(), self.confounder_medians_[c_col]))
        return np.column_stack(cols)

    def _nonlinearity_test(
        self, C_fit: np.ndarray, y_fit: np.ndarray, yhat_lin: np.ndarray, rss_lin: float, resid_sd: float
    ) -> Tuple[float, float, float, float]:
        """F-test & residual-SD-scaled RMS shift vs `[1, C, c_std^2, sign(c)*log1p(|c|)]`."""
        n_fit = len(y_fit)
        tss = float(np.sum((y_fit - float(np.mean(y_fit))) ** 2))
        if tss <= 1e-18 or resid_sd <= 1e-18:
            return 0.0, 1.0, 0.0, 0.0

        extra_cols = []
        for j in range(C_fit.shape[1]):
            cj = C_fit[:, j]
            sd = float(np.std(cj))
            if sd <= 1e-12:
                continue
            cs = (cj - float(np.mean(cj))) / sd
            extra_cols.append(cs ** 2)
            extra_cols.append(np.sign(cj) * np.log1p(np.abs(cj)))
        if not extra_cols:
            return 0.0, 1.0, 0.0, 0.0

        X_nl = np.column_stack([np.ones(n_fit), C_fit] + extra_cols)
        p_lin = 1 + C_fit.shape[1]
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
        rms_z = float(np.sqrt(np.mean((yhat_nl - yhat_lin) ** 2)) / max(resid_sd, 1e-18))
        return float(f_stat), p_val, float(delta_r2), rms_z

    def fit(
        self,
        X_train: pd.DataFrame,
        feature_cols: Optional[Sequence[str]] = None,
        drop_raw_ties: bool = True,
        allow_small_train: bool = False,
        allow_discrete: bool = False,
        allow_nonlinear: bool = False,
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

        if len(target_cols) == 0:
            raise ValueError("No valid numeric feature columns available to sanitize.")
        self.feature_cols_ = list(target_cols)

        p_dim = 1 + C_all.shape[1]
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

            if n_fit < p_dim + 1:
                raise ValueError(
                    f"Feature '{col}' has insufficient non-tie rows (n_fit={n_fit}) for {p_dim} parameters."
                )

            y_fit = raw_vals[fit_mask]
            C_fit = C_all[fit_mask]

            # Guard #1: discrete / sign-valued scores cannot be linearly debiased.
            n_unique_fit = int(len(np.unique(np.round(y_fit, 9))))
            discrete_warn = n_unique_fit < MIN_UNIQUE_CONTINUOUS
            if discrete_warn and not allow_discrete:
                raise ValueError(
                    f"Feature '{col}' is discrete/sign-valued ({n_unique_fit} unique non-tie value(s)). "
                    "Linear residualization cannot debias binary or sign-valued scores. "
                    "Provide continuous scores or pass allow_discrete=True for diagnostic inspection only."
                )
            if discrete_warn:
                warnings.warn(
                    f"Feature '{col}' is discrete/sign-valued ({n_unique_fit} unique value(s)); "
                    "marked non-certifiable.",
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

            X_design = np.column_stack([np.ones(n_fit), C_fit])
            if self.ridge_alpha > 0.0:
                gram = X_design.T @ X_design
                pen = np.diag([0.0] + [self.ridge_alpha] * C_fit.shape[1])  # never penalize intercept
                try:
                    gram_reg = gram + pen
                    coef = np.linalg.solve(gram_reg, X_design.T @ y_fit)
                    cov_scale = np.linalg.inv(gram_reg)
                except np.linalg.LinAlgError as exc:
                    raise ValueError("Confounder design is singular.") from exc
            else:
                coef, *_ = np.linalg.lstsq(X_design, y_fit, rcond=None)
                cov_scale = np.linalg.pinv(X_design.T @ X_design)

            intercept = float(coef[0])
            slopes = coef[1:].astype(float)
            yhat_lin = X_design @ coef
            resid_lin = y_fit - yhat_lin
            rss_lin = float(resid_lin @ resid_lin)
            s2 = rss_lin / max(n_fit - p_dim, 1)
            resid_sd = float(np.sqrt(max(s2, 0.0)))
            se_all = np.sqrt(np.maximum(np.diag(cov_scale) * s2, 0.0))
            slope_se = [float(s) for s in se_all[1:]]

            # Guard #2b: leverage-adjusted slope uncertainty bound on train.
            bias_z = self._leverage_bias_z(C_fit, slope_se, resid_sd)
            lev_warn = bias_z > self.max_slope_shift_z
            if lev_warn and not allow_small_train:
                raise ValueError(
                    f"Feature '{col}' fails the leverage-adjusted slope uncertainty guard "
                    f"(slope_leverage_bias_z={bias_z:.4f} > max_slope_shift_z={self.max_slope_shift_z:.4f}; "
                    f"n_fit={n_fit}). Slope estimation error can push null win share past 0.55 under "
                    "unequal lengths (e.g. mean_wd=30, n_train=1000). Collect more training data or pass "
                    "allow_small_train=True for diagnostics only."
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

            # Guard #3: residual-SD-scaled nonlinearity F-test.
            f_stat, p_nonlin, delta_r2, rms_z = self._nonlinearity_test(
                C_fit, y_fit, yhat_lin, rss_lin, resid_sd
            )
            nl_flag = bool((p_nonlin <= self.nonlin_alpha) and (rms_z >= self.nonlin_min_rms_z))
            if nl_flag and not allow_nonlinear:
                raise ValueError(
                    f"Feature '{col}' shows a significant nonlinear length effect "
                    f"(rms_z={rms_z:.4f} >= {self.nonlin_min_rms_z:.4f}, delta_R2={delta_r2:.4f}, "
                    f"F={f_stat:.2f}, p={p_nonlin:.2e}). Linear residualization does not remove "
                    "nonlinear length bias; pass allow_nonlinear=True for diagnostic inspection only."
                )
            if nl_flag:
                warnings.warn(
                    f"Feature '{col}' shows a significant nonlinear length effect "
                    f"(rms_z={rms_z:.4f}, delta_R2={delta_r2:.4f}, F={f_stat:.2f}, p={p_nonlin:.2e}); "
                    "marked non-certifiable.",
                    UserWarning,
                    stacklevel=2,
                )

            certifiable = not (discrete_warn or small_warn or lev_warn or nl_flag)
            self.params_[col] = SanitizerV270Params(
                intercept=intercept,
                slope_vec=[float(b) for b in slopes],
                intercept_se=float(se_all[0]),
                slope_se_vec=slope_se,
                resid_sd=resid_sd,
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
                nonlin_f_stat=f_stat,
                nonlin_p_value=p_nonlin,
                nonlin_delta_r2=delta_r2,
                nonlin_rms_z=rms_z,
                linear_assumption_flagged=nl_flag,
                certifiable=certifiable,
            )

        self.fitted_ = True
        return self

    def transform(
        self,
        X: pd.DataFrame,
        clip: bool = False,
        preserve_raw_ties: bool = True,
        allow_uncertifiable: bool = False,
    ) -> pd.DataFrame:
        """Return `score - confounder @ slope` (keeping the intercept).

        Fails closed if a feature failed any v2.7.0 fit guard (`certifiable=False`)
        or if the evaluation split exceeds the leverage-adjusted slope uncertainty
        bound, unless `allow_uncertifiable=True` is explicitly passed for diagnostics.
        """
        if not self.fitted_:
            raise RuntimeError("Sanitizer must be fitted before calling transform().")
        if X.columns.duplicated().any():
            raise ValueError("Input DataFrame contains duplicate column names.")
        if len(X) == 0:
            return pd.DataFrame(index=X.index, columns=list(self.params_.keys()), dtype=float)

        C_raw = self._raw_confounder_matrix(X)
        out = pd.DataFrame(index=X.index)

        for col, p in self.params_.items():
            if col not in X.columns:
                raise KeyError(f"Feature column '{col}' missing from input DataFrame.")
            if not p.certifiable and not allow_uncertifiable:
                reasons = []
                if p.discrete_score_warning:
                    reasons.append("discrete")
                if p.small_train_warning:
                    reasons.append("small_train")
                if p.leverage_warning:
                    reasons.append("train_leverage")
                if p.linear_assumption_flagged:
                    reasons.append("nonlinear")
                raise ValueError(
                    f"Feature '{col}' is not certifiable ({', '.join(reasons)}). "
                    "Pass allow_uncertifiable=True for diagnostic inspection only."
                )

            raw_vals = np.asarray(X[col].to_numpy(), dtype=float)
            raw_tie_or_nan = (~np.isfinite(raw_vals)) | (np.abs(raw_vals) < self.tie_tol)
            eval_C = C_raw[~raw_tie_or_nan] if (preserve_raw_ties and (~raw_tie_or_nan).any()) else C_raw
            eval_bias_z = self._leverage_bias_z(eval_C, p.slope_se_vec, p.resid_sd)
            if eval_bias_z > self.max_slope_shift_z and not allow_uncertifiable:
                raise ValueError(
                    f"Feature '{col}' eval split fails the leverage-adjusted slope uncertainty guard "
                    f"(eval_bias_z={eval_bias_z:.4f} > max_slope_shift_z={self.max_slope_shift_z:.4f}). "
                    "Evaluation length shift amplifies training slope error; collect more training data "
                    "or pass allow_uncertifiable=True for diagnostics only."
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
    """Binarize pairwise residualized scores while keeping every raw tie missing.

    Returns `(wins, non_tie)` where `non_tie` is False whenever either the raw
    score or the sanitized residual is non-finite or satisfies `|x| < tol`.
    """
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
