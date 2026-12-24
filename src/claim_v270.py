#!/usr/bin/env python3
"""
CLAIM v2.7.0 Sanitizer Module (new module; frozen v2.6.2 `src/claim_core.py`
and `src/claim_cli.py` remain untouched).

Fixes two bugs discovered during v2 Part A / Stage 2 audits and addresses
Stage 3 review items B1-B4:
  1. Uncentered slope-only residualization (keeps intercept): fits
     `score = intercept + slope @ confounder + eps` strictly on `train`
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
  3. Finite-train size guard & slope SE (B3): enforces `n_fit >= MIN_FIT_N`
     (`1000`, where pure-verbosity false reject rate under `H0: p <= 0.55`,
     `n_test=500`, `alpha=0.05` drops to `~0.5%` vs `15.2%` at `n_train=100`
     and `8.2%` at `n_train=200`) unless `allow_small_train=True` is passed, and
     stores `intercept_se` and `slope_se_vec`.
  4. Nonlinear length diagnostic (B4): tests linear fit against augmenting with
     standardized `c^2` and `sign(c) * log1p(|c|)` basis terms via an F-test.
     Sets `linear_assumption_flagged=True` and warns when
     `p <= NONLIN_ALPHA` (`0.01`) and `delta_r2 >= NONLIN_DELTA_R2` (`0.005`).

Explicit Assumptions:
  1. Linear length effect on `score` (linear residualization does NOT protect
     against nonlinear length effects; do not treat flagged features as
     length-free).
  2. Length (`words_diff`) is not a proxy for true quality.
  3. Excluding raw ties from the slope fit (`drop_raw_ties=True`) assumes raw
     ties are independent of length; if ties depend on length, that exclusion
     requires separate justification.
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
RIDGE_ALPHA = 0.0
WINSOR_Q_LOW = 0.01
WINSOR_Q_HIGH = 0.99
NONLIN_ALPHA = 0.01
NONLIN_DELTA_R2 = 0.005


@dataclass
class SanitizerV270Params:
    intercept: float
    slope_vec: List[float]
    intercept_se: float
    slope_se_vec: List[float]
    median_impute: float
    res_low_cap: float
    res_high_cap: float
    n_total: int
    n_finite: int
    n_ties_dropped: int
    n_fit: int
    small_train_warning: bool
    nonlin_f_stat: float
    nonlin_p_value: float
    nonlin_delta_r2: float
    linear_assumption_flagged: bool


class TextLengthSanitizerV270:
    """Train-fitted intercept + length-slope sanitizer returning `score - slope @ wd`.

    See module docstring for explicit linearity, proxy, and tie-exclusion assumptions.
    """

    def __init__(
        self,
        confounder_cols: Sequence[str] = ("words_diff",),
        ridge_alpha: float = RIDGE_ALPHA,
        q_low: float = WINSOR_Q_LOW,
        q_high: float = WINSOR_Q_HIGH,
        tie_tol: float = TIE_TOL,
        min_fit_n: int = MIN_FIT_N,
        nonlin_alpha: float = NONLIN_ALPHA,
        nonlin_delta_r2: float = NONLIN_DELTA_R2,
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

        self.confounder_cols = list(confounder_cols)
        self.ridge_alpha = float(ridge_alpha)
        self.q_low = float(q_low)
        self.q_high = float(q_high)
        self.tie_tol = float(tie_tol)
        self.min_fit_n = int(min_fit_n)
        self.nonlin_alpha = float(nonlin_alpha)
        self.nonlin_delta_r2 = float(nonlin_delta_r2)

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

    def _raw_confounder_matrix(self, X: pd.DataFrame) -> np.ndarray:
        cols = []
        for c_col in self.confounder_cols:
            if c_col not in X.columns:
                raise KeyError(f"Confounder column '{c_col}' missing from input DataFrame.")
            if not self._is_valid_numeric_series(X[c_col]):
                raise TypeError(f"Confounder column '{c_col}' must be non-boolean numeric.")
            cols.append(self._impute(X[c_col].to_numpy(), self.confounder_medians_[c_col]))
        return np.column_stack(cols)

    def _nonlinearity_test(self, C_fit: np.ndarray, y_fit: np.ndarray, rss_lin: float) -> Tuple[float, float, float]:
        """F-test comparing `[1, C]` vs `[1, C, c_std^2, sign(c)*log1p(|c|)]`."""
        n_fit = len(y_fit)
        tss = float(np.sum((y_fit - float(np.mean(y_fit))) ** 2))
        if tss <= 1e-18:
            return 0.0, 1.0, 0.0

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
            return 0.0, 1.0, 0.0

        X_nl = np.column_stack([np.ones(n_fit), C_fit] + extra_cols)
        p_lin = 1 + C_fit.shape[1]
        p_nl = X_nl.shape[1]
        df1 = p_nl - p_lin
        df2 = n_fit - p_nl
        if df1 <= 0 or df2 <= 0:
            return 0.0, 1.0, 0.0

        beta_nl, *_ = np.linalg.lstsq(X_nl, y_fit, rcond=None)
        res_nl = y_fit - X_nl @ beta_nl
        rss_nl = float(res_nl @ res_nl)
        gain = max(0.0, rss_lin - rss_nl)
        delta_r2 = gain / tss
        f_stat = (gain / df1) / max(rss_nl / df2, 1e-18)
        p_val = float(f_dist.sf(f_stat, df1, df2))
        return float(f_stat), p_val, float(delta_r2)

    def fit(
        self,
        X_train: pd.DataFrame,
        feature_cols: Optional[Sequence[str]] = None,
        drop_raw_ties: bool = True,
        allow_small_train: bool = False,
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

            small_warn = n_fit < self.min_fit_n
            if small_warn and not allow_small_train:
                raise ValueError(
                    f"Feature '{col}' has n_fit={n_fit} < min_fit_n={self.min_fit_n}. "
                    "Small training splits leave residual slope error that inflates false rejects "
                    "(e.g. 15.2% at n_train=100, 8.2% at n_train=200 vs 0.5% at n_train=1000 under "
                    "pure verbosity, H0: p<=0.55, test=500). Supply >= min_fit_n non-tie train rows "
                    "or pass allow_small_train=True for diagnostic fits only."
                )
            if small_warn:
                warnings.warn(
                    f"Feature '{col}' fitted on small train split (n_fit={n_fit} < {self.min_fit_n}); "
                    "slope estimation error is not propagated into the downstream binomial gate.",
                    UserWarning,
                    stacklevel=2,
                )

            y_fit = raw_vals[fit_mask]
            C_fit = C_all[fit_mask]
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
            resid_lin = y_fit - (X_design @ coef)
            rss_lin = float(resid_lin @ resid_lin)
            s2 = rss_lin / max(n_fit - p_dim, 1)
            se_all = np.sqrt(np.maximum(np.diag(cov_scale) * s2, 0.0))

            # Residual `score - C @ slope` (keeps intercept!) for train quantile caps.
            kept_res = y_fit - (C_fit @ slopes)
            res_lo = float(np.quantile(kept_res, self.q_low))
            res_hi = float(np.quantile(kept_res, self.q_high))
            med_val = float(np.median(y_fit))

            f_stat, p_nonlin, delta_r2 = self._nonlinearity_test(C_fit, y_fit, rss_lin)
            nl_flag = bool((p_nonlin <= self.nonlin_alpha) and (delta_r2 >= self.nonlin_delta_r2))
            if nl_flag:
                warnings.warn(
                    f"Feature '{col}' shows a significant nonlinear length effect "
                    f"(delta_R2={delta_r2:.4f}, F={f_stat:.2f}, p={p_nonlin:.2e}); "
                    "linear residualization does not remove nonlinear length bias.",
                    UserWarning,
                    stacklevel=2,
                )

            self.params_[col] = SanitizerV270Params(
                intercept=intercept,
                slope_vec=[float(b) for b in slopes],
                intercept_se=float(se_all[0]),
                slope_se_vec=[float(s) for s in se_all[1:]],
                median_impute=med_val,
                res_low_cap=res_lo,
                res_high_cap=res_hi,
                n_total=n_total,
                n_finite=n_finite,
                n_ties_dropped=n_ties_dropped,
                n_fit=n_fit,
                small_train_warning=small_warn,
                nonlin_f_stat=f_stat,
                nonlin_p_value=p_nonlin,
                nonlin_delta_r2=delta_r2,
                linear_assumption_flagged=nl_flag,
            )

        self.fitted_ = True
        return self

    def transform(
        self,
        X: pd.DataFrame,
        clip: bool = False,
        preserve_raw_ties: bool = True,
    ) -> pd.DataFrame:
        """Return `score - confounder @ slope` (keeping the intercept).

        Defaults:
          - `clip=False` so train quantile caps cannot flip residual signs.
          - `preserve_raw_ties=True` so raw ties (`|raw| < tie_tol`) and
            non-finite raw entries stay `NaN`.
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
            raw_vals = np.asarray(X[col].to_numpy(), dtype=float)
            slopes = np.asarray(p.slope_vec, dtype=float)
            raw_tie_or_nan = (~np.isfinite(raw_vals)) | (np.abs(raw_vals) < self.tie_tol)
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
