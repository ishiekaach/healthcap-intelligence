"""Econometric regression helpers for aligned time-series research."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from healthcap.exceptions import DataValidationError

CovarianceType = Literal["nonrobust", "HC3", "HAC"]


@dataclass(frozen=True, slots=True)
class RegressionResult:
    """Compact, labeled output from an ordinary least squares regression."""

    coefficients: pd.Series
    p_values: pd.Series
    confidence_intervals: pd.DataFrame
    residuals: pd.Series
    r_squared: float
    adjusted_r_squared: float
    observations: int
    covariance_type: str


def run_ols(
    dependent: pd.Series,
    independent: pd.DataFrame,
    *,
    add_intercept: bool = True,
    covariance_type: CovarianceType = "HAC",
    maxlags: int = 5,
) -> RegressionResult:
    """Fit OLS after aligning observations and removing incomplete rows.

    HAC covariance uses Newey-West-style heteroskedasticity and autocorrelation
    robust standard errors. It changes inference, not the fitted OLS
    coefficients. Results describe statistical associations and do not, by
    themselves, establish causal relationships.
    """
    if not isinstance(dependent.index, pd.DatetimeIndex):
        raise DataValidationError("dependent must have a DatetimeIndex.")
    if not isinstance(independent.index, pd.DatetimeIndex):
        raise DataValidationError("independent must have a DatetimeIndex.")
    if dependent.index.has_duplicates or independent.index.has_duplicates:
        raise DataValidationError("Regression inputs must not have duplicate dates.")
    if independent.empty or independent.shape[1] == 0:
        raise DataValidationError("At least one independent variable is required.")
    if independent.columns.has_duplicates:
        raise DataValidationError("Independent variable names must be unique.")
    if covariance_type not in {"nonrobust", "HC3", "HAC"}:
        raise ValueError("covariance_type must be 'nonrobust', 'HC3', or 'HAC'.")
    if maxlags < 0:
        raise ValueError("maxlags must be non-negative.")

    dependent_name = dependent.name or "dependent"
    if dependent_name in independent.columns:
        raise DataValidationError(
            "The dependent variable name must differ from predictor names."
        )

    combined = pd.concat(
        [dependent.rename(dependent_name), independent],
        axis=1,
        join="inner",
    )
    combined = combined.replace([np.inf, -np.inf], np.nan).dropna()

    parameter_count = independent.shape[1] + int(add_intercept)
    if len(combined) <= parameter_count:
        raise DataValidationError(
            "Regression requires more complete observations than parameters."
        )
    if covariance_type == "HAC" and maxlags >= len(combined):
        raise ValueError("HAC maxlags must be smaller than the sample size.")

    try:
        import statsmodels.api as sm
    except ImportError as exc:
        raise ImportError(
            "Regression requires the analytics extra: pip install -e '.[analytics]'."
        ) from exc

    y = combined[dependent_name]
    x = combined[independent.columns]
    if add_intercept:
        x = sm.add_constant(x, has_constant="add")

    if not all(pd.api.types.is_numeric_dtype(x[column]) for column in x.columns):
        raise DataValidationError("All independent variables must be numeric.")

    model = sm.OLS(y, x)
    if covariance_type == "HAC":
        fitted = model.fit(
            cov_type="HAC",
            cov_kwds={"maxlags": maxlags},
        )
    else:
        fitted = model.fit(cov_type=covariance_type)

    intervals = fitted.conf_int()
    intervals.columns = ["lower", "upper"]

    return RegressionResult(
        coefficients=pd.Series(fitted.params, index=x.columns, dtype="float64"),
        p_values=pd.Series(fitted.pvalues, index=x.columns, dtype="float64"),
        confidence_intervals=intervals.astype("float64"),
        residuals=pd.Series(fitted.resid, index=combined.index, name="residual"),
        r_squared=float(fitted.rsquared),
        adjusted_r_squared=float(fitted.rsquared_adj),
        observations=int(fitted.nobs),
        covariance_type=covariance_type,
    )
