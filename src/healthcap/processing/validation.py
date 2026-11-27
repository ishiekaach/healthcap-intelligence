"""Validation helpers for financial and economic time series."""

from __future__ import annotations

import pandas as pd

from healthcap.exceptions import DataValidationError


def validate_price_frame(prices: pd.DataFrame) -> pd.DataFrame:
    """Validate and return a defensive copy of a positive price matrix."""
    if prices.empty:
        raise DataValidationError("Price data must contain at least one observation.")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise DataValidationError("Price data must use a DatetimeIndex.")
    if prices.index.has_duplicates:
        raise DataValidationError("Price data contains duplicate timestamps.")
    if not prices.index.is_monotonic_increasing:
        raise DataValidationError("Price data must be sorted chronologically.")
    if prices.columns.has_duplicates:
        raise DataValidationError("Price data contains duplicate asset columns.")
    if prices.select_dtypes(include="number").shape[1] != prices.shape[1]:
        raise DataValidationError("All price columns must be numeric.")
    if prices.dropna(how="all").empty:
        raise DataValidationError("Price data contains no numeric observations.")
    if (prices.stack() <= 0).any():
        raise DataValidationError("Observed prices must be strictly positive.")
    return prices.astype("float64").copy()
