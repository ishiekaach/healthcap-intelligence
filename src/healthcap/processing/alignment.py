"""Time-series alignment helpers with explicit missing-data behavior."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import pandas as pd

from healthcap.exceptions import DataValidationError


def align_series(
    series: Mapping[str, pd.Series],
    join: Literal["inner", "outer"] = "inner",
) -> pd.DataFrame:
    """Align named time series on their datetime indexes.

    No values are forward-filled or interpolated. The caller must choose how
    to handle missing observations after inspecting the aligned result.
    """
    if not series:
        raise DataValidationError("At least one named series is required.")
    if join not in {"inner", "outer"}:
        raise ValueError("join must be either 'inner' or 'outer'.")

    for name, values in series.items():
        if not name.strip():
            raise DataValidationError("Series names must not be empty.")
        if not isinstance(values.index, pd.DatetimeIndex):
            raise DataValidationError(f"Series {name!r} must have a DatetimeIndex.")
        if values.index.has_duplicates:
            raise DataValidationError(f"Series {name!r} has duplicate timestamps.")
        if not pd.api.types.is_numeric_dtype(values.dtype):
            raise DataValidationError(f"Series {name!r} must contain numeric values.")

    aligned = pd.concat(
        {name: values.rename(name) for name, values in series.items()},
        axis=1,
        join=join,
    )
    return aligned.sort_index()


def monthly_last_observation(series: pd.Series) -> pd.Series:
    """Return the final observed value in each calendar month.

    This operation labels each result at calendar month-end. It does not
    forward-fill missing months or claim that the value was known at month-end.
    For real-time research, align observations by their release/availability
    dates rather than assuming the observation date is the publication date.
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        raise DataValidationError("series must have a DatetimeIndex.")
    if series.index.has_duplicates:
        raise DataValidationError("series contains duplicate timestamps.")
    if not pd.api.types.is_numeric_dtype(series.dtype):
        raise DataValidationError("series must contain numeric values.")

    return series.sort_index().resample("ME").last()
