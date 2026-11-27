"""Tests for time-series alignment utilities."""

import numpy as np
import pandas as pd
import pytest

from healthcap.exceptions import DataValidationError
from healthcap.processing.alignment import align_series, monthly_last_observation


def test_align_series_preserves_missing_values() -> None:
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    left = pd.Series([1.0, 2.0], index=dates[:2])
    right = pd.Series([10.0, 30.0], index=dates[[0, 2]])

    result = align_series({"left": left, "right": right}, join="outer")

    assert result.loc[dates[1], "left"] == 2.0
    assert np.isnan(result.loc[dates[1], "right"])
    assert np.isnan(result.loc[dates[2], "left"])


def test_inner_alignment_keeps_only_shared_dates() -> None:
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    result = align_series(
        {
            "first": pd.Series([1.0, 2.0], index=dates[:2]),
            "second": pd.Series([2.0, 3.0], index=dates[1:]),
        }
    )
    assert result.index.tolist() == [dates[1]]


def test_monthly_last_observation_does_not_fill_missing_months() -> None:
    dates = pd.to_datetime(["2024-01-15", "2024-03-20"])
    values = pd.Series([1.0, 3.0], index=dates)
    result = monthly_last_observation(values)
    assert result.iloc[0] == 1.0
    assert np.isnan(result.iloc[1])
    assert result.iloc[2] == 3.0


def test_alignment_rejects_duplicate_dates() -> None:
    dates = pd.to_datetime(["2024-01-01", "2024-01-01"])
    values = pd.Series([1.0, 2.0], index=dates)
    with pytest.raises(DataValidationError):
        align_series({"duplicate": values})
