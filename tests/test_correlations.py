"""Tests for correlation analytics."""

import numpy as np
import pandas as pd
import pytest

from healthcap.analytics.correlations import correlation_matrix, rolling_correlation


def test_correlation_matrix_identifies_perfect_relationship() -> None:
    frame = pd.DataFrame({"x": [1, 2, 3, 4], "y": [2, 4, 6, 8]})
    result = correlation_matrix(frame, min_periods=2)
    assert result.loc["x", "y"] == pytest.approx(1.0)


def test_rolling_correlation_returns_series() -> None:
    index = pd.date_range("2024-01-01", periods=5)
    left = pd.Series([1, 2, 3, 4, 5], index=index)
    right = pd.Series([2, 4, 6, 8, 10], index=index)
    result = rolling_correlation(left, right, window=3)
    assert result.iloc[-1] == pytest.approx(1.0)
    assert np.isnan(result.iloc[0])


def test_rolling_correlation_rejects_invalid_window() -> None:
    with pytest.raises(ValueError):
        rolling_correlation(pd.Series([1, 2]), pd.Series([2, 3]), window=1)
