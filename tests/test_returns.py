"""Tests for return calculations."""

import numpy as np
import pandas as pd
import pytest

from healthcap.analytics.returns import log_returns, simple_returns


def test_simple_returns_match_hand_calculation(sample_prices: pd.DataFrame) -> None:
    result = simple_returns(sample_prices)
    assert result.iloc[1, 0] == pytest.approx(0.01)
    assert result.iloc[2, 0] == pytest.approx(102 / 101 - 1)


def test_log_returns_match_log_price_ratio(
    sample_prices: pd.DataFrame,
) -> None:
    result = log_returns(sample_prices)
    assert result.iloc[1, 0] == pytest.approx(np.log(101 / 100))


def test_returns_preserve_missing_values() -> None:
    index = pd.date_range("2024-01-01", periods=3, freq="B")
    prices = pd.Series([100.0, np.nan, 110.0], index=index, name="asset")
    result = simple_returns(prices)
    assert pd.isna(result.iloc[1])
    assert pd.isna(result.iloc[2])


def test_returns_reject_non_positive_prices() -> None:
    index = pd.date_range("2024-01-01", periods=2, freq="B")
    prices = pd.Series([100.0, 0.0], index=index, name="asset")
    with pytest.raises(ValueError):
        simple_returns(prices)


def test_returns_reject_invalid_periods(sample_prices: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        simple_returns(sample_prices, periods=0)
