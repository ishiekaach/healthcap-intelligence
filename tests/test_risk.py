"""Tests for risk statistics."""

import pandas as pd
import pytest

from healthcap.analytics.risk import annualized_volatility, maximum_drawdown


def test_annualized_volatility_uses_sample_standard_deviation() -> None:
    returns = pd.Series([0.01, -0.01, 0.02, -0.02])
    expected = returns.std(ddof=1) * (252**0.5)
    assert annualized_volatility(returns) == pytest.approx(expected)


def test_maximum_drawdown_matches_peak_to_trough() -> None:
    prices = pd.Series([100.0, 120.0, 90.0, 110.0])
    assert maximum_drawdown(prices) == pytest.approx(-0.25)


def test_maximum_drawdown_rejects_empty_series() -> None:
    with pytest.raises(ValueError):
        maximum_drawdown(pd.Series(dtype="float64"))
