"""Tests for benchmark-adjusted event studies."""

import numpy as np
import pandas as pd
import pytest

from healthcap.analytics.event_studies import benchmark_adjusted_event_study
from healthcap.exceptions import DataValidationError


def test_event_study_calculates_abnormal_and_cumulative_returns() -> None:
    dates = pd.bdate_range("2024-01-01", periods=15)
    asset = pd.Series(0.02, index=dates, name="asset")
    benchmark = pd.Series(0.01, index=dates, name="benchmark")
    event = dates[7]

    result = benchmark_adjusted_event_study(
        asset,
        benchmark,
        [event],
        window_before=2,
        window_after=2,
    )

    assert len(result) == 5
    assert result["abnormal_return"].eq(0.01).all()
    assert result["cumulative_abnormal_return"].iloc[-1] == pytest.approx(0.05)
    assert result.index.get_level_values("relative_day").tolist() == [
        -2,
        -1,
        0,
        1,
        2,
    ]


def test_weekend_event_maps_to_next_trading_session() -> None:
    dates = pd.bdate_range("2024-01-01", periods=10)
    returns = pd.Series(0.01, index=dates)
    weekend = pd.Timestamp("2024-01-06")

    result = benchmark_adjusted_event_study(
        returns,
        returns,
        [weekend],
        window_before=0,
        window_after=0,
    )

    assert result["event_trading_date"].iloc[0] == pd.Timestamp("2024-01-08")


def test_event_study_rejects_insufficient_window_history() -> None:
    dates = pd.bdate_range("2024-01-01", periods=5)
    returns = pd.Series(0.01, index=dates)

    with pytest.raises(DataValidationError):
        benchmark_adjusted_event_study(
            returns,
            returns,
            [dates[0]],
            window_before=2,
            window_after=1,
        )


def test_event_study_rejects_duplicate_event_dates() -> None:
    dates = pd.bdate_range("2024-01-01", periods=10)
    returns = pd.Series(np.linspace(0.001, 0.01, 10), index=dates)

    with pytest.raises(DataValidationError):
        benchmark_adjusted_event_study(returns, returns, [dates[4], dates[4]])
