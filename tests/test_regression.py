"""Tests for econometric regression helpers."""

import numpy as np
import pandas as pd
import pytest

from healthcap.analytics.regression import run_ols
from healthcap.exceptions import DataValidationError


def test_ols_recovers_known_linear_relationship() -> None:
    dates = pd.date_range("2020-01-01", periods=30, freq="D")
    x = pd.Series(np.arange(30, dtype=float), index=dates, name="factor")
    y = pd.Series(2.0 + 3.0 * x, index=dates, name="outcome")

    result = run_ols(
        y,
        x.to_frame(),
        covariance_type="nonrobust",
    )

    assert result.coefficients["const"] == pytest.approx(2.0)
    assert result.coefficients["factor"] == pytest.approx(3.0)
    assert result.r_squared == pytest.approx(1.0)
    assert result.observations == 30


def test_ols_drops_missing_observations_explicitly() -> None:
    dates = pd.date_range("2020-01-01", periods=8, freq="D")
    x = pd.DataFrame({"factor": np.arange(8, dtype=float)}, index=dates)
    y = pd.Series(np.arange(8, dtype=float), index=dates, name="outcome")
    x.loc[dates[2], "factor"] = np.nan

    result = run_ols(y, x, covariance_type="nonrobust")
    assert result.observations == 7


def test_ols_rejects_insufficient_observations() -> None:
    dates = pd.date_range("2020-01-01", periods=2, freq="D")
    x = pd.DataFrame({"factor": [1.0, 2.0]}, index=dates)
    y = pd.Series([2.0, 4.0], index=dates, name="outcome")

    with pytest.raises(DataValidationError):
        run_ols(y, x, covariance_type="nonrobust")
