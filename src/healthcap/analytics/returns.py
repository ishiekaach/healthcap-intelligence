"""Return calculations for price series and price matrices."""

from __future__ import annotations

import pandas as pd

from healthcap.processing.validation import validate_price_frame


def simple_returns(
    prices: pd.Series | pd.DataFrame,
    periods: int = 1,
) -> pd.Series | pd.DataFrame:
    """Calculate arithmetic percentage returns over the requested periods.

    Missing observations remain missing. Prices are not forward-filled because
    doing so can create artificial zero returns across non-trading intervals.
    """
    if periods < 1:
        raise ValueError("periods must be a positive integer.")

    if isinstance(prices, pd.Series):
        frame = prices.to_frame()
        is_series = True
    else:
        frame = prices
        is_series = False

    validated = validate_price_frame(frame)
    result = validated.pct_change(periods=periods, fill_method=None)
    return result.iloc[:, 0].rename(prices.name) if is_series else result


def log_returns(
    prices: pd.Series | pd.DataFrame,
    periods: int = 1,
) -> pd.Series | pd.DataFrame:
    """Calculate continuously compounded returns from positive prices."""
    if periods < 1:
        raise ValueError("periods must be a positive integer.")

    if isinstance(prices, pd.Series):
        frame = prices.to_frame()
        is_series = True
    else:
        frame = prices
        is_series = False

    validated = validate_price_frame(frame)
    result = (validated / validated.shift(periods)).apply("log")
    return result.iloc[:, 0].rename(prices.name) if is_series else result
