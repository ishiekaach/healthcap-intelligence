"""Risk statistics for periodic return series."""

from __future__ import annotations

import pandas as pd


def annualized_volatility(
    returns: pd.Series | pd.DataFrame,
    periods_per_year: int = 252,
    min_observations: int = 2,
) -> pd.Series | float:
    """Estimate annualized sample volatility from periodic simple returns.

    The square-root-of-time scaling assumes returns are sufficiently stable
    and weakly dependent. It is a convention, not a universal law.
    """
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive.")
    if min_observations < 2:
        raise ValueError("min_observations must be at least 2.")

    if isinstance(returns, pd.Series):
        if returns.count() < min_observations:
            return float("nan")
        return float(returns.std(ddof=1) * periods_per_year**0.5)

    volatility = returns.std(ddof=1, skipna=True) * periods_per_year**0.5
    return volatility.where(returns.count() >= min_observations)


def maximum_drawdown(prices: pd.Series) -> float:
    """Return the most negative peak-to-trough drawdown in a price series."""
    if prices.empty:
        raise ValueError("prices must contain at least one observation.")
    if (prices.dropna() <= 0).any():
        raise ValueError("Observed prices must be strictly positive.")

    observed = prices.dropna()
    if observed.empty:
        return float("nan")
    drawdowns = observed / observed.cummax() - 1.0
    return float(drawdowns.min())
