"""Correlation analysis for aligned financial time series."""

from __future__ import annotations

import pandas as pd


def correlation_matrix(
    observations: pd.DataFrame,
    min_periods: int = 30,
) -> pd.DataFrame:
    """Calculate pairwise Pearson correlations using available observations."""
    if min_periods < 2:
        raise ValueError("min_periods must be at least 2.")
    if observations.shape[1] < 2:
        raise ValueError("At least two columns are required.")
    return observations.corr(method="pearson", min_periods=min_periods)


def rolling_correlation(
    left: pd.Series,
    right: pd.Series,
    window: int = 60,
    min_periods: int | None = None,
) -> pd.Series:
    """Calculate rolling Pearson correlation between two aligned series."""
    if window < 2:
        raise ValueError("window must be at least 2.")
    required = min_periods if min_periods is not None else window
    if required < 2 or required > window:
        raise ValueError("min_periods must be between 2 and window.")

    aligned = pd.concat(
        [left.rename("left"), right.rename("right")],
        axis=1,
    )
    return (
        aligned["left"]
        .rolling(
            window=window,
            min_periods=required,
        )
        .corr(aligned["right"])
    )
