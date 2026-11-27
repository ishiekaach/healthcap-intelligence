"""Event-study utilities for event-driven financial research."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from healthcap.exceptions import DataValidationError


def benchmark_adjusted_event_study(
    asset_returns: pd.Series,
    benchmark_returns: pd.Series,
    event_dates: Sequence[pd.Timestamp | str],
    *,
    window_before: int = 5,
    window_after: int = 5,
) -> pd.DataFrame:
    """Measure asset-minus-benchmark returns around dated events.

    Event day zero is the first available trading observation on or after the
    supplied calendar event date. This convention maps weekend/holiday events
    to the next trading session. Events after a market close may need to be
    shifted by the researcher to the next session before calling this function.

    The function uses a simple market-adjusted return model:
    abnormal_return = asset_return - benchmark_return.
    Cumulative abnormal returns are the arithmetic cumulative sum over the
    event window. This is a descriptive event-study baseline, not a causal
    estimate. Overlapping windows are retained and should be interpreted with
    care.
    """
    if window_before < 0 or window_after < 0:
        raise ValueError("Event-window lengths must be non-negative.")
    if len(event_dates) == 0:
        raise DataValidationError("At least one event date is required.")
    if not isinstance(asset_returns.index, pd.DatetimeIndex):
        raise DataValidationError("asset_returns must have a DatetimeIndex.")
    if not isinstance(benchmark_returns.index, pd.DatetimeIndex):
        raise DataValidationError("benchmark_returns must have a DatetimeIndex.")
    if asset_returns.index.has_duplicates or benchmark_returns.index.has_duplicates:
        raise DataValidationError("Return series must not contain duplicate dates.")

    events = [pd.Timestamp(event) for event in event_dates]
    if len(set(events)) != len(events):
        raise DataValidationError("Event dates must be unique.")

    aligned = pd.concat(
        [
            asset_returns.rename("asset_return"),
            benchmark_returns.rename("benchmark_return"),
        ],
        axis=1,
        join="inner",
    ).sort_index()
    aligned = aligned.dropna()

    if aligned.empty:
        raise DataValidationError("No overlapping return observations are available.")

    event_frames: list[pd.DataFrame] = []
    mapped_event_dates: set[pd.Timestamp] = set()

    for event_date in events:
        position = aligned.index.searchsorted(event_date, side="left")
        first_position = position - window_before
        last_position = position + window_after

        if first_position < 0 or last_position >= len(aligned):
            raise DataValidationError(
                f"Insufficient return history for event {event_date.date()} "
                "and the requested event window."
            )

        event_window = aligned.iloc[first_position : last_position + 1].copy()
        trading_date = event_window.index[window_before]
        if trading_date in mapped_event_dates:
            raise DataValidationError(
                "Multiple event dates map to the same trading session."
            )
        mapped_event_dates.add(trading_date)

        event_window["abnormal_return"] = (
            event_window["asset_return"] - event_window["benchmark_return"]
        )
        event_window["cumulative_abnormal_return"] = event_window[
            "abnormal_return"
        ].cumsum()
        event_window["event_date"] = event_date
        event_window["event_trading_date"] = trading_date
        event_window["relative_day"] = range(
            -window_before,
            window_after + 1,
        )
        event_window = event_window.reset_index(names="observation_date")
        event_window = event_window.set_index(["event_date", "relative_day"])
        event_frames.append(event_window)

    return pd.concat(event_frames).sort_index()
