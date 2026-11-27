"""Tests for market-price retrieval using mocked provider responses."""

from unittest.mock import Mock

import pandas as pd
import pytest

from healthcap.data.market_client import MarketDataClient


def test_market_client_extracts_adjusted_close_prices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dates = pd.date_range("2024-01-02", periods=2, freq="B")
    columns = pd.MultiIndex.from_tuples(
        [("Close", "SPY"), ("Close", "XLV")]
    )
    provider_data = pd.DataFrame(
        [[470.0, 130.0], [475.0, 132.0]],
        index=dates,
        columns=columns,
    )
    download = Mock(return_value=provider_data)
    monkeypatch.setattr("healthcap.data.market_client.yf.download", download)

    result = MarketDataClient().get_adjusted_close(
        ["spy", "xlv"],
        start="2024-01-01",
    )

    assert list(result.columns) == ["SPY", "XLV"]
    assert result.loc[dates[1], "SPY"] == 475.0
    assert result.index.name == "date"
    assert download.call_args.kwargs["auto_adjust"] is True


def test_market_client_rejects_empty_ticker_list() -> None:
    with pytest.raises(ValueError):
        MarketDataClient().get_adjusted_close([], start="2024-01-01")
