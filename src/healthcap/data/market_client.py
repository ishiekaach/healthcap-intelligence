"""Historical market data retrieval using yfinance."""

from __future__ import annotations

import logging

import pandas as pd
import yfinance as yf

from healthcap.exceptions import DataProviderError

LOGGER = logging.getLogger(__name__)


class MarketDataClient:
    """Retrieve adjusted historical market prices for public tickers."""

    def get_adjusted_close(
        self,
        tickers: list[str],
        start: str,
        end: str | None = None,
    ) -> pd.DataFrame:
        """Return adjusted close prices with dates as the index.

        Parameters follow yfinance conventions: start is inclusive and end is
        exclusive. Provider availability and licensing terms may change.
        """
        normalized = sorted({ticker.strip().upper() for ticker in tickers})
        if not normalized or any(not ticker for ticker in normalized):
            raise ValueError("Provide at least one non-empty ticker.")
        if not start:
            raise ValueError("start must be an ISO date string.")

        try:
            downloaded = yf.download(
                tickers=normalized,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
                group_by="column",
                threads=False,
            )
        except Exception as exc:  # Provider libraries may raise varied errors.
            raise DataProviderError(
                f"Market data download failed for {normalized}."
            ) from exc

        if downloaded.empty:
            raise DataProviderError(
                f"No market data returned for tickers: {normalized}."
            )

        if isinstance(downloaded.columns, pd.MultiIndex):
            level_zero = downloaded.columns.get_level_values(0)
            if "Close" not in level_zero:
                raise DataProviderError(
                    "Market data response did not contain adjusted close prices."
                )
            prices = downloaded["Close"].copy()
        elif "Close" in downloaded.columns:
            prices = downloaded[["Close"]].rename(
                columns={"Close": normalized[0]}
            )
        else:
            raise DataProviderError(
                "Market data response did not contain a Close column."
            )

        if isinstance(prices, pd.Series):
            prices = prices.to_frame(name=normalized[0])

        prices.index = pd.to_datetime(prices.index)
        prices.index.name = "date"
        prices = prices.sort_index().astype("float64")
        prices = prices.dropna(axis=1, how="all")

        if prices.empty:
            raise DataProviderError("No usable adjusted close prices were returned.")
        if (prices <= 0).any().any():
            raise DataProviderError("Market prices must be strictly positive.")

        LOGGER.info("Retrieved market prices for %s", list(prices.columns))
        return prices
