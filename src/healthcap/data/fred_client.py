"""Client for retrieving economic observations from the FRED API."""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd
import requests

from healthcap.exceptions import DataProviderError

LOGGER = logging.getLogger(__name__)
FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"


class FredClient:
    """Small, testable client for the FRED series observations endpoint."""

    def __init__(
        self,
        api_key: str,
        timeout_seconds: float = 20.0,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("A non-empty FRED API key is required.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero.")

        self._api_key = api_key
        self._timeout = timeout_seconds
        self._session = session or requests.Session()

    def get_series(
        self,
        series_id: str,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pd.Series:
        """Retrieve one FRED series as a date-indexed float Series.

        FRED's "." missing-value marker is converted to NaN and is never
        interpreted as zero. The returned series is sorted by observation date.
        """
        if not series_id.strip():
            raise ValueError("series_id must not be empty.")
        if start_date and end_date and start_date > end_date:
            raise ValueError("start_date must not be later than end_date.")

        params: dict[str, str | int] = {
            "api_key": self._api_key,
            "file_type": "json",
            "series_id": series_id,
            "sort_order": "asc",
        }
        if start_date:
            params["observation_start"] = start_date.isoformat()
        if end_date:
            params["observation_end"] = end_date.isoformat()

        try:
            response = self._session.get(
                FRED_OBSERVATIONS_URL,
                params=params,
                timeout=self._timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise DataProviderError(
                f"Unable to retrieve FRED series {series_id!r}."
            ) from exc

        observations = payload.get("observations")
        if not isinstance(observations, list):
            raise DataProviderError(
                f"FRED response for {series_id!r} has no observations list."
            )

        frame = pd.DataFrame(observations)
        if frame.empty:
            return pd.Series(
                dtype="float64",
                index=pd.DatetimeIndex([], name="date"),
                name=series_id,
            )

        try:
            dates = pd.to_datetime(frame["date"], errors="raise")
            # Use np.nan rather than pd.NA so the result has a native float dtype.
            values = pd.to_numeric(
                frame["value"].replace(".", float("nan")),
                errors="coerce",
            ).astype("float64")
        except (KeyError, ValueError, TypeError) as exc:
            raise DataProviderError(
                f"FRED returned an invalid observation schema for {series_id!r}."
            ) from exc

        result = pd.Series(values.to_numpy(), index=dates, name=series_id)
        result.index.name = "date"
        result = result.sort_index()
        if result.index.has_duplicates:
            raise DataProviderError(
                f"FRED returned duplicate dates for series {series_id!r}."
            )

        LOGGER.info(
            "Retrieved %s observations for FRED series %s",
            len(result),
            series_id,
        )
        return result
