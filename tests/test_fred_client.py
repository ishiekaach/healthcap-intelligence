"""Tests for the FRED API client without making network requests."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import requests

from healthcap.data.fred_client import FredClient
from healthcap.exceptions import DataProviderError


def test_fred_client_parses_observations_and_missing_values() -> None:
    session = Mock(spec=requests.Session)
    response = Mock()
    response.json.return_value = {
        "observations": [
            {"date": "2024-02-01", "value": "2.5"},
            {"date": "2024-01-01", "value": "."},
        ]
    }
    session.get.return_value = response

    result = FredClient("test-key", session=session).get_series("TEST_SERIES")

    assert result.index.name == "date"
    assert result.name == "TEST_SERIES"
    assert result.index.is_monotonic_increasing
    assert np.isnan(result.iloc[0])
    assert result.iloc[1] == 2.5
    session.get.assert_called_once()


def test_fred_client_wraps_network_errors() -> None:
    session = Mock(spec=requests.Session)
    session.get.side_effect = requests.Timeout("provider timed out")

    with pytest.raises(DataProviderError):
        FredClient("test-key", session=session).get_series("TEST_SERIES")


def test_fred_client_rejects_reversed_date_range() -> None:
    client = FredClient("test-key")
    with pytest.raises(ValueError):
        client.get_series(
            "TEST_SERIES",
            start_date=pd.Timestamp("2024-02-01").date(),
            end_date=pd.Timestamp("2024-01-01").date(),
        )
