"""Shared pytest fixtures."""

import pandas as pd
import pytest


@pytest.fixture
def sample_prices() -> pd.DataFrame:
    """Small deterministic price matrix for analytics tests."""
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    return pd.DataFrame(
        {
            "ASSET_A": [100.0, 101.0, 102.0, 101.0, 104.0],
            "ASSET_B": [50.0, 50.5, 51.0, 50.5, 52.0],
        },
        index=dates,
    )
