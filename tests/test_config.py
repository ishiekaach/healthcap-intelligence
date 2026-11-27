"""Tests for environment-based settings."""

import pytest

from healthcap.config import Settings


def test_settings_use_safe_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HEALTHCAP_FRED_API_KEY", raising=False)
    monkeypatch.delenv("HEALTHCAP_LOG_LEVEL", raising=False)
    monkeypatch.delenv("HEALTHCAP_REQUEST_TIMEOUT_SECONDS", raising=False)

    settings = Settings.from_environment()
    assert settings.fred_api_key is None
    assert settings.log_level == "INFO"
    assert settings.request_timeout_seconds == 20.0


def test_settings_reject_non_positive_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEALTHCAP_REQUEST_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValueError):
        Settings.from_environment()
