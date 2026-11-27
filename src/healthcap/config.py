"""Application settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable runtime settings.

    Environment variables are read at construction time so tests and scripts
    can provide isolated configurations without mutating module-level state.
    """

    fred_api_key: str | None
    log_level: str
    request_timeout_seconds: float

    @classmethod
    def from_environment(cls) -> Settings:
        """Create settings from HEALTHCAP_* environment variables."""
        timeout_raw = os.getenv("HEALTHCAP_REQUEST_TIMEOUT_SECONDS", "20")
        try:
            timeout = float(timeout_raw)
        except ValueError as exc:
            raise ValueError(
                "HEALTHCAP_REQUEST_TIMEOUT_SECONDS must be a positive number."
            ) from exc

        if timeout <= 0:
            raise ValueError(
                "HEALTHCAP_REQUEST_TIMEOUT_SECONDS must be greater than zero."
            )

        log_level = os.getenv("HEALTHCAP_LOG_LEVEL", "INFO").upper()
        allowed_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if log_level not in allowed_levels:
            raise ValueError(
                "HEALTHCAP_LOG_LEVEL must be one of: "
                + ", ".join(sorted(allowed_levels))
            )

        api_key = os.getenv("HEALTHCAP_FRED_API_KEY", "").strip() or None
        return cls(
            fred_api_key=api_key,
            log_level=log_level,
            request_timeout_seconds=timeout,
        )
