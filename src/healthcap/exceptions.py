"""Domain-specific exceptions used across HealthCap Intelligence."""


class HealthCapError(Exception):
    """Base exception for expected application errors."""


class DataProviderError(HealthCapError):
    """Raised when an external data provider cannot return usable data."""


class DataValidationError(HealthCapError, ValueError):
    """Raised when input data violates an expected schema or constraint."""
