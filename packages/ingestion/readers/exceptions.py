"""Custom exceptions for document ingestion."""

from packages.utils.rate_limiter import RateLimitExhaustedError as _UtilsRateLimitExhaustedError


class RateLimitExhaustedError(_UtilsRateLimitExhaustedError):
    """Raised when API rate limit retries are exhausted.

    Subclasses the generic utils error so `except packages.utils.RateLimitExhaustedError`
    catches both.
    """
