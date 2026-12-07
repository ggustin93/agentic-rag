"""Rate limiting utilities with exponential backoff.

Provides async retry logic for API calls that may hit rate limits.
Based on proven patterns from vision_api_client.py.

Usage:
    from packages.utils.rate_limiter import with_rate_limit_retry, RateLimitConfig

    # Simple usage with defaults
    response = await with_rate_limit_retry(
        client.chat.completions.create,
        model="gpt-5.4-mini",
        messages=[...],
    )

    # Custom configuration
    config = RateLimitConfig(max_retries=5, base_delay=2.0)
    response = await with_rate_limit_retry(
        api_call, config=config, **kwargs
    )
"""

import asyncio
import logging
import random
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class RateLimitExhaustedError(Exception):
    """Raised when all rate limit retries are exhausted."""

    def __init__(self, message: str = "Rate limit exhausted after all retries"):
        super().__init__(message)
        self.message = message


# Alias for backwards compatibility
RateLimitExhausted = RateLimitExhaustedError


@dataclass(frozen=True)
class RateLimitConfig:
    """Configuration for rate limit retry behavior.

    Attributes:
        max_retries: Maximum number of retry attempts (default: 3)
        base_delay: Initial delay in seconds (default: 1.0)
        max_delay: Maximum delay cap in seconds (default: 60.0)
        jitter: Add random jitter to avoid thundering herd (default: True)
        jitter_factor: Maximum jitter as fraction of delay (default: 0.1)
    """

    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    jitter: bool = True
    jitter_factor: float = 0.1


# Default configuration (conservative defaults for most use cases)
DEFAULT_CONFIG = RateLimitConfig()


def _calculate_delay(attempt: int, config: RateLimitConfig) -> float:
    """Calculate delay for a given retry attempt with exponential backoff.

    Args:
        attempt: Current attempt number (0-indexed)
        config: Rate limit configuration

    Returns:
        Delay in seconds (with optional jitter)
    """
    # Exponential backoff: base_delay * 2^attempt
    delay = config.base_delay * (2**attempt)

    # Cap at max_delay
    delay = min(delay, config.max_delay)

    # Add jitter if enabled (helps avoid thundering herd)
    if config.jitter:
        jitter = delay * config.jitter_factor * random.random()
        delay += jitter

    return delay


def _is_rate_limit_error(error: Exception) -> bool:
    """Check if an exception is a rate limit error.

    Handles multiple error types:
    - OpenAI RateLimitError
    - HTTP 429 status codes
    - Generic rate limit indicators

    Args:
        error: Exception to check

    Returns:
        True if this is a rate limit error
    """
    error_type = type(error).__name__
    error_str = str(error).lower()

    # OpenAI SDK RateLimitError
    if error_type == "RateLimitError":
        return True

    # Check for 429 in error message
    if "429" in str(error):
        return True

    # Check for rate limit keywords
    rate_limit_keywords = ["rate limit", "rate_limit", "too many requests", "throttl"]
    if any(kw in error_str for kw in rate_limit_keywords):
        return True

    return False


async def with_rate_limit_retry(
    func: Callable[..., Awaitable[T]],
    config: Optional[RateLimitConfig] = None,
    on_retry: Optional[Callable[[int, float, Exception], None]] = None,
    **kwargs: Any,
) -> T:
    """Execute an async function with rate limit retry logic.

    Uses exponential backoff when rate limits are hit.
    Other exceptions are raised immediately.

    Args:
        func: Async function to execute
        config: Rate limit configuration (uses defaults if not provided)
        on_retry: Optional callback called on each retry (attempt, delay, error)
        **kwargs: Arguments to pass to the function

    Returns:
        Result from the function

    Raises:
        RateLimitExhausted: If all retries are exhausted
        Exception: Any non-rate-limit exception is re-raised immediately

    Example:
        response = await with_rate_limit_retry(
            client.chat.completions.create,
            model="gpt-5.4-mini",
            messages=[{"role": "user", "content": "Hello"}],
        )
    """
    config = config or DEFAULT_CONFIG

    last_error: Optional[Exception] = None

    for attempt in range(config.max_retries):
        try:
            return await func(**kwargs)
        except Exception as e:
            if not _is_rate_limit_error(e):
                # Not a rate limit error, re-raise immediately
                raise

            last_error = e
            wait_time = _calculate_delay(attempt, config)

            logger.warning(
                f"Rate limit hit, waiting {wait_time:.1f}s "
                f"(attempt {attempt + 1}/{config.max_retries})"
            )

            # Call optional retry callback
            if on_retry:
                on_retry(attempt, wait_time, e)

            await asyncio.sleep(wait_time)

    # All retries exhausted
    raise RateLimitExhausted(
        f"Rate limit exhausted after {config.max_retries} attempts. Last error: {last_error}"
    )


async def with_rate_limit_retry_or_fallback(
    func: Callable[..., Awaitable[T]],
    fallback: T,
    config: Optional[RateLimitConfig] = None,
    log_fallback: bool = True,
    **kwargs: Any,
) -> T:
    """Execute with rate limit retry, returning fallback if exhausted.

    Useful when you want graceful degradation instead of raising exceptions.

    Args:
        func: Async function to execute
        fallback: Value to return if rate limit is exhausted
        config: Rate limit configuration
        log_fallback: Whether to log when falling back (default: True)
        **kwargs: Arguments to pass to the function

    Returns:
        Result from function, or fallback if rate limit exhausted

    Example:
        expanded = await with_rate_limit_retry_or_fallback(
            expand_query,
            fallback=original_query,
            query=original_query,
        )
    """
    try:
        return await with_rate_limit_retry(func, config=config, **kwargs)
    except RateLimitExhausted as e:
        if log_fallback:
            logger.warning(f"Using fallback value due to rate limit: {e.message}")
        return fallback
    except Exception as e:
        # Non-rate-limit errors also trigger fallback
        if log_fallback:
            logger.warning(f"Using fallback value due to error: {e}")
        return fallback
