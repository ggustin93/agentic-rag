"""Unit tests for rate limiter utility."""

from unittest.mock import AsyncMock, patch

import pytest

from packages.utils.rate_limiter import (
    RateLimitConfig,
    RateLimitExhausted,
    _calculate_delay,
    _is_rate_limit_error,
    with_rate_limit_retry,
    with_rate_limit_retry_or_fallback,
)


class TestRateLimitConfig:
    """Tests for RateLimitConfig dataclass."""

    def test_default_config(self):
        """Test default configuration values."""
        config = RateLimitConfig()
        assert config.max_retries == 3
        assert config.base_delay == 1.0
        assert config.max_delay == 60.0
        assert config.jitter is True
        assert config.jitter_factor == 0.1

    def test_custom_config(self):
        """Test custom configuration."""
        config = RateLimitConfig(max_retries=5, base_delay=2.0, jitter=False)
        assert config.max_retries == 5
        assert config.base_delay == 2.0
        assert config.jitter is False

    def test_config_is_frozen(self):
        """Test that config is immutable."""
        config = RateLimitConfig()
        with pytest.raises(AttributeError):
            config.max_retries = 10


class TestCalculateDelay:
    """Tests for delay calculation."""

    def test_exponential_backoff(self):
        """Test exponential backoff without jitter."""
        config = RateLimitConfig(base_delay=1.0, jitter=False)

        assert _calculate_delay(0, config) == 1.0  # 1.0 * 2^0 = 1.0
        assert _calculate_delay(1, config) == 2.0  # 1.0 * 2^1 = 2.0
        assert _calculate_delay(2, config) == 4.0  # 1.0 * 2^2 = 4.0
        assert _calculate_delay(3, config) == 8.0  # 1.0 * 2^3 = 8.0

    def test_max_delay_cap(self):
        """Test that delay is capped at max_delay."""
        config = RateLimitConfig(base_delay=10.0, max_delay=30.0, jitter=False)

        assert _calculate_delay(0, config) == 10.0
        assert _calculate_delay(1, config) == 20.0
        assert _calculate_delay(2, config) == 30.0  # Capped, not 40
        assert _calculate_delay(3, config) == 30.0  # Still capped

    def test_jitter_adds_randomness(self):
        """Test that jitter adds randomness to delay."""
        config = RateLimitConfig(base_delay=1.0, jitter=True, jitter_factor=0.1)

        # With jitter, delay should be >= base but <= base * (1 + jitter_factor)
        delays = [_calculate_delay(0, config) for _ in range(100)]

        assert all(1.0 <= d <= 1.1 for d in delays)
        # Should have some variation
        assert len(set(delays)) > 1


class TestIsRateLimitError:
    """Tests for rate limit error detection."""

    def test_rate_limit_error_class(self):
        """Test detection of RateLimitError exception type."""

        class RateLimitError(Exception):
            pass

        assert _is_rate_limit_error(RateLimitError("test")) is True

    def test_429_in_message(self):
        """Test detection of 429 status code in message."""
        assert _is_rate_limit_error(Exception("Error 429: Too many requests")) is True
        assert _is_rate_limit_error(Exception("HTTP 429")) is True

    def test_rate_limit_keywords(self):
        """Test detection of rate limit keywords."""
        assert _is_rate_limit_error(Exception("Rate limit exceeded")) is True
        assert _is_rate_limit_error(Exception("rate_limit_error")) is True
        assert _is_rate_limit_error(Exception("Too many requests")) is True
        assert _is_rate_limit_error(Exception("Request throttled")) is True

    def test_non_rate_limit_errors(self):
        """Test that other errors are not detected as rate limits."""
        assert _is_rate_limit_error(Exception("Connection error")) is False
        assert _is_rate_limit_error(ValueError("Invalid input")) is False
        assert _is_rate_limit_error(TimeoutError("Request timed out")) is False


class TestWithRateLimitRetry:
    """Tests for the main retry function."""

    @pytest.mark.asyncio
    async def test_success_on_first_try(self):
        """Test successful execution on first attempt."""
        mock_func = AsyncMock(return_value="success")

        result = await with_rate_limit_retry(mock_func, arg1="value1")

        assert result == "success"
        mock_func.assert_called_once_with(arg1="value1")

    @pytest.mark.asyncio
    async def test_retry_on_rate_limit(self):
        """Test retry behavior on rate limit errors."""

        class RateLimitError(Exception):
            pass

        mock_func = AsyncMock(side_effect=[RateLimitError("limit"), "success"])

        config = RateLimitConfig(max_retries=3, base_delay=0.01, jitter=False)

        result = await with_rate_limit_retry(mock_func, config=config)

        assert result == "success"
        assert mock_func.call_count == 2

    @pytest.mark.asyncio
    async def test_exhausted_after_max_retries(self):
        """Test RateLimitExhausted raised after all retries."""

        class RateLimitError(Exception):
            pass

        mock_func = AsyncMock(side_effect=RateLimitError("always fails"))

        config = RateLimitConfig(max_retries=3, base_delay=0.01, jitter=False)

        with pytest.raises(RateLimitExhausted) as exc_info:
            await with_rate_limit_retry(mock_func, config=config)

        assert "3 attempts" in str(exc_info.value)
        assert mock_func.call_count == 3

    @pytest.mark.asyncio
    async def test_non_rate_limit_error_reraises(self):
        """Test that non-rate-limit errors are re-raised immediately."""
        mock_func = AsyncMock(side_effect=ValueError("Invalid input"))

        with pytest.raises(ValueError) as exc_info:
            await with_rate_limit_retry(mock_func)

        assert "Invalid input" in str(exc_info.value)
        mock_func.assert_called_once()  # No retries

    @pytest.mark.asyncio
    async def test_on_retry_callback(self):
        """Test that on_retry callback is called."""

        class RateLimitError(Exception):
            pass

        mock_func = AsyncMock(side_effect=[RateLimitError("limit"), "success"])
        callback_calls = []

        def on_retry(attempt, delay, error):
            callback_calls.append((attempt, delay, error))

        config = RateLimitConfig(max_retries=3, base_delay=0.01, jitter=False)

        await with_rate_limit_retry(mock_func, config=config, on_retry=on_retry)

        assert len(callback_calls) == 1
        assert callback_calls[0][0] == 0  # First attempt (0-indexed)


class TestWithRateLimitRetryOrFallback:
    """Tests for the fallback variant."""

    @pytest.mark.asyncio
    async def test_returns_result_on_success(self):
        """Test normal result returned on success."""
        mock_func = AsyncMock(return_value="success")

        result = await with_rate_limit_retry_or_fallback(mock_func, fallback="fallback_value")

        assert result == "success"

    @pytest.mark.asyncio
    async def test_returns_fallback_on_exhaustion(self):
        """Test fallback returned when rate limit exhausted."""

        class RateLimitError(Exception):
            pass

        mock_func = AsyncMock(side_effect=RateLimitError("always fails"))
        config = RateLimitConfig(max_retries=2, base_delay=0.01)

        result = await with_rate_limit_retry_or_fallback(
            mock_func, fallback="fallback_value", config=config
        )

        assert result == "fallback_value"

    @pytest.mark.asyncio
    async def test_returns_fallback_on_other_error(self):
        """Test fallback returned on non-rate-limit errors."""
        mock_func = AsyncMock(side_effect=ValueError("bad input"))

        result = await with_rate_limit_retry_or_fallback(mock_func, fallback="fallback_value")

        assert result == "fallback_value"

    @pytest.mark.asyncio
    async def test_fallback_logging_disabled(self):
        """Test that logging can be disabled."""
        mock_func = AsyncMock(side_effect=ValueError("error"))

        with patch("packages.utils.rate_limiter.logger") as mock_logger:
            await with_rate_limit_retry_or_fallback(mock_func, fallback="fb", log_fallback=False)

            mock_logger.warning.assert_not_called()
