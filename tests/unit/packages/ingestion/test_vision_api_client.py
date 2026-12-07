"""
Unit tests for VisionAPIClient class.

Tests cover API calls to Gemini and OpenAI vision services with proper mocking.
"""

import logging
import os
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from packages.ingestion.readers.exceptions import RateLimitExhaustedError
from packages.ingestion.readers.vision_api_client import VisionAPIClient

logger = logging.getLogger(__name__)


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def vision_api_client():
    """Create VisionAPIClient instance for testing."""
    return VisionAPIClient()


@pytest.fixture
def mock_settings():
    """Create mock settings that can be modified."""

    @dataclass
    class MockImageSettings:
        gemini_api_key: str = ""
        gemini_model: str = "gemini-2.0-flash"
        description_retry_delay: float = 10.0
        description_max_retries: int = 3
        description_timeout: int = 60
        description_delay_ms: int = 2000
        description_concurrency: int = 1

    return MockImageSettings()


@pytest.fixture
def vision_api_client_with_mock_settings(mock_settings):
    """Create VisionAPIClient with mock settings."""
    client = VisionAPIClient()
    client.image_settings = mock_settings
    return client


# ============================================================================
# VisionAPIClient Tests
# ============================================================================


@pytest.mark.unit
class TestVisionAPIClient:
    """Unit tests for VisionAPIClient class."""

    def test_vision_api_client_initialization(self, vision_api_client):
        """Test that VisionAPIClient initializes correctly."""
        assert hasattr(vision_api_client, "image_settings")
        assert hasattr(vision_api_client, "IMAGE_DESCRIPTION_PROMPT")
        assert "IMAGE DESCRIPTION" in vision_api_client.IMAGE_DESCRIPTION_PROMPT
        assert "language of the document" in vision_api_client.IMAGE_DESCRIPTION_PROMPT

    @pytest.mark.asyncio
    async def test_call_gemini_vision_no_api_key(self, vision_api_client_with_mock_settings):
        """Test Gemini API call when no API key is configured."""
        # Set no API key
        vision_api_client_with_mock_settings.image_settings.gemini_api_key = ""

        result = await vision_api_client_with_mock_settings.call_gemini_vision(
            "base64_image_data", "prompt", 30
        )

        assert result is None

    @pytest.mark.asyncio
    async def test_call_gemini_vision_success(self, vision_api_client_with_mock_settings):
        """Test successful Gemini API call."""
        # Set API key
        vision_api_client_with_mock_settings.image_settings.gemini_api_key = "test-key"
        vision_api_client_with_mock_settings.image_settings.gemini_model = "gemini-2.0-flash"
        vision_api_client_with_mock_settings.image_settings.description_retry_delay = 10
        vision_api_client_with_mock_settings.image_settings.description_max_retries = 3

        # Mock response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Image description"}}]
        }

        # Mock httpx client
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = AsyncMock(return_value=mock_response)

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await vision_api_client_with_mock_settings.call_gemini_vision(
                "base64_image_data", "prompt", 30
            )

        assert result == "Image description"

    @pytest.mark.asyncio
    async def test_call_gemini_vision_rate_limit(self, vision_api_client_with_mock_settings):
        """Test Gemini API call with rate limit handling."""
        # Set API key
        vision_api_client_with_mock_settings.image_settings.gemini_api_key = "test-key"
        vision_api_client_with_mock_settings.image_settings.gemini_model = "gemini-2.0-flash"
        vision_api_client_with_mock_settings.image_settings.description_retry_delay = (
            0.01  # Fast for testing
        )
        vision_api_client_with_mock_settings.image_settings.description_max_retries = 2

        # Mock rate limit then success
        mock_response_rate_limit = MagicMock()
        mock_response_rate_limit.status_code = 429

        mock_response_success = MagicMock()
        mock_response_success.status_code = 200
        mock_response_success.json.return_value = {
            "choices": [{"message": {"content": "Success after retry"}}]
        }

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = AsyncMock(side_effect=[mock_response_rate_limit, mock_response_success])

        with patch("httpx.AsyncClient", return_value=mock_client):
            with patch("asyncio.sleep", new_callable=AsyncMock):  # Skip actual sleep
                result = await vision_api_client_with_mock_settings.call_gemini_vision(
                    "base64_image_data", "prompt", 30
                )

        assert result == "Success after retry"
        assert mock_client.post.call_count == 2  # Called twice (retry)

    @pytest.mark.asyncio
    async def test_call_gemini_vision_all_retries_exhausted(
        self, vision_api_client_with_mock_settings
    ):
        """Test Gemini API call when all retries are exhausted."""
        # Set API key
        vision_api_client_with_mock_settings.image_settings.gemini_api_key = "test-key"
        vision_api_client_with_mock_settings.image_settings.gemini_model = "gemini-2.0-flash"
        vision_api_client_with_mock_settings.image_settings.description_retry_delay = 0.01
        vision_api_client_with_mock_settings.image_settings.description_max_retries = 2

        # Always return rate limit
        mock_response_rate_limit = MagicMock()
        mock_response_rate_limit.status_code = 429

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.post = AsyncMock(return_value=mock_response_rate_limit)

        with patch("httpx.AsyncClient", return_value=mock_client):
            with patch("asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(RateLimitExhaustedError):
                    await vision_api_client_with_mock_settings.call_gemini_vision(
                        "base64_image_data", "prompt", 30
                    )

        assert mock_client.post.call_count == 2  # Called max_retries times

    @pytest.mark.asyncio
    async def test_call_openai_vision_no_api_key(self, vision_api_client):
        """Test OpenAI API call when no API key is configured."""
        # Ensure no API key
        with patch.dict(os.environ, {}, clear=True):
            result = await vision_api_client.call_openai_vision("base64_image_data", "prompt", 30)

        assert result is None

    @pytest.mark.asyncio
    async def test_call_openai_vision_success(self, vision_api_client_with_mock_settings):
        """Test successful OpenAI API call."""
        # Mock API key in environment
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-openai-key"}):
            # Mock settings
            vision_api_client_with_mock_settings.image_settings.description_retry_delay = 10
            vision_api_client_with_mock_settings.image_settings.description_max_retries = 3

            # Mock response
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "choices": [{"message": {"content": "OpenAI description"}}]
            }

            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.post = AsyncMock(return_value=mock_response)

            with patch("httpx.AsyncClient", return_value=mock_client):
                result = await vision_api_client_with_mock_settings.call_openai_vision(
                    "base64_image_data", "prompt", 30
                )

            assert result == "OpenAI description"

    @pytest.mark.asyncio
    async def test_call_openai_vision_rate_limit(self, vision_api_client_with_mock_settings):
        """Test OpenAI API call with rate limit handling."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-openai-key"}):
            vision_api_client_with_mock_settings.image_settings.description_retry_delay = 0.01
            vision_api_client_with_mock_settings.image_settings.description_max_retries = 2

            # Mock rate limit then success
            mock_response_rate_limit = MagicMock()
            mock_response_rate_limit.status_code = 429

            mock_response_success = MagicMock()
            mock_response_success.status_code = 200
            mock_response_success.json.return_value = {
                "choices": [{"message": {"content": "OpenAI success"}}]
            }

            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.post = AsyncMock(
                side_effect=[mock_response_rate_limit, mock_response_success]
            )

            with patch("httpx.AsyncClient", return_value=mock_client):
                with patch("asyncio.sleep", new_callable=AsyncMock):
                    result = await vision_api_client_with_mock_settings.call_openai_vision(
                        "base64_image_data", "prompt", 30
                    )

            assert result == "OpenAI success"
            assert mock_client.post.call_count == 2

    @pytest.mark.asyncio
    async def test_call_vision_api_routes_to_gemini(self, vision_api_client):
        """Test that call_vision_api routes to Gemini correctly."""
        # Create mock picture item
        item = MagicMock()
        item.image = MagicMock()
        item.image.pil_image = MagicMock()

        # Mock the vision methods
        vision_api_client.call_gemini_vision = AsyncMock(return_value="Gemini result")
        vision_api_client.call_openai_vision = AsyncMock()

        with patch(
            "packages.ingestion.readers.vision_api_client.BytesIO",
            return_value=MagicMock(getvalue=lambda: b"img"),
        ):
            result = await vision_api_client.call_vision_api(item, "gemini", 30)

        assert result == "Gemini result"
        vision_api_client.call_gemini_vision.assert_called_once()
        vision_api_client.call_openai_vision.assert_not_called()

    @pytest.mark.asyncio
    async def test_call_vision_api_routes_to_openai(self, vision_api_client):
        """Test that call_vision_api routes to OpenAI correctly."""
        # Create mock picture item
        item = MagicMock()
        item.image = MagicMock()
        item.image.pil_image = MagicMock()

        # Mock the vision methods
        vision_api_client.call_gemini_vision = AsyncMock()
        vision_api_client.call_openai_vision = AsyncMock(return_value="OpenAI result")

        with patch(
            "packages.ingestion.readers.vision_api_client.BytesIO",
            return_value=MagicMock(getvalue=lambda: b"img"),
        ):
            result = await vision_api_client.call_vision_api(item, "openai", 30)

        assert result == "OpenAI result"
        vision_api_client.call_openai_vision.assert_called_once()
        vision_api_client.call_gemini_vision.assert_not_called()

    @pytest.mark.asyncio
    async def test_call_vision_api_no_image_data(self, vision_api_client):
        """Test call_vision_api with missing image data."""
        item = MagicMock()
        item.image = None

        result = await vision_api_client.call_vision_api(item, "gemini", 30)

        assert result is None

    @pytest.mark.asyncio
    async def test_call_vision_api_from_uri(self, vision_api_client):
        """Test call_vision_api extracting image from URI."""
        # Create mock picture item with URI instead of pil_image
        item = MagicMock()
        item.image = MagicMock()
        item.image.pil_image = None
        item.image.uri = "data:image/jpeg;base64,/9j/4AAQ"

        # Mock PIL Image
        mock_pil_image = MagicMock()

        vision_api_client.call_gemini_vision = AsyncMock(return_value="URI result")

        with patch(
            "packages.ingestion.readers.vision_api_client.BytesIO",
            return_value=MagicMock(getvalue=lambda: b"img"),
        ):
            with patch("PIL.Image.open", return_value=mock_pil_image):
                result = await vision_api_client.call_vision_api(item, "gemini", 30)

        assert result == "URI result"

    @pytest.mark.asyncio
    async def test_call_vision_api_invalid_backend(self, vision_api_client):
        """Test call_vision_api with invalid backend."""
        item = MagicMock()
        item.image = MagicMock()
        item.image.pil_image = MagicMock()

        with patch(
            "packages.ingestion.readers.vision_api_client.BytesIO",
            return_value=MagicMock(getvalue=lambda: b"img"),
        ):
            result = await vision_api_client.call_vision_api(item, "invalid_backend", 30)

        assert result is None

    def test_image_description_prompt_content(self, vision_api_client):
        """Test that the image description prompt contains expected content."""
        prompt = vision_api_client.IMAGE_DESCRIPTION_PROMPT

        # Check for key elements in the English prompt
        assert "AI-GENERATED IMAGE DESCRIPTION" in prompt
        assert "CAREFUL" in prompt
        assert "Do NOT invent" in prompt
        assert "[uncertain:" in prompt
        assert "language of the document" in prompt
        assert "français" not in prompt.lower()
        assert "chart" in prompt.lower() or "diagram" in prompt.lower()


def test_ingestion_rate_limit_error_is_caught_as_the_utils_one():
    from packages.utils import RateLimitExhausted as UtilsError

    assert issubclass(RateLimitExhaustedError, UtilsError)
    with pytest.raises(UtilsError):
        raise RateLimitExhaustedError("exhausted")
