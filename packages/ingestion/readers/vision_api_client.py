"""
Vision API client module for document ingestion.

Handles API calls to vision services for image description.
Supports Gemini and OpenAI APIs with rate limiting and retries.
"""

import asyncio
import base64
import logging
import os
from io import BytesIO
from typing import Any, Optional

import httpx

from packages.config import settings
from packages.ingestion.readers.exceptions import RateLimitExhaustedError

logger = logging.getLogger(__name__)


class VisionAPIClient:
    """
    Handles API calls to vision services for image description.

    Responsibilities:
    - Call Gemini and OpenAI vision APIs
    - Handle rate limiting and retries
    - Manage API authentication and configuration
    - Enforce concurrency limits to prevent rate limit violations
    """

    def __init__(self, max_concurrent: int = 5):
        """Initialize VisionAPIClient with settings from configuration.

        Args:
            max_concurrent: Maximum concurrent API calls (default 5)
        """
        self.image_settings = settings.image_processing
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self.IMAGE_DESCRIPTION_PROMPT = (
            "[AI-GENERATED IMAGE DESCRIPTION - TO BE VERIFIED]\n\n"
            "Analyze this image for a knowledge base. Be CAREFUL with numbers and text:\n"
            "- If text or numbers are blurry, write: '[uncertain: maybe X or Y]'\n"
            "- If you are not sure, say so explicitly\n"
            "- Do NOT invent values\n\n"
            "Include:\n"
            "1. Type of visual (chart, diagram, table, organization chart, etc.)\n"
            "2. Clearly legible text and numbers (mark the uncertain ones)\n"
            "3. Overall structure and relationships shown\n"
            "4. Main message or purpose of the visual\n\n"
            "ALWAYS answer in the language of the document."
        )

    async def call_gemini_vision(
        self, image_base64: str, prompt: str, timeout: int
    ) -> Optional[str]:
        """Call Gemini Vision API with exponential backoff for rate limits."""
        api_key = self.image_settings.gemini_api_key
        if not api_key:
            logger.warning("Gemini API key not configured, skipping image description")
            return None

        model = self.image_settings.gemini_model
        base_delay = self.image_settings.description_retry_delay
        max_retries = self.image_settings.description_max_retries

        url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "max_tokens": 500,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                        },
                    ],
                }
            ],
        }

        async with self._semaphore:
            async with httpx.AsyncClient(timeout=timeout) as client:
                for attempt in range(max_retries):
                    response = await client.post(url, headers=headers, json=payload)
                    if response.status_code == 429:
                        # Exponential backoff: 10s, 20s, 40s (with base_delay=10)
                        wait_time = base_delay * (2**attempt)
                        logger.warning(
                            f"Rate limit hit, waiting {wait_time:.0f}s "
                            f"(attempt {attempt + 1}/{max_retries})"
                        )
                        await asyncio.sleep(wait_time)
                        continue

                    response.raise_for_status()
                    data = response.json()
                    return data["choices"][0]["message"]["content"]

                # All retries exhausted - raise exception to trigger immediate fallback
                raise RateLimitExhaustedError(
                    f"Gemini rate limit exhausted after {max_retries} attempts"
                )

    async def call_openai_vision(
        self, image_base64: str, prompt: str, timeout: int
    ) -> Optional[str]:
        """Call OpenAI Vision API with exponential backoff for rate limits."""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.warning("OpenAI API key not configured, skipping image description")
            return None

        base_delay = self.image_settings.description_retry_delay
        max_retries = self.image_settings.description_max_retries

        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": "gpt-5.4-mini",
            "max_completion_tokens": 500,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                        },
                    ],
                }
            ],
        }

        async with self._semaphore:
            async with httpx.AsyncClient(timeout=timeout) as client:
                for attempt in range(max_retries):
                    response = await client.post(url, headers=headers, json=payload)
                    if response.status_code == 429:
                        # Exponential backoff: 10s, 20s, 40s (with base_delay=10)
                        wait_time = base_delay * (2**attempt)
                        logger.warning(
                            f"Rate limit hit, waiting {wait_time:.0f}s "
                            f"(attempt {attempt + 1}/{max_retries})"
                        )
                        await asyncio.sleep(wait_time)
                        continue

                    response.raise_for_status()
                    data = response.json()
                    return data["choices"][0]["message"]["content"]

                # All retries exhausted
                raise RateLimitExhaustedError(
                    f"OpenAI rate limit exhausted after {max_retries} attempts"
                )

    async def call_vision_api(self, item: Any, backend: str, timeout: int) -> Optional[str]:
        """
        Call vision API to describe a single image.

        Args:
            item: PictureItem with image data
            backend: "gemini" or "openai"
            timeout: Request timeout in seconds

        Returns:
            Description string or None if failed
        """
        # Get image data as base64
        if not hasattr(item, "image") or item.image is None:
            return None

        # Get PIL image from Docling's ImageRef
        pil_image = getattr(item.image, "pil_image", None)
        if pil_image is None and getattr(item.image, "uri", None):
            # Try to load from URI (base64 data URI)
            uri = item.image.uri
            if uri.startswith("data:image"):
                # Extract base64 from data URI
                try:
                    header, data = uri.split(",", 1)
                    image_bytes = base64.b64decode(data)
                    from PIL import Image

                    pil_image = Image.open(BytesIO(image_bytes))
                except Exception:
                    pass

        if pil_image is None:
            return None

        # Convert to base64 JPEG
        buffer = BytesIO()
        pil_image.save(buffer, format="JPEG", quality=85)
        image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        # Call API based on backend
        if backend == "gemini":
            return await self.call_gemini_vision(
                image_base64, self.IMAGE_DESCRIPTION_PROMPT, timeout
            )
        elif backend == "openai":
            return await self.call_openai_vision(
                image_base64, self.IMAGE_DESCRIPTION_PROMPT, timeout
            )
        return None
