"""Provider configuration for OpenAI-compatible APIs (embeddings and LLMs)."""

from typing import Optional

import openai

from packages.config import settings


def get_llm_client(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> openai.AsyncOpenAI:
    """Get OpenAI-compatible client for LLM operations.

    Supports custom base URLs and API keys for alternative providers
    like OpenRouter (for Qwen, Llama, etc.).

    Args:
        base_url: Custom API base URL (e.g., https://openrouter.ai/api/v1)
        api_key: Custom API key (falls back to OPENAI_API_KEY)

    Returns:
        AsyncOpenAI client configured for the specified provider
    """
    # Determine API key to use
    effective_api_key = api_key or settings.llm.api_key
    effective_base_url = base_url or settings.llm.base_url

    if not effective_api_key and not effective_base_url:
        raise ValueError("API key required for LLM client. Set OPENAI_API_KEY in your .env file.")

    kwargs = {"api_key": effective_api_key or "not-needed"}
    if effective_base_url:
        kwargs["base_url"] = effective_base_url

    return openai.AsyncOpenAI(**kwargs)


def get_contextual_retrieval_client() -> openai.AsyncOpenAI:
    """Get client for contextual retrieval (context generation).

    Uses CONTEXTUAL_RETRIEVAL_BASE_URL and CONTEXTUAL_RETRIEVAL_API_KEY
    if configured, enabling cost optimization with cheaper models.

    Example .env for Qwen via OpenRouter:
        CONTEXTUAL_RETRIEVAL_MODEL=qwen/qwen-2.5-7b-instruct
        CONTEXTUAL_RETRIEVAL_BASE_URL=https://openrouter.ai/api/v1
        CONTEXTUAL_RETRIEVAL_API_KEY=your-openrouter-key
    """
    return get_llm_client(
        base_url=settings.contextual_retrieval.base_url,
        api_key=settings.contextual_retrieval.api_key,
    )


def get_query_expansion_client() -> openai.AsyncOpenAI:
    """Get client for query expansion.

    Uses QUERY_EXPANSION_BASE_URL and QUERY_EXPANSION_API_KEY
    if configured, enabling cost optimization with cheaper models.

    Example .env for Qwen via OpenRouter:
        QUERY_EXPANSION_MODEL=qwen/qwen-2.5-7b-instruct
        QUERY_EXPANSION_BASE_URL=https://openrouter.ai/api/v1
        QUERY_EXPANSION_API_KEY=your-openrouter-key
    """
    return get_llm_client(
        base_url=settings.search.query_expansion_base_url,
        api_key=settings.search.query_expansion_api_key,
    )


def get_embedding_client() -> openai.AsyncOpenAI:
    """Get OpenAI-compatible client for embeddings.

    Validates API key format and provides clear error messages for common issues.

    Raises:
        ValueError: If API key is missing, invalid, or malformed
    """
    api_key = (
        settings.embedding.api_key
        if hasattr(settings.embedding, "api_key")
        else settings.llm.api_key
    )
    base_url = settings.embedding.base_url if hasattr(settings.embedding, "base_url") else None

    # Validate API key is present (unless using custom base_url without auth)
    if not api_key and not base_url:
        raise ValueError(
            "OPENAI_API_KEY environment variable is required. "
            "Please set it in your .env file with a valid OpenAI API key "
            "from https://platform.openai.com/api-keys"
        )

    # Validate API key format if provided
    if api_key:
        # Strip and check for common issues
        api_key_stripped = api_key.strip()

        # Detect malformed keys (comments, placeholders, etc.)
        if (
            not api_key_stripped
            or api_key_stripped.startswith("#")
            or "your-api-key" in api_key_stripped.lower()
            or "sk-your" in api_key_stripped.lower()
            or "sk-or-your" in api_key_stripped.lower()
        ):
            raise ValueError(
                "Invalid OPENAI_API_KEY detected. "
                "Please set a valid OpenAI API key in your .env file. "
                "Keys should start with 'sk-' followed by your actual key. "
                "Check for inline comments in your .env file - they should be on separate lines."
            )

        api_key = api_key_stripped

    kwargs = {"api_key": api_key or "not-needed"}
    if base_url:
        kwargs["base_url"] = base_url

    return openai.AsyncOpenAI(**kwargs)


def get_embedding_model() -> str:
    """Get embedding model name from settings."""
    return settings.embedding.model
