"""Tests for contextual chunker - validates document-level context generation.

The contextual chunker generates ONE context per document (not per chunk) to optimize
LLM calls. This reduces costs from ~$0.10-0.15/PDF to ~$0.01/PDF.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from packages.ingestion.contextual_chunker import (
    DEFAULT_DOCUMENT_CONTEXT_PROMPT,
    ContextualChunker,
    ContextualChunkerConfig,
)


class TestContextualChunkerConfig:
    """Configuration tests."""

    def test_default_config_values(self):
        """Default config loads with expected values."""
        config = ContextualChunkerConfig()

        assert config.enabled is True
        assert config.max_tokens == 150
        assert config.batch_size == 5
        assert config.temperature == 0.0
        assert config.max_retries == 3
        assert config.retry_delay == 1.0
        assert config.document_truncate_chars == 30000

    def test_custom_config_values(self):
        """Custom config values are applied."""
        config = ContextualChunkerConfig(
            enabled=False,
            max_tokens=200,
            batch_size=10,
            temperature=0.1,
        )

        assert config.enabled is False
        assert config.max_tokens == 200
        assert config.batch_size == 10
        assert config.temperature == 0.1

    def test_model_defaults_from_env(self):
        """Model defaults to env var or settings."""
        config = ContextualChunkerConfig()
        # Model should be set (either from env or default)
        assert config.model is not None


class TestContextualChunkerInit:
    """Initialization tests."""

    def test_default_init(self):
        """Default initialization works."""
        chunker = ContextualChunker()

        assert chunker.config is not None
        assert chunker.config.enabled is True
        assert chunker._client is None  # Lazy loaded

    def test_custom_config_init(self):
        """Custom config initialization works."""
        config = ContextualChunkerConfig(enabled=False, batch_size=3)
        chunker = ContextualChunker(config)

        assert chunker.config.enabled is False
        assert chunker.config.batch_size == 3


class TestPromptLoading:
    """Prompt template tests."""

    def test_document_prompt_template_has_placeholder(self):
        """Document prompt template contains required placeholder."""
        chunker = ContextualChunker()

        # Document-level prompt only needs document_content
        assert "{document_content}" in chunker._document_prompt_template

    def test_default_prompt_english(self):
        """Default prompt is in English and asks for the document's language."""
        assert "acronyms" in DEFAULT_DOCUMENT_CONTEXT_PROMPT
        assert "language of the document" in DEFAULT_DOCUMENT_CONTEXT_PROMPT


class TestDisabledBehavior:
    """Tests for disabled chunker behavior."""

    @pytest.mark.asyncio
    async def test_add_context_skips_when_disabled(self):
        """When disabled, chunks pass through unchanged."""
        config = ContextualChunkerConfig(enabled=False)
        chunker = ContextualChunker(config)

        # Create mock chunks
        mock_chunk1 = MagicMock()
        mock_chunk1.content = "test content 1"
        mock_chunk2 = MagicMock()
        mock_chunk2.content = "test content 2"
        chunks = [mock_chunk1, mock_chunk2]

        result = await chunker.add_context_to_chunks(chunks, "full document")

        # Should return same objects unchanged
        assert result == chunks

    @pytest.mark.asyncio
    async def test_generate_document_context_returns_empty_when_disabled(self):
        """When disabled, generate_document_context returns empty string."""
        config = ContextualChunkerConfig(enabled=False)
        chunker = ContextualChunker(config)

        result = await chunker.generate_document_context(
            document_content="full document",
        )

        assert result == ""

    @pytest.mark.asyncio
    async def test_empty_chunks_list(self):
        """Empty chunks list returns empty list."""
        chunker = ContextualChunker()

        result = await chunker.add_context_to_chunks([], "document")

        assert result == []


class TestDocumentLevelContext:
    """Tests for document-level context generation (ONE call per document)."""

    @pytest.mark.asyncio
    async def test_single_llm_call_for_all_chunks(self):
        """Only ONE LLM call is made for multiple chunks."""
        config = ContextualChunkerConfig(enabled=True)
        chunker = ContextualChunker(config)

        # Create 5 mock chunks
        chunks = []
        for i in range(5):
            mock_chunk = MagicMock()
            mock_chunk.content = f"test content {i}"
            mock_chunk.metadata = {}
            # Ensure is_image_description returns False
            type(mock_chunk).is_image_description = False
            chunks.append(mock_chunk)

        # Mock the client
        mock_client = AsyncMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "This is a document about testing."
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        with patch.object(chunker, "_client", mock_client):
            chunker._client = mock_client
            result = await chunker.add_context_to_chunks(chunks, "full document content")

        # Verify only ONE LLM call was made (not 5)
        assert mock_client.chat.completions.create.call_count == 1

        # Verify all chunks got the same context
        contexts = [c.context for c in result]
        assert all(ctx == contexts[0] for ctx in contexts)
        assert contexts[0] == "This is a document about testing."

    @pytest.mark.asyncio
    async def test_image_chunks_skipped(self):
        """Image description chunks are skipped during context enrichment."""
        config = ContextualChunkerConfig(enabled=True)
        chunker = ContextualChunker(config)

        # Create mix of text and image chunks
        text_chunk = MagicMock()
        text_chunk.content = "text content"
        text_chunk.metadata = {}
        text_chunk.is_image_description = False

        image_chunk = MagicMock()
        image_chunk.content = "image description content"
        image_chunk.metadata = {}
        image_chunk.is_image_description = True

        chunks = [text_chunk, image_chunk]

        # Mock the client
        mock_client = AsyncMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Document context here."
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        with patch.object(chunker, "_client", mock_client):
            chunker._client = mock_client
            result = await chunker.add_context_to_chunks(chunks, "full document")

        # Text chunk should have context
        assert result[0].context == "Document context here."
        assert "Document context here." in result[0].contextualized_content

        # Image chunk should have empty context
        assert result[1].context == ""
        assert result[1].contextualized_content == result[1].content

    @pytest.mark.asyncio
    async def test_contextualized_content_format(self):
        """Contextualized content is formatted as: context + newlines + content."""
        config = ContextualChunkerConfig(enabled=True)
        chunker = ContextualChunker(config)

        mock_chunk = MagicMock()
        mock_chunk.content = "Original chunk content"
        mock_chunk.metadata = {}
        mock_chunk.is_image_description = False
        chunks = [mock_chunk]

        mock_client = AsyncMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Document summary context"
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        with patch.object(chunker, "_client", mock_client):
            chunker._client = mock_client
            result = await chunker.add_context_to_chunks(chunks, "full document")

        expected = "Document summary context\n\nOriginal chunk content"
        assert result[0].contextualized_content == expected


class TestDocumentTruncation:
    """Document truncation tests."""

    @pytest.mark.asyncio
    async def test_long_document_truncated(self):
        """Long documents are truncated in prompt."""
        config = ContextualChunkerConfig(
            enabled=True,
            document_truncate_chars=100,
        )
        chunker = ContextualChunker(config)

        # Create a document longer than truncate limit
        long_doc = "x" * 200

        # Mock the client to capture the prompt
        mock_client = AsyncMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Generated context here"
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        with patch.object(chunker, "_client", mock_client):
            chunker._client = mock_client
            await chunker.generate_document_context(document_content=long_doc)

        # Verify smart truncation happened (beginning + middle + end)
        call_args = mock_client.chat.completions.create.call_args
        prompt_content = call_args[1]["messages"][0]["content"]
        # Should contain smart truncation markers (10k beginning + 10k middle + 10k end)
        assert "[... middle section ...]" in prompt_content
        assert "[... end section ...]" in prompt_content


class TestSmartTruncation:
    """Tests for get_representative_content smart truncation."""

    def test_short_document_unchanged(self):
        """Documents shorter than max_chars are returned unchanged."""
        from packages.ingestion.contextual_chunker import get_representative_content

        short_doc = "This is a short document."
        result = get_representative_content(short_doc, max_chars=1000)

        assert result == short_doc

    def test_exact_length_unchanged(self):
        """Documents exactly at max_chars are returned unchanged."""
        from packages.ingestion.contextual_chunker import get_representative_content

        doc = "x" * 100
        result = get_representative_content(doc, max_chars=100)

        assert result == doc

    def test_long_document_has_three_sections(self):
        """Long documents are split into beginning, middle, end."""
        from packages.ingestion.contextual_chunker import get_representative_content

        # Create distinct sections to verify sampling
        beginning = "B" * 100
        middle = "M" * 100
        end = "E" * 100
        long_doc = beginning + middle + end  # 300 chars total

        result = get_representative_content(long_doc, max_chars=90)  # 30 each

        # Verify all three sections are represented
        assert "B" in result  # Beginning content
        assert "M" in result  # Middle content
        assert "E" in result  # End content
        # Verify markers are present
        assert "[... middle section ...]" in result
        assert "[... end section ...]" in result

    def test_smart_truncation_preserves_proportions(self):
        """Each section gets roughly 1/3 of max_chars."""
        from packages.ingestion.contextual_chunker import get_representative_content

        long_doc = "x" * 9000
        result = get_representative_content(long_doc, max_chars=300)

        # Remove markers to count actual content
        content_only = result.replace("[... middle section ...]", "").replace(
            "[... end section ...]", ""
        )
        # Each third should be ~100 chars, total ~300 + markers
        x_count = content_only.count("x")
        assert x_count == 300  # 100 + 100 + 100


class TestClientLazyLoading:
    """Lazy loading of OpenAI client tests."""

    def test_client_not_created_until_needed(self):
        """Client is not created during init."""
        chunker = ContextualChunker()

        assert chunker._client is None

    def test_client_property_exists(self):
        """Client property accessor exists."""
        chunker = ContextualChunker()

        # Just verify the property is accessible (don't call it to avoid API key issues)
        assert hasattr(chunker, "client")


class TestMetadataUpdates:
    """Tests for chunk metadata updates."""

    @pytest.mark.asyncio
    async def test_metadata_updated_with_context_info(self):
        """Chunk metadata is updated with context information."""
        config = ContextualChunkerConfig(enabled=True)
        chunker = ContextualChunker(config)

        mock_chunk = MagicMock()
        mock_chunk.content = "chunk content"
        mock_chunk.metadata = {}
        mock_chunk.is_image_description = False
        chunks = [mock_chunk]

        # Context must be >= 20 chars to pass validation
        context_text = "This is a generated document context for testing purposes."
        mock_client = AsyncMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = context_text
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        with patch.object(chunker, "_client", mock_client):
            chunker._client = mock_client
            result = await chunker.add_context_to_chunks(chunks, "document")

        # Check metadata was updated
        assert result[0].metadata["has_context"] is True
        assert result[0].metadata["context_length"] == len(context_text)
        assert result[0].metadata["context_type"] == "document-level"

    @pytest.mark.asyncio
    async def test_failed_context_sets_none_metadata(self):
        """When context generation fails, metadata reflects no context."""
        config = ContextualChunkerConfig(enabled=True, max_retries=1)
        chunker = ContextualChunker(config)

        mock_chunk = MagicMock()
        mock_chunk.content = "chunk content"
        mock_chunk.metadata = {}
        mock_chunk.is_image_description = False
        chunks = [mock_chunk]

        # Mock client to fail
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=Exception("API Error"))

        with patch.object(chunker, "_client", mock_client):
            chunker._client = mock_client
            result = await chunker.add_context_to_chunks(chunks, "document")

        # Context should be empty on failure
        assert result[0].context == ""
        assert result[0].contextualized_content == result[0].content


class TestProgressCallback:
    """Tests for progress callback functionality."""

    @pytest.mark.asyncio
    async def test_progress_callback_called(self):
        """Progress callback is called during processing."""
        config = ContextualChunkerConfig(enabled=True)
        chunker = ContextualChunker(config)

        chunks = []
        for i in range(3):
            mock_chunk = MagicMock()
            mock_chunk.content = f"content {i}"
            mock_chunk.metadata = {}
            mock_chunk.is_image_description = False
            chunks.append(mock_chunk)

        # Context must be >= 20 chars to pass validation
        context_text = "This is a generated document context for testing purposes."
        mock_client = AsyncMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = context_text
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        callback_calls = []

        def progress_callback(current, total, stage):
            callback_calls.append((current, total, stage))

        with patch.object(chunker, "_client", mock_client):
            chunker._client = mock_client
            await chunker.add_context_to_chunks(
                chunks, "document", progress_callback=progress_callback
            )

        # Should have at least start and end callbacks
        assert len(callback_calls) >= 2
        # First call should be generating context stage
        assert callback_calls[0][2] == "generating document context"
