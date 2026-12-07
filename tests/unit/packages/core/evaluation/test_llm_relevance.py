"""Unit tests for LLM relevance scoring module.

Tests the LLMRelevanceScorer which provides independent relevance
assessment using an LLM to avoid circular evaluation bias.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from packages.core.evaluation.llm_relevance import (
    ChunkRelevanceScore,
    LLMRelevanceScorer,
    create_llm_relevance_scorer,
)


class TestChunkRelevanceScore:
    """Tests for ChunkRelevanceScore dataclass."""

    def test_is_relevant_above_threshold(self):
        """Score >= 0.5 should be considered relevant."""
        score = ChunkRelevanceScore(chunk_id="chunk1", score=0.7)
        assert score.is_relevant is True

    def test_is_relevant_at_threshold(self):
        """Score == 0.5 should be considered relevant."""
        score = ChunkRelevanceScore(chunk_id="chunk1", score=0.5)
        assert score.is_relevant is True

    def test_is_not_relevant_below_threshold(self):
        """Score < 0.5 should not be considered relevant."""
        score = ChunkRelevanceScore(chunk_id="chunk1", score=0.4)
        assert score.is_relevant is False

    def test_to_dict(self):
        """to_dict should return proper format."""
        score = ChunkRelevanceScore(
            chunk_id="chunk1",
            score=0.75,
            reasoning="Contains key information",
        )
        result = score.to_dict()

        assert result["chunk_id"] == "chunk1"
        assert result["score"] == 0.75
        assert result["is_relevant"] is True
        assert result["reasoning"] == "Contains key information"

    def test_to_dict_without_reasoning(self):
        """to_dict should work without reasoning."""
        score = ChunkRelevanceScore(chunk_id="chunk1", score=0.3)
        result = score.to_dict()

        assert result["chunk_id"] == "chunk1"
        assert result["score"] == 0.3
        assert result["is_relevant"] is False
        assert "reasoning" not in result


class TestLLMRelevanceScorer:
    """Tests for LLMRelevanceScorer."""

    def test_initialization_defaults(self):
        """Should initialize with default values."""
        scorer = LLMRelevanceScorer()

        assert scorer.model == "gpt-5.4-mini"
        assert scorer.include_reasoning is False
        assert scorer.relevance_threshold == 0.5

    def test_initialization_custom(self):
        """Should accept custom configuration."""
        scorer = LLMRelevanceScorer(
            model="gpt-4o",
            include_reasoning=True,
            relevance_threshold=0.6,
        )

        assert scorer.model == "gpt-4o"
        assert scorer.include_reasoning is True
        assert scorer.relevance_threshold == 0.6

    def test_extract_score_decimal(self):
        """Should extract decimal score from text."""
        scorer = LLMRelevanceScorer()

        assert scorer._extract_score("0.75") == 0.75
        assert scorer._extract_score("0.5") == 0.5
        assert scorer._extract_score("1.0") == 1.0

    def test_extract_score_with_text(self):
        """Should extract score from text with surrounding content."""
        scorer = LLMRelevanceScorer()

        assert scorer._extract_score("The score is 0.8") == 0.8
        assert scorer._extract_score("Score: 0.65 (relevant)") == 0.65

    def test_extract_score_percentage(self):
        """Should convert percentage format to decimal."""
        scorer = LLMRelevanceScorer()

        assert scorer._extract_score("70") == 0.7
        assert scorer._extract_score("85%") == 0.85

    def test_extract_score_invalid(self):
        """Should return 0.0 for invalid input."""
        scorer = LLMRelevanceScorer()

        assert scorer._extract_score("not a number") == 0.0
        assert scorer._extract_score("") == 0.0

    @pytest.mark.asyncio
    async def test_score_chunk_with_mock(self):
        """Should score chunk using LLM."""
        scorer = LLMRelevanceScorer()

        # Mock the OpenAI client
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "0.8"
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        # Set the internal client directly
        scorer._client = mock_client

        result = await scorer.score_chunk(
            query="What is authentication?",
            chunk_content="Authentication is the process of verifying identity...",
            chunk_id="chunk123",
        )

        assert isinstance(result, ChunkRelevanceScore)
        assert result.chunk_id == "chunk123"
        assert result.score == 0.8
        assert result.is_relevant is True

    @pytest.mark.asyncio
    async def test_score_chunk_with_json_response(self):
        """Should parse JSON response with reasoning."""
        scorer = LLMRelevanceScorer(include_reasoning=True)

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = '{"score": 0.9, "reasoning": "Highly relevant"}'
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        scorer._client = mock_client

        result = await scorer.score_chunk(
            query="What is X?",
            chunk_content="X is...",
            chunk_id="chunk1",
        )

        assert result.score == 0.9
        assert result.reasoning == "Highly relevant"

    @pytest.mark.asyncio
    async def test_score_chunk_caching(self):
        """Should cache repeated queries."""
        scorer = LLMRelevanceScorer()

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "0.7"
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        scorer._client = mock_client

        # First call
        result1 = await scorer.score_chunk("query", "content", "chunk1")

        # Second call with same query+content should use cache
        result2 = await scorer.score_chunk("query", "content", "chunk2")

        # Only one API call should have been made
        assert mock_client.chat.completions.create.call_count == 1
        assert result1.score == result2.score

    @pytest.mark.asyncio
    async def test_score_chunk_truncation(self):
        """Should truncate long chunks."""
        scorer = LLMRelevanceScorer()

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "0.5"
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        scorer._client = mock_client

        long_content = "x" * 3000
        await scorer.score_chunk("query", long_content, "chunk1", max_chunk_chars=2000)

        # Verify the content was truncated
        call_args = mock_client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        assert "[...]" in messages[0]["content"]

    @pytest.mark.asyncio
    async def test_score_chunk_clamps_score(self):
        """Should clamp score to [0, 1] range."""
        scorer = LLMRelevanceScorer()

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[
            0
        ].message.content = "150"  # > 1 (will be normalized to 1.5, then clamped)
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        scorer._client = mock_client

        result = await scorer.score_chunk("query", "content", "chunk1")
        assert result.score <= 1.0

    @pytest.mark.asyncio
    async def test_score_chunks_batch(self):
        """Should score multiple chunks in batch."""
        scorer = LLMRelevanceScorer()

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "0.6"
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        scorer._client = mock_client

        chunks = [
            {"chunk_id": "1", "content": "Content 1"},
            {"chunk_id": "2", "content": "Content 2"},
            {"chunk_id": "3", "content": "Content 3"},
        ]

        results = await scorer.score_chunks_batch("query", chunks, concurrency=2)

        assert len(results) == 3
        assert all(isinstance(r, ChunkRelevanceScore) for r in results)
        assert [r.chunk_id for r in results] == ["1", "2", "3"]

    @pytest.mark.asyncio
    async def test_get_relevant_chunk_ids(self):
        """Should return only IDs of relevant chunks."""
        scorer = LLMRelevanceScorer(relevance_threshold=0.5)

        # Different scores for different chunks
        mock_responses = [
            MagicMock(choices=[MagicMock(message=MagicMock(content="0.8"))]),
            MagicMock(choices=[MagicMock(message=MagicMock(content="0.3"))]),
            MagicMock(choices=[MagicMock(message=MagicMock(content="0.6"))]),
        ]

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=mock_responses)
        scorer._client = mock_client

        chunks = [
            {"chunk_id": "high", "content": "Very relevant"},
            {"chunk_id": "low", "content": "Not relevant"},
            {"chunk_id": "medium", "content": "Somewhat relevant"},
        ]

        relevant_ids = await scorer.get_relevant_chunk_ids("query", chunks)

        assert "high" in relevant_ids
        assert "low" not in relevant_ids
        assert "medium" in relevant_ids

    def test_clear_cache(self):
        """Should clear the scoring cache."""
        scorer = LLMRelevanceScorer()
        scorer._cache[("query", "content")] = 0.7

        scorer.clear_cache()

        assert len(scorer._cache) == 0


class TestFactoryFunction:
    """Tests for create_llm_relevance_scorer factory."""

    def test_create_with_defaults(self):
        """Should create scorer with default settings."""
        scorer = create_llm_relevance_scorer()

        assert isinstance(scorer, LLMRelevanceScorer)
        assert scorer.model == "gpt-5.4-mini"

    def test_create_with_custom_model(self):
        """Should create scorer with custom model."""
        scorer = create_llm_relevance_scorer(model="gpt-4o")

        assert scorer.model == "gpt-4o"

    def test_create_with_reasoning(self):
        """Should create scorer with reasoning enabled."""
        scorer = create_llm_relevance_scorer(include_reasoning=True)

        assert scorer.include_reasoning is True
