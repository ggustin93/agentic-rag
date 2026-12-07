"""Tests for cross-encoder reranker module."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from packages.core.reranker import (
    BGEReranker,
    CohereReranker,
    HybridReranker,
    JinaReranker,
    RerankerConfig,
    clear_reranker_cache,
    rerank_results,
)


@pytest.fixture
def sample_documents():
    """Sample documents for testing."""
    return [
        {"content": "Machine learning is a subset of AI", "similarity": 0.8},
        {"content": "The weather today is sunny and warm", "similarity": 0.7},
        {"content": "Deep learning uses neural networks", "similarity": 0.75},
        {"content": "Python is a programming language", "similarity": 0.6},
    ]


@pytest.fixture
def reranker_config():
    """Default reranker configuration for tests."""
    return RerankerConfig(
        enabled=True,
        model="BAAI/bge-reranker-v2-m3",
        top_k=3,
        batch_size=32,
        fallback_enabled=True,
    )


class TestRerankerConfig:
    """Tests for RerankerConfig dataclass."""

    def test_default_values(self):
        """Config has sensible defaults."""
        config = RerankerConfig()
        assert config.enabled is False
        assert config.model == ""  # empty = default model of the chosen backend
        assert config.top_k == 10
        assert config.batch_size == 32
        assert config.fallback_enabled is True
        assert config.device == "auto"
        assert config.threshold == 0.0  # No filtering by default (backward compatible)

    def test_config_is_frozen(self):
        """Config is immutable."""
        config = RerankerConfig()
        with pytest.raises(Exception):  # FrozenInstanceError
            config.enabled = True


class TestBGEReranker:
    """Tests for BGE cross-encoder reranker."""

    @pytest.mark.asyncio
    async def test_rerank_empty_documents(self, reranker_config):
        """Handles empty document list gracefully."""
        reranker = BGEReranker(reranker_config)
        result = await reranker.rerank("test query", [], top_k=3)
        assert result == []

    @pytest.mark.asyncio
    async def test_rerank_with_mocked_model(self, reranker_config, sample_documents):
        """Reranker scores and sorts documents correctly with mocked model."""
        reranker = BGEReranker(reranker_config)

        # Mock the transformers model
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {"input_ids": MagicMock(), "attention_mask": MagicMock()}

        mock_model = MagicMock()
        mock_output = MagicMock()
        # Return scores that put ML doc first, deep learning second
        import torch

        mock_output.logits = torch.tensor([[0.9], [0.1], [0.8], [0.3]])
        mock_model.return_value = mock_output
        mock_model.to = MagicMock(return_value=mock_model)
        mock_model.eval = MagicMock()

        # Patch at transformers module level since import happens inside _lazy_init
        with (
            patch("transformers.AutoTokenizer") as mock_auto_tokenizer,
            patch("transformers.AutoModelForSequenceClassification") as mock_auto_model,
        ):
            mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer
            mock_auto_model.from_pretrained.return_value = mock_model

            result = await reranker.rerank("What is machine learning?", sample_documents, top_k=3)

        # Should return top 3 sorted by score
        assert len(result) == 3
        assert all("rerank_score" in doc for doc in result)
        # Scores should be normalized 0-1
        assert all(0 <= doc["rerank_score"] <= 1 for doc in result)
        # Should be sorted descending
        assert result[0]["rerank_score"] >= result[1]["rerank_score"]

    def test_normalize_scores_sigmoid(self, reranker_config):
        """Score normalization uses sigmoid for absolute probability scores."""
        reranker = BGEReranker(reranker_config)

        # Test empty list
        assert reranker._normalize_scores([]) == []

        # Test sigmoid behavior: 0 -> 0.5, positive -> >0.5, negative -> <0.5
        scores = [-2.0, 0.0, 2.0]
        normalized = reranker._normalize_scores(scores)

        # Sigmoid(-2) ≈ 0.12, Sigmoid(0) = 0.5, Sigmoid(2) ≈ 0.88
        assert normalized[0] < 0.2  # Negative logit -> low probability
        assert 0.49 < normalized[1] < 0.51  # Zero logit -> 0.5
        assert normalized[2] > 0.8  # Positive logit -> high probability

        # Order should be preserved
        assert normalized[0] < normalized[1] < normalized[2]

        # Test single value (sigmoid is well-defined for single values)
        normalized = reranker._normalize_scores([0.0])
        assert 0.49 < normalized[0] < 0.51  # Sigmoid(0) = 0.5

        # Test all same values (all get same sigmoid output)
        normalized = reranker._normalize_scores([1.0, 1.0, 1.0])
        assert all(0.7 < s < 0.75 for s in normalized)  # Sigmoid(1) ≈ 0.73


class TestCohereReranker:
    """Tests for Cohere API reranker."""

    @pytest.mark.asyncio
    async def test_rerank_empty_documents(self, reranker_config):
        """Handles empty document list gracefully."""
        reranker = CohereReranker(reranker_config)
        result = await reranker.rerank("test query", [], top_k=3)
        assert result == []

    @pytest.mark.asyncio
    async def test_rerank_with_mocked_client(self, reranker_config, sample_documents):
        """Reranker works with mocked Cohere client."""
        reranker = CohereReranker(reranker_config)

        # Mock Cohere response
        mock_result = MagicMock()
        mock_result.index = 0
        mock_result.relevance_score = 0.95

        mock_response = MagicMock()
        mock_response.results = [mock_result]

        mock_client = MagicMock()
        mock_client.rerank = AsyncMock(return_value=mock_response)

        with (
            patch.dict("os.environ", {"COHERE_API_KEY": "test-key"}),
            patch("cohere.AsyncClient", return_value=mock_client),
        ):
            result = await reranker.rerank("What is ML?", sample_documents, top_k=1)

        assert len(result) == 1
        assert result[0]["rerank_score"] == 0.95

    @pytest.mark.asyncio
    async def test_missing_api_key(self, reranker_config, sample_documents):
        """Raises error when COHERE_API_KEY is not set."""
        reranker = CohereReranker(reranker_config)

        with patch.dict("os.environ", {}, clear=True):
            # Remove COHERE_API_KEY from environment
            import os

            if "COHERE_API_KEY" in os.environ:
                del os.environ["COHERE_API_KEY"]

            with pytest.raises(Exception):  # ValueError or ImportError
                await reranker.rerank("test", sample_documents, top_k=1)


class TestJinaReranker:
    """Tests for Jina AI cross-encoder API reranker."""

    @pytest.mark.asyncio
    async def test_rerank_empty_documents(self, reranker_config):
        """Handles empty document list gracefully."""
        reranker = JinaReranker(reranker_config)
        result = await reranker.rerank("test query", [], top_k=3)
        assert result == []

    @pytest.mark.asyncio
    async def test_rerank_with_mocked_api(self, reranker_config, sample_documents):
        """Reranker works with mocked Jina API response."""
        reranker = JinaReranker(reranker_config)

        # Mock Jina API response
        mock_response_data = {
            "results": [
                {"index": 0, "relevance_score": 0.95},
                {"index": 2, "relevance_score": 0.85},
                {"index": 3, "relevance_score": 0.60},
            ]
        }

        mock_response = MagicMock()
        mock_response.json.return_value = mock_response_data
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch.dict("os.environ", {"JINA_API_KEY": "test-jina-key"}),
            patch("packages.config.settings") as mock_settings,
            patch("httpx.AsyncClient", return_value=mock_client),
        ):
            mock_settings.search.reranker_api_key = None
            mock_settings.search.reranker_model = "jina-reranker-v2-base-multilingual"
            result = await reranker.rerank("What is ML?", sample_documents, top_k=3)

        assert len(result) == 3
        assert result[0]["rerank_score"] == 0.95
        assert result[1]["rerank_score"] == 0.85
        assert result[2]["rerank_score"] == 0.60
        # Verify original doc content is preserved
        assert result[0]["content"] == sample_documents[0]["content"]

    @pytest.mark.asyncio
    async def test_missing_api_key(self, reranker_config, sample_documents):
        """Raises ValueError when JINA_API_KEY is not set."""
        reranker = JinaReranker(reranker_config)

        with (
            patch.dict("os.environ", {}, clear=True),
            patch("packages.config.settings") as mock_settings,
        ):
            mock_settings.search.reranker_api_key = None
            with pytest.raises(ValueError, match="JINA_API_KEY"):
                await reranker.rerank("test", sample_documents, top_k=1)

    @pytest.mark.asyncio
    async def test_threshold_filtering(self, sample_documents):
        """Filters documents below threshold."""
        config = RerankerConfig(enabled=True, threshold=0.7)
        reranker = JinaReranker(config)

        # Return scores where some are below threshold
        mock_response_data = {
            "results": [
                {"index": 0, "relevance_score": 0.95},
                {"index": 2, "relevance_score": 0.80},
                {"index": 1, "relevance_score": 0.30},  # Below 0.7 threshold
            ]
        }

        mock_response = MagicMock()
        mock_response.json.return_value = mock_response_data
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch.dict("os.environ", {"JINA_API_KEY": "test-key"}),
            patch("packages.config.settings") as mock_settings,
            patch("httpx.AsyncClient", return_value=mock_client),
        ):
            mock_settings.search.reranker_api_key = None
            mock_settings.search.reranker_model = "jina-reranker-v2-base-multilingual"
            result = await reranker.rerank("test", sample_documents, top_k=3)

        # Should filter out the 0.30 score doc
        assert len(result) == 2
        assert all(doc["rerank_score"] >= 0.7 for doc in result)

    @pytest.mark.asyncio
    async def test_api_error_handling(self, reranker_config, sample_documents):
        """Propagates HTTP errors from Jina API."""
        import httpx

        reranker = JinaReranker(reranker_config)

        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "429 Too Many Requests",
            request=MagicMock(),
            response=MagicMock(status_code=429),
        )

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch.dict("os.environ", {"JINA_API_KEY": "test-key"}),
            patch("packages.config.settings") as mock_settings,
            patch("httpx.AsyncClient", return_value=mock_client),
        ):
            mock_settings.search.reranker_api_key = None
            mock_settings.search.reranker_model = "jina-reranker-v2-base-multilingual"
            with pytest.raises(httpx.HTTPStatusError):
                await reranker.rerank("test", sample_documents, top_k=3)

    @pytest.mark.asyncio
    async def test_uses_contextualized_content(self, reranker_config):
        """Prefers contextualized_content over plain content."""
        reranker = JinaReranker(reranker_config)

        documents = [
            {
                "content": "Plain content",
                "contextualized_content": "Context: About ML. Plain content",
                "similarity": 0.8,
            },
            {
                "content": "Only plain",
                "similarity": 0.7,
            },
        ]

        mock_response_data = {
            "results": [
                {"index": 0, "relevance_score": 0.9},
                {"index": 1, "relevance_score": 0.8},
            ]
        }

        mock_response = MagicMock()
        mock_response.json.return_value = mock_response_data
        mock_response.raise_for_status = MagicMock()

        captured_payload = {}

        async def capture_post(url, **kwargs):
            captured_payload.update(kwargs.get("json", {}))
            return mock_response

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=capture_post)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch.dict("os.environ", {"JINA_API_KEY": "test-key"}),
            patch("packages.config.settings") as mock_settings,
            patch("httpx.AsyncClient", return_value=mock_client),
        ):
            mock_settings.search.reranker_api_key = None
            mock_settings.search.reranker_model = "jina-reranker-v2-base-multilingual"
            await reranker.rerank("test", documents, top_k=2)

        # Verify contextualized_content was sent for first doc, plain for second
        assert "Context: About ML" in captured_payload["documents"][0]
        assert captured_payload["documents"][1] == "Only plain"


class TestHybridReranker:
    """Tests for hybrid reranker with fallback."""

    @pytest.mark.asyncio
    async def test_rerank_empty_documents(self, reranker_config):
        """Handles empty document list gracefully."""
        reranker = HybridReranker(reranker_config)
        result = await reranker.rerank("test query", [], top_k=3)
        assert result == []

    @pytest.mark.asyncio
    async def test_fallback_on_bge_failure(self, reranker_config, sample_documents):
        """Falls back to Cohere when BGE fails."""
        reranker = HybridReranker(reranker_config)

        # Mock BGE to fail
        mock_bge = MagicMock()
        mock_bge.rerank = AsyncMock(side_effect=Exception("BGE failed"))

        # Mock Cohere to succeed
        mock_cohere = MagicMock()
        mock_cohere.rerank = AsyncMock(return_value=[{"content": "test", "rerank_score": 0.9}])

        reranker._primary = mock_bge
        reranker._fallback = mock_cohere

        result = await reranker.rerank("test", sample_documents, top_k=1)

        assert len(result) == 1
        assert result[0]["rerank_score"] == 0.9

    @pytest.mark.asyncio
    async def test_returns_original_on_complete_failure(self, reranker_config, sample_documents):
        """Returns original documents when all rerankers fail."""
        reranker = HybridReranker(reranker_config)

        # Mock both to fail
        mock_bge = MagicMock()
        mock_bge.rerank = AsyncMock(side_effect=Exception("BGE failed"))

        mock_cohere = MagicMock()
        mock_cohere.rerank = AsyncMock(side_effect=Exception("Cohere failed"))

        reranker._primary = mock_bge
        reranker._fallback = mock_cohere

        result = await reranker.rerank("test", sample_documents, top_k=3)

        # Should return original docs truncated to top_k
        assert len(result) == 3
        assert result[0]["content"] == sample_documents[0]["content"]

    @pytest.mark.asyncio
    async def test_no_fallback_when_disabled(self, sample_documents):
        """Skips fallback when disabled."""
        config = RerankerConfig(
            enabled=True,
            fallback_enabled=False,
        )
        reranker = HybridReranker(config)

        # Mock BGE to fail
        mock_bge = MagicMock()
        mock_bge.rerank = AsyncMock(side_effect=Exception("BGE failed"))
        reranker._primary = mock_bge

        result = await reranker.rerank("test", sample_documents, top_k=2)

        # Should return original docs without trying Cohere
        assert len(result) == 2


class TestRerankResults:
    """Tests for the convenience function."""

    @pytest.fixture(autouse=True)
    def clear_cache(self):
        """Clear reranker cache before each test."""
        clear_reranker_cache()
        yield
        clear_reranker_cache()

    @pytest.mark.asyncio
    async def test_disabled_passthrough(self, sample_documents):
        """Returns original results when disabled."""
        config = RerankerConfig(enabled=False)

        result = await rerank_results("test query", sample_documents, config)

        assert result == sample_documents

    @pytest.mark.asyncio
    async def test_empty_results_passthrough(self):
        """Handles empty results gracefully."""
        config = RerankerConfig(enabled=True)

        result = await rerank_results("test query", [], config)

        assert result == []

    @pytest.mark.asyncio
    async def test_uses_settings_when_no_config(self, sample_documents):
        """Uses settings when config not provided."""
        # Patch at packages.config since that's where settings is imported from
        with patch("packages.config.settings") as mock_settings:
            mock_settings.search.reranker_enabled = False

            result = await rerank_results("test", sample_documents)

            # Should use settings.reranker_enabled=False, so passthrough
            assert result == sample_documents


class TestContextualizedContent:
    """Tests for contextualized_content support in rerankers."""

    @pytest.fixture
    def documents_with_context(self):
        """Documents with contextualized_content for testing."""
        return [
            {
                "content": "Original chunk content",
                "contextualized_content": "Context: This document discusses ML. Original chunk content",
                "similarity": 0.8,
            },
            {
                "content": "Another chunk",
                "contextualized_content": "Context: AI overview. Another chunk",
                "similarity": 0.7,
            },
        ]

    @pytest.fixture
    def documents_without_context(self):
        """Documents without contextualized_content (legacy data)."""
        return [
            {"content": "Legacy chunk content", "similarity": 0.8},
            {"content": "Another legacy chunk", "similarity": 0.7},
        ]

    @pytest.fixture
    def mixed_documents(self):
        """Mix of documents with and without contextualized_content."""
        return [
            {
                "content": "Chunk with context",
                "contextualized_content": "Context: Doc about Python. Chunk with context",
                "similarity": 0.8,
            },
            {
                "content": "Chunk without context",
                "contextualized_content": None,
                "similarity": 0.7,
            },
            {"content": "Legacy chunk (no contextualized_content key)", "similarity": 0.6},
        ]

    @pytest.mark.asyncio
    async def test_bge_uses_contextualized_content(self, reranker_config, documents_with_context):
        """BGEReranker uses contextualized_content when available."""
        reranker = BGEReranker(reranker_config)

        # Mock the transformers model
        mock_tokenizer = MagicMock()
        captured_inputs = []

        def capture_tokenizer_call(pairs, **kwargs):
            captured_inputs.extend([pair[1] for pair in pairs])
            return {"input_ids": MagicMock(), "attention_mask": MagicMock()}

        mock_tokenizer.side_effect = capture_tokenizer_call

        mock_model = MagicMock()
        mock_output = MagicMock()
        import torch

        mock_output.logits = torch.tensor([[0.9], [0.8]])
        mock_model.return_value = mock_output
        mock_model.to = MagicMock(return_value=mock_model)
        mock_model.eval = MagicMock()

        with (
            patch("transformers.AutoTokenizer") as mock_auto_tokenizer,
            patch("transformers.AutoModelForSequenceClassification") as mock_auto_model,
        ):
            mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer
            mock_auto_model.from_pretrained.return_value = mock_model

            await reranker.rerank("test query", documents_with_context, top_k=2)

        # Verify contextualized_content was used, not plain content
        assert len(captured_inputs) == 2
        assert "Context: This document discusses ML" in captured_inputs[0]
        assert "Context: AI overview" in captured_inputs[1]

    @pytest.mark.asyncio
    async def test_bge_fallback_to_content(self, reranker_config, documents_without_context):
        """BGEReranker falls back to content when contextualized_content is missing."""
        reranker = BGEReranker(reranker_config)

        mock_tokenizer = MagicMock()
        captured_inputs = []

        def capture_tokenizer_call(pairs, **kwargs):
            captured_inputs.extend([pair[1] for pair in pairs])
            return {"input_ids": MagicMock(), "attention_mask": MagicMock()}

        mock_tokenizer.side_effect = capture_tokenizer_call

        mock_model = MagicMock()
        mock_output = MagicMock()
        import torch

        mock_output.logits = torch.tensor([[0.9], [0.8]])
        mock_model.return_value = mock_output
        mock_model.to = MagicMock(return_value=mock_model)
        mock_model.eval = MagicMock()

        with (
            patch("transformers.AutoTokenizer") as mock_auto_tokenizer,
            patch("transformers.AutoModelForSequenceClassification") as mock_auto_model,
        ):
            mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer
            mock_auto_model.from_pretrained.return_value = mock_model

            await reranker.rerank("test query", documents_without_context, top_k=2)

        # Verify plain content was used
        assert len(captured_inputs) == 2
        assert captured_inputs[0] == "Legacy chunk content"
        assert captured_inputs[1] == "Another legacy chunk"

    @pytest.mark.asyncio
    async def test_bge_mixed_documents(self, reranker_config, mixed_documents):
        """BGEReranker handles mix of docs with and without contextualized_content."""
        reranker = BGEReranker(reranker_config)

        mock_tokenizer = MagicMock()
        captured_inputs = []

        def capture_tokenizer_call(pairs, **kwargs):
            captured_inputs.extend([pair[1] for pair in pairs])
            return {"input_ids": MagicMock(), "attention_mask": MagicMock()}

        mock_tokenizer.side_effect = capture_tokenizer_call

        mock_model = MagicMock()
        mock_output = MagicMock()
        import torch

        mock_output.logits = torch.tensor([[0.9], [0.8], [0.7]])
        mock_model.return_value = mock_output
        mock_model.to = MagicMock(return_value=mock_model)
        mock_model.eval = MagicMock()

        with (
            patch("transformers.AutoTokenizer") as mock_auto_tokenizer,
            patch("transformers.AutoModelForSequenceClassification") as mock_auto_model,
        ):
            mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer
            mock_auto_model.from_pretrained.return_value = mock_model

            await reranker.rerank("test query", mixed_documents, top_k=3)

        # Verify correct content was used for each
        assert len(captured_inputs) == 3
        assert "Context: Doc about Python" in captured_inputs[0]  # contextualized_content
        assert captured_inputs[1] == "Chunk without context"  # fallback to content
        assert captured_inputs[2] == "Legacy chunk (no contextualized_content key)"  # no key

    @pytest.mark.asyncio
    async def test_cohere_uses_contextualized_content(
        self, reranker_config, documents_with_context
    ):
        """CohereReranker uses contextualized_content when available."""
        reranker = CohereReranker(reranker_config)

        mock_result1 = MagicMock()
        mock_result1.index = 0
        mock_result1.relevance_score = 0.95

        mock_result2 = MagicMock()
        mock_result2.index = 1
        mock_result2.relevance_score = 0.85

        mock_response = MagicMock()
        mock_response.results = [mock_result1, mock_result2]

        captured_documents = []

        async def capture_rerank_call(**kwargs):
            captured_documents.extend(kwargs.get("documents", []))
            return mock_response

        mock_client = MagicMock()
        mock_client.rerank = AsyncMock(side_effect=capture_rerank_call)

        with (
            patch.dict("os.environ", {"COHERE_API_KEY": "test-key"}),
            patch("cohere.AsyncClient", return_value=mock_client),
        ):
            await reranker.rerank("test query", documents_with_context, top_k=2)

        # Verify contextualized_content was passed to Cohere
        assert len(captured_documents) == 2
        assert "Context: This document discusses ML" in captured_documents[0]
        assert "Context: AI overview" in captured_documents[1]


class TestScoreNormalization:
    """Tests for sigmoid score normalization."""

    def test_negative_scores(self):
        """Sigmoid handles negative scores correctly."""
        reranker = BGEReranker(RerankerConfig())
        scores = [-5.0, 0.0, 5.0]
        normalized = reranker._normalize_scores(scores)

        # Sigmoid(-5) ≈ 0.007, Sigmoid(0) = 0.5, Sigmoid(5) ≈ 0.993
        assert normalized[0] < 0.01  # Very negative -> near 0
        assert 0.49 < normalized[1] < 0.51  # Zero -> 0.5
        assert normalized[2] > 0.99  # Very positive -> near 1

    def test_large_scores(self):
        """Sigmoid saturates for large scores."""
        reranker = BGEReranker(RerankerConfig())
        scores = [0.0, 1000.0]
        normalized = reranker._normalize_scores(scores)

        # Sigmoid(0) = 0.5, Sigmoid(1000) ≈ 1.0 (saturated)
        assert 0.49 < normalized[0] < 0.51
        assert normalized[1] > 0.9999  # Saturates near 1

    def test_close_scores(self):
        """Sigmoid preserves order for close scores."""
        reranker = BGEReranker(RerankerConfig())
        scores = [0.999, 1.0, 1.001]
        normalized = reranker._normalize_scores(scores)

        # All should be in valid range
        assert all(0 <= s <= 1 for s in normalized)
        # Order should be preserved
        assert normalized[0] < normalized[1] < normalized[2]

    def test_sigmoid_absolute_meaning(self):
        """Sigmoid scores have consistent absolute meaning."""
        reranker = BGEReranker(RerankerConfig())

        # Same logit always gives same probability, regardless of batch
        batch1 = reranker._normalize_scores([2.0])
        batch2 = reranker._normalize_scores([2.0, 5.0, -1.0])

        # 2.0 logit should give same score in both batches
        # (unlike min-max which would give different results)
        assert abs(batch1[0] - batch2[0]) < 0.001


class TestThresholdFiltering:
    """Tests for threshold-based filtering."""

    @pytest.fixture
    def config_with_threshold(self):
        """Config with threshold filtering enabled."""
        return RerankerConfig(
            enabled=True,
            threshold=0.5,  # 50% threshold
        )

    @pytest.mark.asyncio
    async def test_bge_filters_by_threshold(self, config_with_threshold):
        """BGE reranker filters documents below threshold."""
        reranker = BGEReranker(config_with_threshold)

        documents = [
            {"content": "High relevance doc", "similarity": 0.9},
            {"content": "Low relevance doc", "similarity": 0.3},
            {"content": "Medium relevance doc", "similarity": 0.6},
        ]

        # Mock model to return logits that map to:
        # doc1 -> sigmoid(2.0) ≈ 0.88 (above threshold)
        # doc2 -> sigmoid(-2.0) ≈ 0.12 (below threshold)
        # doc3 -> sigmoid(0.5) ≈ 0.62 (above threshold)
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {"input_ids": MagicMock(), "attention_mask": MagicMock()}

        mock_model = MagicMock()
        mock_output = MagicMock()
        import torch

        mock_output.logits = torch.tensor([[2.0], [-2.0], [0.5]])
        mock_model.return_value = mock_output
        mock_model.to = MagicMock(return_value=mock_model)
        mock_model.eval = MagicMock()

        with (
            patch("transformers.AutoTokenizer") as mock_auto_tokenizer,
            patch("transformers.AutoModelForSequenceClassification") as mock_auto_model,
        ):
            mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer
            mock_auto_model.from_pretrained.return_value = mock_model

            result = await reranker.rerank("test query", documents, top_k=10)

        # Should filter out doc2 (score ~0.12, below 0.5 threshold)
        assert len(result) == 2
        assert all(doc["rerank_score"] >= 0.5 for doc in result)

    @pytest.mark.asyncio
    async def test_no_threshold_keeps_all(self):
        """Without threshold, all documents are kept."""
        config = RerankerConfig(enabled=True, threshold=0.0)  # No filtering
        reranker = BGEReranker(config)

        documents = [
            {"content": "Doc 1", "similarity": 0.9},
            {"content": "Doc 2", "similarity": 0.3},
        ]

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {"input_ids": MagicMock(), "attention_mask": MagicMock()}

        mock_model = MagicMock()
        mock_output = MagicMock()
        import torch

        # Both get low scores
        mock_output.logits = torch.tensor([[-5.0], [-6.0]])
        mock_model.return_value = mock_output
        mock_model.to = MagicMock(return_value=mock_model)
        mock_model.eval = MagicMock()

        with (
            patch("transformers.AutoTokenizer") as mock_auto_tokenizer,
            patch("transformers.AutoModelForSequenceClassification") as mock_auto_model,
        ):
            mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer
            mock_auto_model.from_pretrained.return_value = mock_model

            result = await reranker.rerank("test query", documents, top_k=10)

        # No filtering, both documents kept despite low scores
        assert len(result) == 2


@pytest.mark.asyncio
async def test_flashrank_scores_are_json_serializable(reranker_config, sample_documents):
    """FlashRank returns numpy float32 scores; they must reach the SSE layer as plain floats."""
    import json

    import numpy as np

    from packages.core.reranker import FlashRanker

    reranker = FlashRanker(reranker_config)
    reranker._initialized = True
    reranker._ranker = MagicMock()
    reranker._ranker.rerank.return_value = [
        {"id": i, "score": np.float32(0.1 * (i + 1))} for i in range(len(sample_documents))
    ]

    results = await reranker.rerank("machine learning", sample_documents, top_k=2)

    assert len(results) == 2
    json.dumps(results)  # raises TypeError on numpy scalars


def _flashrank(config, returned):
    """FlashRanker with a mocked ONNX ranker returning `returned` (FlashRank's own order)."""
    from packages.core.reranker import FlashRanker

    reranker = FlashRanker(config)
    reranker._initialized = True
    reranker._ranker = MagicMock()
    reranker._ranker.rerank.return_value = returned
    return reranker


@pytest.mark.asyncio
async def test_flashrank_ties_keep_incoming_order(sample_documents):
    """Equal scores keep the order of the incoming (fused) results, whatever FlashRank returns."""
    config = RerankerConfig(enabled=True, top_k=4)
    # FlashRank returned the tied passages 3, 1, 0 in its own order; 2 scores highest
    returned = [
        {"id": 2, "score": 0.9},
        {"id": 3, "score": 0.5},
        {"id": 1, "score": 0.5},
        {"id": 0, "score": 0.5},
    ]
    results = await _flashrank(config, returned).rerank("q", sample_documents, top_k=4)

    assert [r["content"] for r in results] == [
        sample_documents[2]["content"],
        sample_documents[0]["content"],
        sample_documents[1]["content"],
        sample_documents[3]["content"],
    ]


@pytest.mark.asyncio
async def test_flashrank_scores_are_plain_floats(sample_documents):
    import numpy as np

    config = RerankerConfig(enabled=True)
    returned = [{"id": i, "score": np.float32(0.25)} for i in range(len(sample_documents))]
    results = await _flashrank(config, returned).rerank("q", sample_documents, top_k=10)

    assert all(type(r["rerank_score"]) is float for r in results)


def test_flashrank_model_resolution():
    """Config model, else RERANKER_MODEL, else the multilingual default."""
    from packages.core.reranker import FlashRanker

    with (
        patch("flashrank.Ranker") as ranker_cls,
        patch("packages.config.settings") as mock_settings,
    ):
        mock_settings.search.reranker_model = ""
        FlashRanker(RerankerConfig())._lazy_init()
        FlashRanker(RerankerConfig(model="ms-marco-MiniLM-L-12-v2"))._lazy_init()
        mock_settings.search.reranker_model = "ms-marco-TinyBERT-L-2-v2"
        FlashRanker(RerankerConfig())._lazy_init()

    names = [c.kwargs["model_name"] for c in ranker_cls.call_args_list]
    assert names == [
        "ms-marco-MultiBERT-L-12",
        "ms-marco-MiniLM-L-12-v2",
        "ms-marco-TinyBERT-L-2-v2",
    ]


def test_flashrank_unknown_model_fails_clearly():
    """No silent fallback: an unknown name raises before any download is attempted."""
    from packages.core.reranker import FlashRanker

    with patch("flashrank.Ranker") as ranker_cls:
        with pytest.raises(ValueError, match="Unknown FlashRank model 'nope'.*MultiBERT"):
            FlashRanker(RerankerConfig(model="nope"))._lazy_init()

    ranker_cls.assert_not_called()


def test_reranker_is_off_by_default(monkeypatch):
    """Not beating hybrid RRF on the benchmark: opt-in, and the model is empty (backend default)."""
    from packages.config import SearchConfig

    monkeypatch.delenv("RERANKER_ENABLED", raising=False)
    monkeypatch.delenv("RERANKER_MODEL", raising=False)
    search = SearchConfig()
    assert search.reranker_enabled is False
    assert search.reranker_model == ""

    monkeypatch.setenv("RERANKER_ENABLED", "true")
    monkeypatch.setenv("RERANKER_MODEL", "ms-marco-MiniLM-L-12-v2")
    search = SearchConfig()
    assert search.reranker_enabled is True
    assert search.reranker_model == "ms-marco-MiniLM-L-12-v2"
