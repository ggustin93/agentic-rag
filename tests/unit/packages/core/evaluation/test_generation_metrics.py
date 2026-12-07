"""KISS tests for generation metrics - validates RAGAS-style evaluation."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from packages.core.evaluation.generation_metrics import (
    EVALUATION_PROMPT,
    GenerationEvaluator,
    GenerationMetrics,
    create_generation_evaluator,
)


class TestGenerationMetrics:
    """Tests for GenerationMetrics dataclass."""

    def test_metrics_creation(self):
        """GenerationMetrics can be created with valid values."""
        metrics = GenerationMetrics(
            faithfulness=0.9,
            answer_relevance=0.85,
            completeness=0.8,
        )
        assert metrics.faithfulness == 0.9
        assert metrics.answer_relevance == 0.85
        assert metrics.completeness == 0.8

    def test_average_calculation(self):
        """Average property calculates correctly."""
        metrics = GenerationMetrics(
            faithfulness=0.9,
            answer_relevance=0.6,
            completeness=0.6,
        )
        expected = (0.9 + 0.6 + 0.6) / 3
        assert abs(metrics.average - expected) < 0.001

    def test_to_dict_method(self):
        """to_dict returns correct structure."""
        metrics = GenerationMetrics(
            faithfulness=0.9,
            answer_relevance=0.8,
            completeness=0.7,
        )
        result = metrics.to_dict()

        assert "faithfulness" in result
        assert "answer_relevance" in result
        assert "completeness" in result
        assert "average" in result
        assert result["faithfulness"] == 0.9
        assert result["answer_relevance"] == 0.8
        assert result["completeness"] == 0.7

    def test_str_representation(self):
        """String representation is readable."""
        metrics = GenerationMetrics(
            faithfulness=0.9,
            answer_relevance=0.8,
            completeness=0.7,
        )
        result = str(metrics)

        assert "Faith=" in result
        assert "Relev=" in result
        assert "Compl=" in result
        assert "Avg=" in result

    def test_frozen_dataclass(self):
        """GenerationMetrics is immutable (frozen)."""
        metrics = GenerationMetrics(
            faithfulness=0.9,
            answer_relevance=0.8,
            completeness=0.7,
        )
        with pytest.raises(AttributeError):
            metrics.faithfulness = 0.5


class TestGenerationEvaluator:
    """Tests for GenerationEvaluator class."""

    def test_evaluator_creation_default(self):
        """Evaluator can be created with defaults."""
        evaluator = GenerationEvaluator()
        assert evaluator.model == "gpt-5.4-mini"
        assert evaluator._client is None  # Lazy-loaded

    def test_evaluator_creation_custom_model(self):
        """Evaluator accepts custom model."""
        evaluator = GenerationEvaluator(model="gpt-4o")
        assert evaluator.model == "gpt-4o"

    def test_evaluator_creation_custom_api_key(self):
        """Evaluator accepts custom API key."""
        evaluator = GenerationEvaluator(api_key="test-key")
        assert evaluator._api_key == "test-key"

    def test_client_lazy_loading(self):
        """Client is lazy-loaded on first access."""
        evaluator = GenerationEvaluator(api_key="test-key")
        assert evaluator._client is None
        _ = evaluator.client
        assert evaluator._client is not None

    @pytest.mark.asyncio
    async def test_evaluate_returns_metrics(self):
        """evaluate() returns GenerationMetrics on success."""
        evaluator = GenerationEvaluator()

        # Mock the client
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content='{"faithfulness": 0.9, "answer_relevance": 0.8, "completeness": 0.7}'
                )
            )
        ]

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
        evaluator._client = mock_client

        metrics = await evaluator.evaluate(
            question="When was the company founded?",
            answer="The company was founded in January 2023.",
            context="NeuralFlow AI was founded in January 2023...",
        )

        assert isinstance(metrics, GenerationMetrics)
        assert metrics.faithfulness == 0.9
        assert metrics.answer_relevance == 0.8
        assert metrics.completeness == 0.7

    @pytest.mark.asyncio
    async def test_evaluate_handles_json_error(self):
        """evaluate() returns zeros on JSON parse error."""
        evaluator = GenerationEvaluator()

        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="Invalid JSON response"))]

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
        evaluator._client = mock_client

        metrics = await evaluator.evaluate(
            question="Test question",
            answer="Test answer",
            context="Test context",
        )

        assert metrics.faithfulness == 0.0
        assert metrics.answer_relevance == 0.0
        assert metrics.completeness == 0.0

    @pytest.mark.asyncio
    async def test_evaluate_handles_api_error(self):
        """evaluate() returns zeros on API error."""
        evaluator = GenerationEvaluator()

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=Exception("API Error"))
        evaluator._client = mock_client

        metrics = await evaluator.evaluate(
            question="Test question",
            answer="Test answer",
            context="Test context",
        )

        assert metrics.faithfulness == 0.0
        assert metrics.answer_relevance == 0.0
        assert metrics.completeness == 0.0

    @pytest.mark.asyncio
    async def test_evaluate_truncates_long_context(self):
        """evaluate() truncates context that exceeds max_context_chars."""
        evaluator = GenerationEvaluator()

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content='{"faithfulness": 1.0, "answer_relevance": 1.0, "completeness": 1.0}'
                )
            )
        ]

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
        evaluator._client = mock_client

        long_context = "A" * 10000  # Longer than default 8000 chars

        await evaluator.evaluate(
            question="Test",
            answer="Test",
            context=long_context,
            max_context_chars=100,
        )

        # Verify the API was called with truncated context
        call_args = mock_client.chat.completions.create.call_args
        prompt_content = call_args.kwargs["messages"][0]["content"]
        assert "[...]" in prompt_content

    @pytest.mark.asyncio
    async def test_evaluate_batch(self):
        """evaluate_batch() processes multiple evaluations."""
        evaluator = GenerationEvaluator()

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content='{"faithfulness": 0.8, "answer_relevance": 0.8, "completeness": 0.8}'
                )
            )
        ]

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
        evaluator._client = mock_client

        evaluations = [
            ("Q1", "A1", "C1"),
            ("Q2", "A2", "C2"),
        ]

        results = await evaluator.evaluate_batch(evaluations)

        assert len(results) == 2
        assert all(isinstance(r, GenerationMetrics) for r in results)


class TestEvaluationPrompt:
    """Tests for the evaluation prompt."""

    def test_prompt_contains_placeholders(self):
        """Evaluation prompt has required placeholders."""
        assert "{question}" in EVALUATION_PROMPT
        assert "{context}" in EVALUATION_PROMPT
        assert "{answer}" in EVALUATION_PROMPT

    def test_prompt_is_english(self):
        """Evaluation prompt is in English."""
        assert "expert evaluator" in EVALUATION_PROMPT
        assert "Faithfulness" in EVALUATION_PROMPT
        assert "Relevance" in EVALUATION_PROMPT
        assert "Completeness" in EVALUATION_PROMPT

    def test_prompt_requests_json_output(self):
        """Evaluation prompt requests JSON output format."""
        assert "JSON" in EVALUATION_PROMPT
        assert "faithfulness" in EVALUATION_PROMPT
        assert "answer_relevance" in EVALUATION_PROMPT
        assert "completeness" in EVALUATION_PROMPT


class TestFactoryFunction:
    """Tests for create_generation_evaluator factory."""

    def test_factory_returns_evaluator(self):
        """create_generation_evaluator returns GenerationEvaluator."""
        evaluator = create_generation_evaluator()
        assert isinstance(evaluator, GenerationEvaluator)

    def test_factory_passes_kwargs(self):
        """create_generation_evaluator passes kwargs to constructor."""
        evaluator = create_generation_evaluator(model="gpt-4o", api_key="test")
        assert evaluator.model == "gpt-4o"
        assert evaluator._api_key == "test"
