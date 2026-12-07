"""Generation quality metrics for RAG evaluation.

Evaluates response quality using LLM-as-judge approach:
- Faithfulness: Is the answer grounded in retrieved context?
- Answer Relevance: Does the answer address the question?
- Completeness: Does the answer cover the key points?

Based on RAGAS methodology but lightweight (no heavy dependencies).

Usage:
    from packages.core.evaluation.generation_metrics import GenerationEvaluator

    evaluator = GenerationEvaluator()
    metrics = await evaluator.evaluate(
        question="When was the company founded?",
        answer="The company was founded in January 2023...",
        context="NeuralFlow AI was founded in January 2023 and..."
    )
    print(f"Faithfulness: {metrics.faithfulness}")
"""

import json
import logging
from dataclasses import dataclass
from typing import Optional

from openai import AsyncOpenAI

from packages.config import settings
from packages.utils.rate_limiter import (
    RateLimitConfig,
    RateLimitExhausted,
    with_rate_limit_retry,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenerationMetrics:
    """Generation quality metrics (0-1 scale, higher is better)."""

    faithfulness: float  # Is answer grounded in context?
    answer_relevance: float  # Does answer address question?
    completeness: float  # Does answer cover key points?

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "faithfulness": round(self.faithfulness, 3),
            "answer_relevance": round(self.answer_relevance, 3),
            "completeness": round(self.completeness, 3),
            "average": round(self.average, 3),
        }

    @property
    def average(self) -> float:
        """Average of all metrics."""
        return (self.faithfulness + self.answer_relevance + self.completeness) / 3

    def __str__(self) -> str:
        return (
            f"Faith={self.faithfulness:.2f} "
            f"Relev={self.answer_relevance:.2f} "
            f"Compl={self.completeness:.2f} "
            f"Avg={self.average:.2f}"
        )


# Evaluation prompt (LLM-as-judge; works for questions in any language)
EVALUATION_PROMPT = """You are an expert evaluator for RAG (Retrieval-Augmented Generation) systems.

Evaluate the generated answer on 3 criteria (score from 0 to 1):

## Criteria

1. **Faithfulness (faithfulness)**: Is the answer based ONLY on the provided context?
   - 1.0 = Every claim can be verified in the context
   - 0.5 = Some claims are not in the context
   - 0.0 = The answer contains hallucinations or inventions

2. **Relevance (answer_relevance)**: Does the answer address the question asked?
   - 1.0 = Answers the question directly and completely
   - 0.5 = Answers partially or tangentially
   - 0.0 = Does not answer the question

3. **Completeness (completeness)**: Does the answer cover the key points of the context?
   - 1.0 = All important points are mentioned
   - 0.5 = Some important points are missing
   - 0.0 = The answer is very incomplete

## Question
{question}

## Context (retrieved documents)
{context}

## Answer to evaluate
{answer}

## Output format
Reply ONLY with valid JSON, with no text before or after:
{{"faithfulness": 0.X, "answer_relevance": 0.X, "completeness": 0.X}}"""


class GenerationEvaluator:
    """Evaluates generation quality using LLM-as-judge.

    Uses gpt-5.4-mini by default for cost efficiency.
    """

    def __init__(
        self,
        model: str = "gpt-5.4-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        """Initialize generation evaluator.

        Args:
            model: LLM model for evaluation (default: gpt-5.4-mini)
            api_key: API key (defaults to settings)
            base_url: Custom API URL (defaults to settings)
        """
        self.model = model
        self._client: Optional[AsyncOpenAI] = None
        self._api_key = api_key
        self._base_url = base_url

    @property
    def client(self) -> AsyncOpenAI:
        """Lazy load OpenAI client."""
        if self._client is None:
            kwargs = {
                "api_key": self._api_key or settings.llm.api_key or "not-set",
            }
            if self._base_url or settings.llm.base_url:
                kwargs["base_url"] = self._base_url or settings.llm.base_url

            self._client = AsyncOpenAI(**kwargs)
        return self._client

    async def evaluate(
        self,
        question: str,
        answer: str,
        context: str,
        max_context_chars: int = 8000,
    ) -> GenerationMetrics:
        """Evaluate a single response.

        Args:
            question: Original user question
            answer: Generated answer to evaluate
            context: Retrieved context (concatenated chunks)
            max_context_chars: Max context length to avoid token limits

        Returns:
            GenerationMetrics with scores
        """
        # Truncate context if too long
        if len(context) > max_context_chars:
            context = context[:max_context_chars] + "\n[...]"

        prompt = EVALUATION_PROMPT.format(
            question=question,
            context=context,
            answer=answer,
        )

        # Rate limit retry configuration for evaluation
        # Longer delays acceptable since evaluation is offline
        config = RateLimitConfig(max_retries=3, base_delay=2.0, max_delay=30.0)

        try:
            response = await with_rate_limit_retry(
                self.client.chat.completions.create,
                config=config,
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=100,
                temperature=0.0,
            )

            result_text = response.choices[0].message.content.strip()

            # Parse JSON response
            metrics = json.loads(result_text)

            return GenerationMetrics(
                faithfulness=float(metrics.get("faithfulness", 0)),
                answer_relevance=float(metrics.get("answer_relevance", 0)),
                completeness=float(metrics.get("completeness", 0)),
            )

        except RateLimitExhausted:
            logger.warning("Rate limit exhausted for generation evaluation")
            return GenerationMetrics(0.0, 0.0, 0.0)
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse evaluation response: {e}")
            return GenerationMetrics(0.0, 0.0, 0.0)
        except Exception as e:
            logger.warning(f"Generation evaluation failed: {e}")
            return GenerationMetrics(0.0, 0.0, 0.0)

    async def evaluate_batch(
        self,
        evaluations: list[tuple[str, str, str]],
    ) -> list[GenerationMetrics]:
        """Evaluate multiple responses.

        Args:
            evaluations: List of (question, answer, context) tuples

        Returns:
            List of GenerationMetrics
        """
        import asyncio

        tasks = [self.evaluate(question=q, answer=a, context=c) for q, a, c in evaluations]
        return await asyncio.gather(*tasks)


def create_generation_evaluator(**kwargs) -> GenerationEvaluator:
    """Factory function for generation evaluator."""
    return GenerationEvaluator(**kwargs)
