"""LLM-as-Judge relevance scoring for unbiased RAG evaluation.

Provides independent relevance assessment using an LLM to judge whether
retrieved chunks are truly relevant to a query, avoiding circular bias
from using the same retrieval system for both search and ground truth.

Usage:
    from packages.core.evaluation.llm_relevance import LLMRelevanceScorer

    scorer = LLMRelevanceScorer(model="gpt-5.4-mini")

    # Score single chunk
    score = await scorer.score_chunk(query, chunk_content)

    # Score batch of chunks
    scores = await scorer.score_chunks_batch(query, chunks)
"""

import asyncio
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
class ChunkRelevanceScore:
    """Relevance score for a single chunk."""

    chunk_id: str
    score: float  # 0.0-1.0 relevance score
    reasoning: Optional[str] = None  # Optional explanation

    @property
    def is_relevant(self) -> bool:
        """Whether chunk is considered relevant (score >= 0.5)."""
        return self.score >= 0.5

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        result = {
            "chunk_id": self.chunk_id,
            "score": round(self.score, 3),
            "is_relevant": self.is_relevant,
        }
        if self.reasoning:
            result["reasoning"] = self.reasoning
        return result


# Prompt for relevance scoring - optimized for precision
RELEVANCE_PROMPT = """You are an expert evaluator assessing document relevance for information retrieval.

Given a user query and a document chunk, determine how relevant the chunk is for answering the query.

## Query
{query}

## Document Chunk
{chunk}

## Scoring Guidelines

Score from 0.0 to 1.0:
- **1.0**: Chunk directly answers the query or contains essential information
- **0.8-0.9**: Chunk contains highly relevant information but may need other context
- **0.5-0.7**: Chunk is somewhat relevant, contains related but not directly answering info
- **0.2-0.4**: Chunk has tangential relevance, mentions related topics
- **0.0-0.1**: Chunk is not relevant to the query

Consider:
1. Does the chunk contain information that would help answer the query?
2. Is the information directly applicable or only tangentially related?
3. Would a user searching for this information find this chunk useful?

## Output Format
Respond with ONLY a JSON object:
{{"score": 0.X, "reasoning": "brief explanation"}}"""

# Simplified prompt for faster scoring (no reasoning)
RELEVANCE_PROMPT_SIMPLE = """Query: {query}

Chunk: {chunk}

Is this chunk relevant for answering the query? Score 0.0 (not relevant) to 1.0 (highly relevant).
Respond with ONLY a number (e.g., 0.7)."""


class LLMRelevanceScorer:
    """Scores chunk relevance using LLM-as-judge approach.

    This provides an unbiased assessment of relevance independent
    of the retrieval system's own scoring.

    Args:
        model: LLM model for evaluation (default: gpt-5.4-mini)
        api_key: API key (defaults to settings)
        base_url: Custom API URL (defaults to settings)
        include_reasoning: Whether to include reasoning in scores (slower but more interpretable)
        relevance_threshold: Score threshold for binary relevance (default: 0.5)
    """

    def __init__(
        self,
        model: str = "gpt-5.4-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        include_reasoning: bool = False,
        relevance_threshold: float = 0.5,
    ):
        self.model = model
        self._client: Optional[AsyncOpenAI] = None
        self._api_key = api_key
        self._base_url = base_url
        self.include_reasoning = include_reasoning
        self.relevance_threshold = relevance_threshold

        # Cache to avoid re-scoring same query+chunk pairs
        self._cache: dict[tuple[str, str], float] = {}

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

    async def score_chunk(
        self,
        query: str,
        chunk_content: str,
        chunk_id: str = "",
        max_chunk_chars: int = 2000,
    ) -> ChunkRelevanceScore:
        """Score a single chunk's relevance to a query.

        Args:
            query: User query
            chunk_content: Content of the chunk to evaluate
            chunk_id: Optional chunk identifier
            max_chunk_chars: Maximum chunk length to avoid token limits

        Returns:
            ChunkRelevanceScore with relevance score 0.0-1.0
        """
        # Check cache
        cache_key = (query, chunk_content[:500])  # Use first 500 chars as key
        if cache_key in self._cache:
            return ChunkRelevanceScore(
                chunk_id=chunk_id,
                score=self._cache[cache_key],
            )

        # Truncate chunk if too long
        if len(chunk_content) > max_chunk_chars:
            chunk_content = chunk_content[:max_chunk_chars] + "\n[...]"

        # Choose prompt based on reasoning preference
        if self.include_reasoning:
            prompt = RELEVANCE_PROMPT.format(query=query, chunk=chunk_content)
        else:
            prompt = RELEVANCE_PROMPT_SIMPLE.format(query=query, chunk=chunk_content)

        # Rate limit retry configuration
        config = RateLimitConfig(max_retries=3, base_delay=1.0, max_delay=15.0)

        try:
            response = await with_rate_limit_retry(
                self.client.chat.completions.create,
                config=config,
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=50 if not self.include_reasoning else 150,
                temperature=0.0,
            )

            result_text = response.choices[0].message.content.strip()

            # Parse response
            if self.include_reasoning:
                try:
                    result = json.loads(result_text)
                    score = float(result.get("score", 0))
                    reasoning = result.get("reasoning", "")
                except json.JSONDecodeError:
                    # Try to extract number from text
                    score = self._extract_score(result_text)
                    reasoning = None
            else:
                score = self._extract_score(result_text)
                reasoning = None

            # Clamp score to [0, 1]
            score = max(0.0, min(1.0, score))

            # Cache result
            self._cache[cache_key] = score

            return ChunkRelevanceScore(
                chunk_id=chunk_id,
                score=score,
                reasoning=reasoning,
            )

        except RateLimitExhausted:
            logger.warning(f"Rate limit exhausted for chunk relevance scoring: {chunk_id}")
            return ChunkRelevanceScore(chunk_id=chunk_id, score=0.0)
        except Exception as e:
            logger.warning(f"Chunk relevance scoring failed: {e}")
            return ChunkRelevanceScore(chunk_id=chunk_id, score=0.0)

    def _extract_score(self, text: str) -> float:
        """Extract numeric score from text response."""
        import re

        # Try to find a decimal number
        match = re.search(r"(\d+\.?\d*)", text)
        if match:
            value = float(match.group(1))
            # Handle percentage format (70 -> 0.7)
            if value > 1.0:
                value = value / 100.0
            return value
        return 0.0

    async def score_chunks_batch(
        self,
        query: str,
        chunks: list[dict],
        concurrency: int = 5,
    ) -> list[ChunkRelevanceScore]:
        """Score multiple chunks for a single query.

        Uses concurrent execution with rate limiting for efficiency.

        Args:
            query: User query
            chunks: List of chunks with 'chunk_id' and 'content' keys
            concurrency: Max concurrent scoring requests

        Returns:
            List of ChunkRelevanceScore in same order as input
        """
        semaphore = asyncio.Semaphore(concurrency)

        async def score_with_limit(chunk: dict) -> ChunkRelevanceScore:
            async with semaphore:
                chunk_id = chunk.get("chunk_id") or chunk.get("document_id") or ""
                content = chunk.get("content") or chunk.get("chunk_content") or ""
                return await self.score_chunk(query, content, str(chunk_id))

        tasks = [score_with_limit(chunk) for chunk in chunks]
        return await asyncio.gather(*tasks)

    async def get_relevant_chunk_ids(
        self,
        query: str,
        chunks: list[dict],
        threshold: Optional[float] = None,
    ) -> set[str]:
        """Get IDs of chunks deemed relevant by LLM judge.

        This creates an unbiased "ground truth" set for evaluation
        based on LLM assessment rather than retrieval system output.

        Args:
            query: User query
            chunks: List of chunks to evaluate
            threshold: Relevance threshold (default: self.relevance_threshold)

        Returns:
            Set of chunk IDs that meet relevance threshold
        """
        threshold = threshold if threshold is not None else self.relevance_threshold
        scores = await self.score_chunks_batch(query, chunks)

        return {score.chunk_id for score in scores if score.score >= threshold and score.chunk_id}

    def clear_cache(self) -> None:
        """Clear the scoring cache."""
        self._cache.clear()


def create_llm_relevance_scorer(**kwargs) -> LLMRelevanceScorer:
    """Factory function for LLM relevance scorer."""
    return LLMRelevanceScorer(**kwargs)
