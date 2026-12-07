"""Cross-encoder reranker for RAG pipeline.

Implements neural reranking to improve retrieval precision by rescoring
candidate documents with a cross-encoder model.

Architecture:
    ┌─────────────────────────────────────────────────────┐
    │                  HybridReranker                      │
    │  ┌─────────────────┐    ┌─────────────────┐        │
    │  │   BGEReranker   │───▶│  CohereReranker │        │
    │  │   (Primary)     │fail│   (Fallback)    │        │
    │  └─────────────────┘    └─────────────────┘        │
    └─────────────────────────────────────────────────────┘

    FlashRanker: Fast CPU-optimized alternative using MultiBERT for
    multilingual support (French). ~10x faster than BGE on CPU.

Usage:
    from packages.core.reranker import rerank_results, RerankerConfig

    config = RerankerConfig(enabled=True)
    reranked = await rerank_results(query, results, config)

    # Or use FlashRank for faster CPU inference:
    from packages.core.reranker import create_reranker
    reranker = create_reranker(config, reranker_type="flashrank")
"""

import asyncio
import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


# Per-backend default model, used when RerankerConfig.model (RERANKER_MODEL) is empty.
DEFAULT_MODELS = {
    "bge": "BAAI/bge-reranker-v2-m3",
    "flashrank": "ms-marco-MultiBERT-L-12",
    "jina": "jina-reranker-v2-base-multilingual",
}


@dataclass(frozen=True)
class RerankerConfig:
    """Configuration for reranker behavior.

    Attributes:
        enabled: Whether reranking is active
        model: Model identifier; empty means the default of the chosen backend
            (DEFAULT_MODELS), so one RERANKER_MODEL setting serves every backend
        top_k: Number of results to return after reranking
        batch_size: Batch size for inference
        fallback_enabled: Whether to use Cohere as fallback
        device: Device for inference ("cuda", "cpu", or "auto")
        threshold: Minimum score to keep (0.0 = no filtering, 0.4 = 40% relevance)
    """

    enabled: bool = False
    model: str = ""
    top_k: int = 10
    batch_size: int = 32
    fallback_enabled: bool = True
    device: str = "auto"
    threshold: float = 0.0  # 0.0 = no filtering (backward compatible)


@runtime_checkable
class Reranker(Protocol):
    """Protocol for reranker implementations."""

    async def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Rerank documents by relevance to query.

        Args:
            query: Search query
            documents: List of document dicts with 'content' key
            top_k: Number of top results to return

        Returns:
            Reranked documents with 'rerank_score' added
        """
        ...


class BaseReranker(ABC):
    """Abstract base class for reranker implementations."""

    @abstractmethod
    async def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Rerank documents by relevance to query."""
        pass

    def _normalize_scores(self, scores: list[float]) -> list[float]:
        """Normalize scores to 0-1 range using sigmoid function.

        Sigmoid provides absolute probability scores rather than batch-relative
        min-max normalization. This means:
        - A score of 0.4 always means 40% relevance probability
        - Thresholds have consistent meaning across queries
        - Low-quality results can be filtered reliably

        Args:
            scores: Raw logits from cross-encoder model

        Returns:
            Normalized scores in [0, 1] range as relevance probabilities
        """
        if not scores:
            return []

        import torch

        return torch.sigmoid(torch.tensor(scores)).tolist()


class BGEReranker(BaseReranker):
    """Cross-encoder reranker using BAAI/bge-reranker models.

    Uses HuggingFace transformers for local inference. Supports GPU
    acceleration when available.
    """

    _init_lock = threading.Lock()  # Thread-safety for lazy initialization

    def __init__(self, config: RerankerConfig):
        """Initialize BGE reranker.

        Args:
            config: Reranker configuration
        """
        self.config = config
        self._model = None
        self._tokenizer = None
        self._device = None
        self._initialized = False

    def _lazy_init(self) -> None:
        """Lazily initialize model and tokenizer on first use.

        Thread-safe via double-checked locking pattern.
        """
        if self._initialized:
            return

        with self._init_lock:
            # Double-check after acquiring lock
            if self._initialized:
                return

            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                model_name = self.config.model or DEFAULT_MODELS["bge"]
                logger.info(f"Loading reranker model: {model_name}")

                # Determine device
                if self.config.device == "auto":
                    self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                else:
                    self._device = torch.device(self.config.device)

                # Load model and tokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(model_name)
                self._model = AutoModelForSequenceClassification.from_pretrained(model_name)
                self._model = self._model.to(self._device)
                self._model.eval()

                self._initialized = True
                logger.info(f"Reranker initialized on {self._device}")

            except ImportError as e:
                raise ImportError(
                    "transformers and torch are required for BGE reranker. "
                    "Install with: pip install transformers torch"
                ) from e
            except RuntimeError as e:
                # CUDA OOM, device initialization failures, or other runtime issues
                logger.error(f"BGE reranker runtime error (possible CUDA OOM): {e}")
                raise
            except OSError as e:
                # File system errors: model cache, permission issues, disk space
                logger.error(f"BGE reranker file system error: {e}")
                raise
            except Exception as e:
                # Catch-all for unexpected errors with detailed logging
                logger.error(
                    f"BGE reranker unexpected initialization error: {type(e).__name__}: {e}"
                )
                raise

    async def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Rerank documents using BGE cross-encoder.

        Args:
            query: Search query
            documents: Documents with 'content' key
            top_k: Number of results to return

        Returns:
            Top-k documents sorted by rerank score
        """
        if not documents:
            return []

        # Lazy initialization
        self._lazy_init()

        import torch

        # Extract content from documents
        # Use contextualized_content if available (aligns with embeddings and FTS)
        # Falls back to content if contextualized_content is not present
        contents = [
            doc.get("contextualized_content") or doc.get("content", "") for doc in documents
        ]

        # Create query-document pairs
        pairs = [[query, content] for content in contents]

        # Process in batches
        all_scores = []
        for i in range(0, len(pairs), self.config.batch_size):
            batch_pairs = pairs[i : i + self.config.batch_size]

            # Tokenize
            inputs = self._tokenizer(
                batch_pairs,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=512,
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            # Inference
            with torch.no_grad():
                outputs = self._model(**inputs)
                # BGE reranker outputs logits; take first column for relevance score
                scores = outputs.logits.view(-1).cpu().tolist()
                all_scores.extend(scores)

        # Normalize scores to 0-1 range
        normalized_scores = self._normalize_scores(all_scores)

        # Add scores to documents
        scored_docs = []
        for doc, score in zip(documents, normalized_scores):
            doc_copy = dict(doc)
            doc_copy["rerank_score"] = float(score)  # numpy float32 is not JSON serializable
            scored_docs.append(doc_copy)

        # Sort by rerank score
        scored_docs.sort(key=lambda x: x["rerank_score"], reverse=True)

        # Filter by threshold (if configured)
        # This removes low-relevance results that would confuse users
        if self.config.threshold > 0:
            pre_filter_count = len(scored_docs)
            scored_docs = [d for d in scored_docs if d["rerank_score"] >= self.config.threshold]
            if pre_filter_count != len(scored_docs):
                logger.info(
                    f"Threshold filter: {pre_filter_count} → {len(scored_docs)} docs "
                    f"(threshold={self.config.threshold:.2f})"
                )

        # Truncate to top_k
        result = scored_docs[:top_k]

        logger.info(
            f"BGE reranked {len(documents)} docs → {len(result)} results",
            extra={
                "top_score": result[0]["rerank_score"] if result else 0,
                "min_score": result[-1]["rerank_score"] if result else 0,
                "threshold": self.config.threshold,
            },
        )

        return result


class CohereReranker(BaseReranker):
    """Fallback reranker using Cohere's rerank API.

    Requires COHERE_API_KEY environment variable.
    """

    def __init__(self, config: RerankerConfig):
        """Initialize Cohere reranker.

        Args:
            config: Reranker configuration
        """
        self.config = config
        self._client = None

    def _lazy_init(self) -> None:
        """Lazily initialize Cohere client on first use."""
        if self._client is not None:
            return

        import os

        try:
            import cohere

            api_key = os.getenv("COHERE_API_KEY")
            if not api_key:
                raise ValueError("COHERE_API_KEY environment variable not set")

            self._client = cohere.AsyncClient(api_key=api_key)
            logger.info("Cohere reranker client initialized")

        except ImportError as e:
            raise ImportError(
                "cohere package is required for Cohere reranker. Install with: pip install cohere"
            ) from e

    async def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Rerank documents using Cohere API.

        Args:
            query: Search query
            documents: Documents with 'content' key
            top_k: Number of results to return

        Returns:
            Top-k documents sorted by rerank score
        """
        if not documents:
            return []

        self._lazy_init()

        # Extract content for Cohere API
        # Use contextualized_content if available (aligns with embeddings and FTS)
        # Falls back to content if contextualized_content is not present
        contents = [
            doc.get("contextualized_content") or doc.get("content", "") for doc in documents
        ]

        # Call Cohere rerank API
        response = await self._client.rerank(
            query=query,
            documents=contents,
            top_n=top_k,
            model="rerank-multilingual-v3.0",
        )

        # Map results back to original documents
        scored_docs = []
        for result in response.results:
            doc_copy = dict(documents[result.index])
            doc_copy["rerank_score"] = result.relevance_score
            scored_docs.append(doc_copy)

        # Filter by threshold (if configured)
        # Cohere already returns normalized scores in [0, 1]
        if self.config.threshold > 0:
            pre_filter_count = len(scored_docs)
            scored_docs = [d for d in scored_docs if d["rerank_score"] >= self.config.threshold]
            if pre_filter_count != len(scored_docs):
                logger.info(
                    f"Threshold filter: {pre_filter_count} → {len(scored_docs)} docs "
                    f"(threshold={self.config.threshold:.2f})"
                )

        logger.info(
            f"Cohere reranked {len(documents)} docs → {len(scored_docs)} results",
            extra={
                "top_score": scored_docs[0]["rerank_score"] if scored_docs else 0,
                "threshold": self.config.threshold,
            },
        )

        return scored_docs


class FlashRanker(BaseReranker):
    """Fast CPU-optimized reranker using FlashRank.

    Model: RERANKER_MODEL, default ms-marco-MultiBERT-L-12 (multilingual, so the default
    stays reasonable for French). ms-marco-MiniLM-L-12-v2 is English-only: it ranked better
    than MultiBERT on the English demo benchmark, but that says nothing about French.
    Unknown names raise ValueError; nothing silently falls back to another model.
    """

    _init_lock = threading.Lock()

    def __init__(self, config: RerankerConfig):
        """Initialize FlashRank reranker.

        Args:
            config: Reranker configuration
        """
        self.config = config
        self._ranker = None
        self._initialized = False

    def _lazy_init(self) -> None:
        """Lazily initialize FlashRank model on first use.

        Thread-safe via double-checked locking pattern.
        """
        if self._initialized:
            return

        with self._init_lock:
            if self._initialized:
                return

            try:
                from flashrank import Ranker
                from flashrank.Config import model_file_map

                from packages.config import settings

                model_name = (
                    self.config.model
                    or settings.search.reranker_model
                    or DEFAULT_MODELS["flashrank"]
                )
                if model_name not in model_file_map:
                    raise ValueError(
                        f"Unknown FlashRank model '{model_name}' (RERANKER_MODEL). "
                        f"Available: {', '.join(sorted(model_file_map))}"
                    )
                self._ranker = Ranker(model_name=model_name, max_length=512)
                self._initialized = True
                logger.info(f"FlashRank reranker initialized (model={model_name})")

            except ImportError as e:
                raise ImportError(
                    "flashrank is required. Install with: pip install flashrank"
                ) from e

    async def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Rerank documents using FlashRank.

        Args:
            query: Search query
            documents: Documents with 'content' key
            top_k: Number of results to return

        Returns:
            Top-k documents sorted by rerank score
        """
        if not documents:
            return []

        self._lazy_init()

        from flashrank import RerankRequest

        t0 = perf_counter()

        # Extract content (use contextualized if available)
        passages = [
            {
                "id": i,
                "text": doc.get("contextualized_content") or doc.get("content", ""),
            }
            for i, doc in enumerate(documents)
        ]

        request = RerankRequest(query=query, passages=passages)

        # Run sync FlashRank in thread pool to avoid blocking event loop
        results = await asyncio.to_thread(self._ranker.rerank, request)

        # FlashRank returns its own order; rebuild in the incoming (RRF) order so that the
        # stable sort below keeps that order among equal scores
        scores = {
            (r.id if hasattr(r, "id") else r["id"]): (
                r.score if hasattr(r, "score") else r["score"]
            )
            for r in results
        }
        scored_docs = []
        for i, doc in enumerate(documents):
            doc_copy = dict(doc)
            doc_copy["rerank_score"] = float(scores[i])  # numpy float32 is not JSON serializable
            scored_docs.append(doc_copy)

        # Highest score first; ties keep the incoming order (list.sort is stable)
        scored_docs.sort(key=lambda x: x["rerank_score"], reverse=True)

        # Truncate to top_k
        scored_docs = scored_docs[:top_k]

        # Filter by threshold
        if self.config.threshold > 0:
            pre_filter = len(scored_docs)
            scored_docs = [d for d in scored_docs if d["rerank_score"] >= self.config.threshold]
            if pre_filter != len(scored_docs):
                logger.info(
                    f"Threshold filter: {pre_filter} → {len(scored_docs)} docs "
                    f"(threshold={self.config.threshold:.2f})"
                )

        rerank_ms = (perf_counter() - t0) * 1000
        logger.info(
            f"⏱️ reranker: {rerank_ms:.0f}ms (type=flashrank, docs={len(documents)})",
            extra={"timing_ms": rerank_ms, "step": "reranker", "reranker_type": "flashrank"},
        )
        logger.info(
            f"FlashRank reranked {len(documents)} docs → {len(scored_docs)} results",
            extra={
                "top_score": scored_docs[0]["rerank_score"] if scored_docs else 0,
                "min_score": scored_docs[-1]["rerank_score"] if scored_docs else 0,
                "threshold": self.config.threshold,
            },
        )

        return scored_docs


class JinaReranker(BaseReranker):
    """Reranker using Jina AI's cross-encoder API.

    GPU-powered, ~750ms latency, SOTA multilingual (MIRACL 66.83).
    Free tier: 100 RPM, 100K TPM, 10M tokens free.
    """

    def __init__(self, config: RerankerConfig):
        self.config = config
        self._api_key: Optional[str] = None
        self._model: Optional[str] = None

    def _lazy_init(self) -> None:
        if self._api_key is not None:
            return

        import os

        from packages.config import settings

        self._api_key = os.getenv("JINA_API_KEY") or getattr(
            settings.search, "reranker_api_key", None
        )
        if not self._api_key:
            raise ValueError("JINA_API_KEY environment variable not set")

        configured_model = settings.search.reranker_model
        # Fall back to Jina default if configured model is not a Jina model
        if not configured_model or configured_model.startswith(("BAAI/", "ms-marco")):
            self._model = DEFAULT_MODELS["jina"]
            if configured_model:
                logger.warning(
                    f"Configured model '{configured_model}' is not a Jina model, "
                    f"using default: {self._model}"
                )
        else:
            self._model = configured_model
        logger.info(f"Jina reranker initialized (model={self._model})")

    async def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Rerank documents using Jina AI cross-encoder API.

        Args:
            query: Search query
            documents: Documents with 'content' key
            top_k: Number of results to return

        Returns:
            Top-k documents sorted by rerank score
        """
        if not documents:
            return []

        self._lazy_init()

        import httpx

        t0 = perf_counter()

        contents = [
            doc.get("contextualized_content") or doc.get("content", "") for doc in documents
        ]

        import asyncio

        max_retries = 5
        async with httpx.AsyncClient(timeout=30.0) as client:
            for attempt in range(max_retries):
                response = await client.post(
                    "https://api.jina.ai/v1/rerank",
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self._model,
                        "query": query,
                        "documents": contents,
                        "top_n": top_k,
                    },
                )
                if response.status_code == 429:
                    wait = 2**attempt + 1
                    logger.warning(
                        f"Jina rate limited, retrying in {wait}s (attempt {attempt + 1}/{max_retries})"
                    )
                    await asyncio.sleep(wait)
                    continue
                response.raise_for_status()
                break
            else:
                response.raise_for_status()
            data = response.json()

        scored_docs = []
        for result in data["results"]:
            doc_copy = dict(documents[result["index"]])
            doc_copy["rerank_score"] = result["relevance_score"]
            scored_docs.append(doc_copy)

        # Jina returns sorted by relevance, but apply threshold filtering
        if self.config.threshold > 0:
            pre_filter = len(scored_docs)
            scored_docs = [d for d in scored_docs if d["rerank_score"] >= self.config.threshold]
            if pre_filter != len(scored_docs):
                logger.info(
                    f"Threshold filter: {pre_filter} → {len(scored_docs)} docs "
                    f"(threshold={self.config.threshold:.2f})"
                )

        rerank_ms = (perf_counter() - t0) * 1000
        logger.info(
            f"⏱️ reranker: {rerank_ms:.0f}ms (type=jina, docs={len(documents)})",
            extra={"timing_ms": rerank_ms, "step": "reranker", "reranker_type": "jina"},
        )
        logger.info(
            f"Jina reranked {len(documents)} docs → {len(scored_docs)} results",
            extra={
                "top_score": scored_docs[0]["rerank_score"] if scored_docs else 0,
                "threshold": self.config.threshold,
            },
        )

        return scored_docs


class HybridReranker(BaseReranker):
    """Orchestrator that tries BGE first, falls back to Cohere on failure."""

    def __init__(self, config: RerankerConfig):
        """Initialize hybrid reranker with primary and fallback.

        Args:
            config: Reranker configuration
        """
        self.config = config
        self._primary: Optional[BGEReranker] = None
        self._fallback: Optional[CohereReranker] = None

    async def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Rerank with fallback strategy.

        Tries BGE reranker first. If it fails and fallback is enabled,
        tries Cohere. If both fail, returns original documents.

        Args:
            query: Search query
            documents: Documents with 'content' key
            top_k: Number of results to return

        Returns:
            Reranked documents or original on complete failure
        """
        if not documents:
            return []

        # Try primary (BGE)
        try:
            if self._primary is None:
                self._primary = BGEReranker(self.config)
            return await self._primary.rerank(query, documents, top_k)

        except Exception as e:
            logger.warning(f"BGE reranker failed: {e}")

            # Try fallback (Cohere) if enabled
            if self.config.fallback_enabled:
                try:
                    if self._fallback is None:
                        self._fallback = CohereReranker(self.config)
                    return await self._fallback.rerank(query, documents, top_k)

                except Exception as fallback_error:
                    logger.error(f"Cohere fallback also failed: {fallback_error}")

            # Return original documents (truncated to top_k) as last resort
            logger.warning("All rerankers failed, returning original order")
            return documents[:top_k]


# Singleton instance for reuse
_reranker_instance: Optional[BaseReranker] = None


def create_reranker(config: RerankerConfig, reranker_type: str = "bge") -> BaseReranker:
    """Factory to create reranker based on type.

    Args:
        config: Reranker configuration
        reranker_type: "flashrank" (fast, multilingual) or "bge" (highest quality)

    Returns:
        Reranker instance
    """
    if reranker_type == "jina":
        return JinaReranker(config)
    elif reranker_type == "flashrank":
        return FlashRanker(config)
    elif reranker_type == "bge":
        return HybridReranker(config)  # BGE with Cohere fallback
    else:
        logger.warning(f"Unknown reranker type '{reranker_type}', defaulting to BGE")
        return HybridReranker(config)


def get_reranker(config: RerankerConfig, reranker_type: str = "bge") -> BaseReranker:
    """Get or create singleton reranker instance.

    Args:
        config: Reranker configuration
        reranker_type: "flashrank" (fast, multilingual) or "bge" (highest quality)

    Returns:
        Reranker instance (FlashRanker or HybridReranker based on type)
    """
    global _reranker_instance

    if _reranker_instance is None:
        _reranker_instance = create_reranker(config, reranker_type)

    return _reranker_instance


async def rerank_results(
    query: str,
    results: list[dict[str, Any]],
    config: Optional[RerankerConfig] = None,
) -> list[dict[str, Any]]:
    """Convenience function to rerank search results.

    This is the main entry point for reranking in the RAG pipeline.

    Args:
        query: Original search query (not expanded)
        results: Search results from hybrid_search
        config: Reranker configuration (uses defaults if None)

    Returns:
        Reranked results if enabled, otherwise original results
    """
    from packages.config import settings

    if config is None:
        config = RerankerConfig(
            enabled=settings.search.reranker_enabled,
            model=settings.search.reranker_model,
            top_k=settings.search.reranker_top_k,
            batch_size=settings.search.reranker_batch_size,
            fallback_enabled=settings.search.reranker_fallback_enabled,
            threshold=settings.search.rerank_threshold,
        )

    # Skip if disabled
    if not config.enabled:
        logger.debug("Reranker disabled, returning original results")
        return results

    # Skip if no results
    if not results:
        return results

    reranker = get_reranker(config, settings.search.reranker_type)
    return await reranker.rerank(query, results, config.top_k)


def clear_reranker_cache() -> None:
    """Clear the singleton reranker instance.

    Useful for testing or when configuration changes.
    """
    global _reranker_instance
    _reranker_instance = None
