"""Knowledge base search tool for RAG agent.

Implements hybrid search with:
- Semantic similarity (pgvector)
- French FTS (PostgreSQL)
- RRF ranking
- TOC filtering at database level
- Title-based re-ranking for better relevance
"""

import asyncio
import json
import logging
import os
import re
import unicodedata
from functools import lru_cache
from time import perf_counter

from openai import AsyncOpenAI
from pydantic_ai import RunContext

from packages.config import PROJECT_ROOT, settings
from packages.core.types import RAGContext
from packages.utils.prompt_loader import load_json_config
from packages.utils.rate_limiter import RateLimitConfig, with_rate_limit_retry

logger = logging.getLogger(__name__)


@lru_cache()
def _load_stopwords(language: str = "default") -> set[str]:
    """Load stopwords from configuration file.

    Args:
        language: Language code (default, fr, en, nl)

    Returns:
        Set of stopwords for the given language
    """
    data = load_json_config(
        config_name="stopwords",
        default_path=PROJECT_ROOT / "config" / "stopwords.json",
        env_var_file="STOPWORDS_FILE",
    )

    if data:
        # Try requested language, fallback to default
        stopwords = data.get(language, data.get("default", []))
        return set(stopwords)

    # Hardcoded fallback if no config file
    return {
        "quoi",
        "quel",
        "quelle",
        "quels",
        "quelles",
        "est",
        "sont",
        "une",
        "des",
        "les",
        "pour",
        "dans",
        "avec",
        "que",
        "qui",
        "comment",
        "pourquoi",
    }


def _normalize_text(text: str) -> str:
    """Normalize text by removing accents and lowercasing."""
    # NFD decomposition separates base chars from accents
    normalized = unicodedata.normalize("NFD", text.lower())
    # Remove combining diacritical marks (accents)
    return "".join(c for c in normalized if unicodedata.category(c) != "Mn")


def _extract_keywords(
    query: str, classifiers: list[str] | None = None, for_highlighting: bool = True
) -> list[str]:
    """Extract meaningful keywords from query for title matching.

    Generic extraction of classification patterns and significant terms.

    Args:
        query: The search query to extract keywords from
        classifiers: List of classifier terms to match (from settings if None)
        for_highlighting: If True, also filters domain-generic terms (default)
    """
    normalized = _normalize_text(query)

    keywords = []

    # Extract classification patterns using configurable classifiers
    # Matches any letter, number, or roman numeral after the classifier
    if classifiers is None:
        classifiers = settings.search.title_rerank_classifiers
    for classifier in classifiers:
        patterns = re.findall(rf"{classifier}\s*([a-z0-9]+|[ivxlc]+)", normalized, re.IGNORECASE)
        keywords.extend([f"{classifier} {p.upper()}" for p in patterns])

    # Extract other significant terms (words > 3 chars, not stopwords)
    stopwords = _load_stopwords()
    if for_highlighting:
        highlight_stopwords = _load_stopwords("highlight")
        stopwords = stopwords | highlight_stopwords

    words = re.findall(r"\b[a-z]{4,}\b", normalized)
    hyphenated_french_terms = re.findall(r"\b[a-z]+-[a-z]+\b", normalized)
    words.extend(hyphenated_french_terms)
    keywords.extend([w for w in words if w not in stopwords])

    return keywords


# Cache for LLM keyword extraction results (per-session caching)
# Size-limited to prevent unbounded memory growth (max 1000 entries)
_keyword_extraction_cache: dict[str, list[str]] = {}
_MAX_KEYWORD_CACHE_SIZE = 1000
_keyword_cache_keys: list[str] = []  # Tracks insertion order for LRU eviction


async def _extract_keywords_llm(query: str) -> list[str]:
    """Extract keywords using LLM for better highlighting accuracy.

    Uses the same model configuration as query expansion for consistency.
    Falls back to regex-based extraction on failure.

    Args:
        query: The search query to extract keywords from

    Returns:
        List of extracted keywords
    """
    # Check cache first (LRU eviction prevents unbounded memory growth)
    cache_key = query.lower().strip()
    if cache_key in _keyword_extraction_cache:
        _keyword_cache_keys.remove(cache_key)
        _keyword_cache_keys.append(cache_key)
        return _keyword_extraction_cache[cache_key]

    api_key = settings.search.query_expansion_api_key or os.getenv("OPENAI_API_KEY")
    base_url = settings.search.query_expansion_base_url

    if not api_key and not base_url:
        logger.debug("No API key for LLM keyword extraction, will use fallback")
        return []

    try:
        # Load prompt from file
        prompt_path = PROJECT_ROOT / "config" / "prompts" / "keyword_extraction.txt"
        if prompt_path.exists():
            prompt_template = prompt_path.read_text(encoding="utf-8")
        else:
            logger.warning(f"Keyword extraction prompt not found: {prompt_path}")
            return []

        prompt = prompt_template.format(query=query)

        # Use same model as query expansion for consistency
        kwargs = {"api_key": api_key or "not-needed"}
        if base_url:
            kwargs["base_url"] = base_url

        client = AsyncOpenAI(**kwargs)

        config = RateLimitConfig(max_retries=2, base_delay=0.5, max_delay=5.0)

        response = await with_rate_limit_retry(
            client.chat.completions.create,
            config=config,
            model=settings.search.query_expansion_model,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=100,
            temperature=0.3,
        )

        content = response.choices[0].message.content.strip()

        # Extract JSON array from response
        # Handle both direct JSON and markdown code blocks
        json_match = re.search(r"\[.*?\]", content, re.DOTALL)
        if json_match:
            try:
                keywords = json.loads(json_match.group())
                if isinstance(keywords, list) and len(keywords) > 0:
                    logger.debug(f"LLM extracted keywords: {keywords}")
                    # Enforce LRU size limit to prevent unbounded growth
                    if len(_keyword_extraction_cache) >= _MAX_KEYWORD_CACHE_SIZE:
                        oldest_key = _keyword_cache_keys.pop(0)
                        del _keyword_extraction_cache[oldest_key]
                    _keyword_extraction_cache[cache_key] = keywords
                    _keyword_cache_keys.append(cache_key)
                    return keywords
            except json.JSONDecodeError:
                logger.warning(f"Failed to parse LLM keywords JSON: {content}")

        logger.debug(f"No valid keywords extracted from LLM response: {content}")
        return []

    except Exception as e:
        logger.warning(f"LLM keyword extraction failed: {e}")
        return []


async def _get_keywords_for_highlighting(query: str) -> list[str]:
    """Get keywords for UI highlighting - filters domain-generic terms.

    Uses LLM extraction first, then falls back to regex with highlight stopwords.
    Domain terms listed under `highlight` in config/stopwords.json are filtered for cleaner UI.
    """
    if not settings.search.title_rerank_enabled:
        return []

    llm_keywords = await _extract_keywords_llm(query)
    if llm_keywords:
        return llm_keywords

    return _extract_keywords(query, for_highlighting=True)


async def _get_keywords_for_title_boost(query: str) -> list[str]:
    """Get keywords for title boost retrieval - keeps domain terms.

    Uses LLM extraction first, then falls back to regex WITHOUT highlight stopwords.
    Domain terms are KEPT for accurate title matching.
    """
    if not settings.search.title_rerank_enabled:
        return []

    llm_keywords = await _extract_keywords_llm(query)
    if llm_keywords:
        return llm_keywords

    return _extract_keywords(query, for_highlighting=False)


def _calculate_title_boost(
    doc_title: str,
    keywords: list[str],
    max_boost: float | None = None,
    classifiers: list[str] | None = None,
) -> float:
    """Calculate boost factor based on title-keyword matching.

    Args:
        doc_title: Document title to match against
        keywords: Keywords extracted from query
        max_boost: Maximum boost factor (from settings if None)
        classifiers: List of classifier terms for primary matching (from settings if None)

    Returns:
        Boost factor between 0.0 and max_boost
    """
    if not keywords or not doc_title:
        return 0.0

    if max_boost is None:
        max_boost = settings.search.title_rerank_boost
    if classifiers is None:
        classifiers = settings.search.title_rerank_classifiers

    normalized_title = _normalize_text(doc_title)
    boost = 0.0

    # Calculate boost per-classifier for primary matches (2/3 of max)
    # and per-keyword for secondary matches (1/5 of max)
    primary_boost = max_boost * 2 / 3  # ~0.10 for default 0.15
    secondary_boost = max_boost / 5  # ~0.03 for default 0.15

    for keyword in keywords:
        keyword_lower = keyword.lower()
        if keyword_lower in normalized_title:
            # Strong match for classifier patterns (e.g., "type A")
            is_classifier_match = any(keyword_lower.startswith(c) for c in classifiers)
            if is_classifier_match:
                boost += primary_boost
            else:
                boost += secondary_boost

    return min(boost, max_boost)


async def search_knowledge_base(
    ctx: RunContext[RAGContext], query: str, limit: int | None = None
) -> str:
    """
    Search the knowledge base using semantic similarity.

    Args:
        query: The search query to find relevant information
        limit: Maximum number of results to return (default from settings)

    Returns:
        Formatted search results with source citations and relevance scores
    """
    if limit is None:
        limit = settings.search.default_limit

    similarity_threshold = settings.search.similarity_threshold

    logger.info(
        "RAG search initiated",
        extra={
            "original_query": query,
            "limit": limit,
            "similarity_threshold": similarity_threshold,
        },
    )

    try:
        t0 = perf_counter()

        # Get RAG context from deps (dependency injection)
        rag_ctx: RAGContext = ctx.deps

        # Reuse the embedding precomputed from the cache check (~500ms saved), but only for a
        # query identical to the text it encodes, and only once: later searches embed their own.
        precomputed, precomputed_query = (
            rag_ctx.precomputed_embedding,
            rag_ctx.precomputed_embedding_query,
        )
        rag_ctx.precomputed_embedding = None
        if precomputed is not None and query.strip() == precomputed_query:
            query_embedding = precomputed
        else:
            query_embedding = await rag_ctx.embedder.embed_query(query)

        # Vector-only expansion: embed expanded text for semantic arm,
        # FTS arm still uses original `query` (query_text parameter)
        if settings.search.query_expansion_enabled:
            from packages.core.query_expansion import expand_query

            expanded = await expand_query(query)
            if expanded != query:
                query_embedding = await rag_ctx.embedder.embed_query(expanded)
                logger.info(f"Vector expansion applied ({len(expanded)} chars)")

        t1 = perf_counter()
        embed_ms = (t1 - t0) * 1000
        logger.info(
            f"⏱️ embedding: {embed_ms:.0f}ms", extra={"timing_ms": embed_ms, "step": "embedding"}
        )

        # Use hybrid search (vector + FTS) with RRF ranking
        # TOC chunks are filtered at database level via exclude_toc
        # Use original query for FTS — expansion ANDs all terms via websearch_to_tsquery,
        # which makes FTS more restrictive (0 matches). Original query keeps FTS precise.
        results = await rag_ctx.db_client.hybrid_search(
            query_text=query,
            query_embedding=query_embedding,
            limit=limit,
            similarity_threshold=similarity_threshold,
            exclude_toc=settings.search.exclude_toc,
            rrf_k=settings.search.rrf_k,
        )

        t2 = perf_counter()
        search_ms = (t2 - t1) * 1000
        logger.info(
            f"⏱️ hybrid_search: {search_ms:.0f}ms",
            extra={"timing_ms": search_ms, "step": "hybrid_search"},
        )

        # Parallel execution: reranking + keyword extraction run concurrently
        # Reranker and keyword extraction are independent operations
        # This saves ~200-400ms by masking LLM keyword call behind reranker latency
        title_keywords: list[str] = []
        highlight_keywords: list[str] = []

        if settings.search.reranker_enabled and results:
            from packages.core.reranker import RerankerConfig, rerank_results

            # Pre-filter: only send top candidates to cross-encoder
            reranker_candidates = settings.search.reranker_candidates
            candidates = (
                results[:reranker_candidates] if len(results) > reranker_candidates else results
            )

            reranker_config = RerankerConfig(
                enabled=True,
                model=settings.search.reranker_model,
                top_k=settings.search.reranker_top_k,
                batch_size=settings.search.reranker_batch_size,
                fallback_enabled=settings.search.reranker_fallback_enabled,
                threshold=settings.search.rerank_threshold,
            )

            # Run reranker + both keyword extractions in parallel
            results, title_keywords, highlight_keywords = await asyncio.gather(
                rerank_results(query=query, results=candidates, config=reranker_config),
                _get_keywords_for_title_boost(query),
                _get_keywords_for_highlighting(query),
            )
            logger.info(
                f"Cross-encoder reranked {len(candidates)} candidates to {len(results)} results"
            )
        else:
            # No reranker: still parallelize the two keyword extractions
            title_keywords, highlight_keywords = await asyncio.gather(
                _get_keywords_for_title_boost(query),
                _get_keywords_for_highlighting(query),
            )

        t3 = perf_counter()
        rerank_kw_ms = (t3 - t2) * 1000
        logger.info(
            f"⏱️ rerank+keywords: {rerank_kw_ms:.0f}ms",
            extra={"timing_ms": rerank_kw_ms, "step": "rerank+keywords"},
        )

        # UI uses the filtered version; keep keywords of every search of the turn
        rag_ctx.last_search_keywords = list(
            dict.fromkeys([*rag_ctx.last_search_keywords, *highlight_keywords])
        )

        # Handle no results
        if not results:
            logger.warning("No chunks found matching similarity threshold")
            return "⚠️ OUT OF SCOPE: No relevant information found in the knowledge base for this query."

        # Out-of-scope check BEFORE title boost (title boost can inflate similarity)
        # Prefer rerank_score (cross-encoder) over similarity (vector cosine)
        # when reranker is enabled — it's far more accurate for relevance
        if settings.search.reranker_enabled and results[0].get("rerank_score") is not None:
            max_relevance = max(r.get("rerank_score", 0) for r in results)
            relevance_metric = "rerank_score"
        else:
            max_relevance = max(r.get("similarity", 0) for r in results)
            relevance_metric = "similarity"

        if max_relevance < settings.search.out_of_scope_threshold:
            logger.warning(
                f"Out of scope: max {relevance_metric}={max_relevance:.3f} "
                f"< threshold={settings.search.out_of_scope_threshold}"
            )
            return (
                "❌ OUT OF SCOPE — NO relevant results.\n\n"
                "INSTRUCTION: Reply EXACTLY this and NOTHING else, "
                "in the language of the user's question:\n"
                '"I could not find this information in the indexed documents. '
                'Ask me a question about the content of the knowledge base."\n\n'
                "⛔ DO NOT add information, suggestions or alternatives."
            )

        logger.info(f"Retrieved {len(results)} chunks from knowledge base")

        cross_encoder_handles_context = settings.contextual_retrieval.enabled
        apply_title_boost = (
            settings.search.title_rerank_enabled
            and title_keywords
            and not cross_encoder_handles_context
        )

        if apply_title_boost:
            for result in results:
                doc_title = result.get("document_title", "")
                boost = _calculate_title_boost(doc_title, title_keywords)
                if boost > 0:
                    original_sim = result.get("similarity", 0)
                    result["similarity"] = min(original_sim + boost, 1.0)
                    result["title_boosted"] = True
                    logger.debug(
                        f"Title boost applied: '{doc_title}' +{boost:.2f} "
                        f"({original_sim:.3f} -> {result['similarity']:.3f})"
                    )

            # Re-sort by boosted similarity
            results = sorted(results, key=lambda x: x.get("similarity", 0), reverse=True)
            logger.info(f"Re-ranked results with title keywords: {title_keywords}")

        logger.info(
            "RAG chunks retrieved",
            extra={
                "chunks_found": len(results),
                "avg_similarity": (
                    sum(r.get("similarity", 0) for r in results) / len(results) if results else 0
                ),
                "max_similarity": max((r.get("similarity", 0) for r in results), default=0),
                "min_similarity": min((r.get("similarity", 0) for r in results), default=0),
            },
        )

        # Build response with sources
        response_parts = []

        for row in results:
            similarity = row["similarity"]
            content = row["content"]
            doc_title = row["document_title"]
            doc_source = row["document_source"]

            # Extract metadata
            doc_metadata = row.get("document_metadata", {})
            original_url = doc_metadata.get("url") if isinstance(doc_metadata, dict) else None

            chunk_metadata = row.get("metadata", {})
            page_start = (
                chunk_metadata.get("page_start") if isinstance(chunk_metadata, dict) else None
            )
            page_end = chunk_metadata.get("page_end") if isinstance(chunk_metadata, dict) else None

            # Build source object
            # Include both similarity (vector distance) and rerank_score (cross-encoder relevance)
            # rerank_score is more accurate for true relevance - display this to users
            source_obj = {"title": doc_title, "path": doc_source, "similarity": similarity}

            # Add rerank_score if available (from cross-encoder reranking)
            rerank_score = row.get("rerank_score")
            if rerank_score is not None:
                source_obj["rerank_score"] = rerank_score

            # Include content inline for ALL sources (enables chunk/full toggle)
            # PDFs benefit from chunk preview + full document viewing
            source_obj["content"] = content

            # Add page info for PDFs
            if page_start is not None:
                source_obj["page_number"] = page_start
                if page_end is not None and page_end != page_start:
                    source_obj["page_range"] = f"p. {page_start}-{page_end}"
                else:
                    source_obj["page_range"] = f"p. {page_start}"

            # Add URL for scraped web content
            if original_url:
                source_obj["url"] = original_url
                source_obj["metadata"] = doc_metadata

            # Citation numbers are shared by all searches of the turn (a chunk keeps its first one)
            number = rag_ctx.register_source(
                row.get("chunk_id") or (doc_source, content), source_obj
            )

            # Format citation with tri-level confidence markers
            source_ref = f"[{number}]"
            similarity_pct = int(similarity * 100)

            # Tri-level confidence markers for anti-hallucination guidance
            # HIGH: >=75% - very reliable, use with confidence
            # (blank): 55-74% - acceptable, standard usage
            # LOW CONFIDENCE: <55% - use with caution, verify if possible
            if similarity >= 0.75:
                confidence_marker = " - HIGH"
            elif similarity >= 0.55:
                confidence_marker = ""
            else:
                confidence_marker = " - LOW CONFIDENCE"

            response_parts.append(
                f'{source_ref} Source: "{doc_title}" (Relevance: {similarity_pct}%{confidence_marker})\n{content}\n'
            )

        if not response_parts:
            return "Results were found but none seem directly relevant."

        formatted_response = (
            f"Found {len(response_parts)} relevant results (sorted by relevance):\n\n"
            + "\n---\n".join(response_parts)
        )

        t4 = perf_counter()
        format_ms = (t4 - t3) * 1000
        total_ms = (t4 - t0) * 1000
        logger.info(
            f"⏱️ title_boost+format: {format_ms:.0f}ms",
            extra={"timing_ms": format_ms, "step": "title_boost+format"},
        )
        logger.info(
            f"⏱️ TOTAL search_knowledge_base: {total_ms:.0f}ms "
            f"(embed={embed_ms:.0f}ms, search={search_ms:.0f}ms, "
            f"rerank+kw={rerank_kw_ms:.0f}ms, format={format_ms:.0f}ms)",
            extra={
                "timing_ms": total_ms,
                "step": "search_knowledge_base_total",
                "step_timings": {
                    "embed_ms": round(embed_ms),
                    "search_ms": round(search_ms),
                    "rerank_keywords_ms": round(rerank_kw_ms),
                    "format_ms": round(format_ms),
                },
            },
        )

        logger.info(f"RAG response: {len(formatted_response)} chars, {len(response_parts)} sources")

        return formatted_response

    except Exception as e:
        logger.error(f"Knowledge base search failed: {e}", exc_info=True)
        return "I encountered an error searching the knowledge base. Please try again."
