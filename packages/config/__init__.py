"""Centralized configuration management for agentic-rag.

This module provides type-safe configuration with environment variable support
and sensible defaults. Supports multiple LLM providers including OpenAI,
Chutes.ai (Bittensor), Ollama, and any OpenAI-compatible API.

Usage:
    from packages.config import settings

    # Access domain configs
    model = settings.llm.create_model()  # For PydanticAI Agent
    batch_size = settings.embedding.batch_size
    origins = settings.api.cors_origins

Environment Variables:
    See .env.example for full documentation of available settings.
"""

# Load .env BEFORE any settings are read (must be first)
from dotenv import load_dotenv

load_dotenv()

import os  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import List, Optional, Union  # noqa: E402

from packages.utils.prompt_loader import load_prompt  # noqa: E402

# Project root is 2 levels up from packages/config/__init__.py
PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()


def _get_clean_env(key: str, default: Optional[str] = None) -> Optional[str]:
    """Get environment variable with validation and comment stripping.

    Handles common .env file issues:
    - Strips whitespace
    - Treats comment-only values as None
    - Validates no invalid characters like '#' in actual values

    Args:
        key: Environment variable name
        default: Default value if not found or invalid

    Returns:
        Cleaned value or default
    """
    value = os.getenv(key)

    if not value:
        return default

    # Strip whitespace
    value = value.strip()

    # Treat empty or comment-only values as None
    if not value or value.startswith("#"):
        return default

    # Validate no inline comments (invalid API keys)
    if "#" in value:
        # Log warning but return default instead of failing
        import logging

        logging.warning(
            f"Environment variable {key} contains '#' - likely malformed comment. "
            f"Using default value. Check your .env file."
        )
        return default

    return value


# Minimal fallback system prompt (full prompt loaded from config/prompts/system_prompt.txt)
# This is only used if no custom prompt file is found
DEFAULT_SYSTEM_PROMPT_FALLBACK = """You are a knowledge base assistant.

You answer questions ONLY from your organization's knowledge base.
You are NOT a general assistant.

AVAILABLE TOOLS:
1. search_knowledge_base: Search the knowledge base

RULES:
- Search before answering any question, general-knowledge ones included: never answer from
  memory. Answer without searching only for greetings, thanks and questions about what you can
  do. If the search finds nothing relevant, politely refuse
- After each search, judge the results: a "LOW CONFIDENCE" marker, low relevance, or content
  that does not answer the question means the results are weak
- If results are weak, or the question has several parts, search again with a reformulated
  query (other wording, more specific terms) or one query per part. Never repeat a query.
  The number of tool calls per turn is capped, so stop as soon as you have enough
- If a search returns OUT OF SCOPE, do not search that topic again: follow its instruction
- When you call a tool, write no text in that message: text is only for the final answer
- Only use information from the search results
- Cite sources with [1], [2], etc., using the numbers shown in the results (they stay
  valid across searches)
- If no relevant results, politely refuse
- Answer in the language of the user's question

For detailed customization, create: config/prompts/system_prompt.txt"""


def _load_system_prompt() -> str:
    """Load system prompt from file with fallback.

    Search order:
    1. RAG_SYSTEM_PROMPT env var (full content)
    2. RAG_SYSTEM_PROMPT_FILE env var (file path)
    3. config/prompts/system_prompt.txt (default location)
    4. Built-in minimal fallback
    """
    return load_prompt(
        default_prompt=DEFAULT_SYSTEM_PROMPT_FALLBACK,
        prompt_name="system_prompt",
        env_var_content="RAG_SYSTEM_PROMPT",
        env_var_file="RAG_SYSTEM_PROMPT_FILE",
        default_path=PROJECT_ROOT / "config" / "prompts" / "system_prompt.txt",
    )


def _get_openrouter_kwargs(base_url: Optional[str]) -> dict:
    """Return OpenRouter-specific client kwargs if base_url is OpenRouter."""
    if base_url and "openrouter.ai" in base_url:
        return {
            "default_headers": {
                "HTTP-Referer": os.getenv("OPENROUTER_REFERER", "https://rag.local"),
                "X-Title": os.getenv("OPENROUTER_TITLE", "Agentic RAG"),
            }
        }
    return {}


def _get_openrouter_profile(base_url: Optional[str]):
    """Return OpenAIModelProfile for OpenRouter, or None for other providers.

    OpenRouter models don't support strict tool schemas or parallel_tool_calls.
    This profile is scoped specifically to OpenRouter URLs to avoid affecting
    other OpenAI-compatible providers (Ollama, Chutes.ai, etc.).
    """
    if base_url and "openrouter.ai" in base_url:
        from pydantic_ai.profiles.openai import OpenAIModelProfile

        return OpenAIModelProfile(
            openai_supports_strict_tool_definition=False,
            openai_supports_tool_choice_required=True,
        )
    return None


@dataclass(frozen=True)
class LLMConfig:
    """LLM model configuration with multi-provider support.

    Supports OpenAI, Chutes.ai, Ollama, and any OpenAI-compatible API.

    Environment Variables:
        LLM_PROVIDER: Provider name for model identifier (default: "openai")
        LLM_MODEL: Model name (default: "gpt-5.4-mini"; LLM_CHOICE is accepted as a fallback)
        LLM_TEMPERATURE: Sampling temperature (default: 0.1)
        LLM_COMPLEX_MODEL: Model used for complex queries by the query router (default: "gpt-5.4")
        LLM_BASE_URL: Custom API base URL for OpenAI-compatible APIs
        LLM_API_KEY: API key (falls back to OPENAI_API_KEY)
        RAG_SYSTEM_PROMPT: Custom system prompt for RAG agent (optional)

    Example - OpenAI-compatible provider:
        LLM_BASE_URL=https://openrouter.ai/api/v1
        LLM_MODEL=mistralai/mistral-small-3.2-24b-instruct
        LLM_API_KEY=your-provider-key

    Example - Custom prompt:
        RAG_SYSTEM_PROMPT="You are a support assistant for ..."
    """

    provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "openai"))
    model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", os.getenv("LLM_CHOICE", "gpt-5.4-mini"))
    )
    base_url: Optional[str] = field(default_factory=lambda: os.getenv("LLM_BASE_URL"))
    api_key: Optional[str] = field(
        default_factory=lambda: _get_clean_env("LLM_API_KEY") or _get_clean_env("OPENAI_API_KEY")
    )
    temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.1")))
    complex_model: str = field(default_factory=lambda: os.getenv("LLM_COMPLEX_MODEL", "gpt-5.4"))
    system_prompt: str = field(default_factory=_load_system_prompt)

    @property
    def model_identifier(self) -> str:
        """Get model identifier in provider:model format.

        Used for simple Agent() instantiation when not using custom provider.
        """
        return f"{self.provider}:{self.model}"

    def create_model(self) -> Union[str, "OpenAIModel"]:  # noqa: F821
        """Create PydanticAI model with proper provider configuration.

        Returns OpenAIModel with custom provider if LLM_BASE_URL is set,
        otherwise returns model_identifier string for default OpenAI behavior.

        This method enables seamless support for:
        - Chutes.ai (Bittensor decentralized AI)
        - Ollama (local models)
        - Any OpenAI-compatible API

        Returns:
            Either a model identifier string or OpenAIModel instance.
        """
        # If custom base_url is set, use OpenAIProvider with that URL
        if self.base_url:
            from openai import AsyncOpenAI
            from pydantic_ai.models.openai import OpenAIModel
            from pydantic_ai.providers.openai import OpenAIProvider

            client = AsyncOpenAI(
                base_url=self.base_url,
                api_key=self.api_key or "api-key-not-set",
                **_get_openrouter_kwargs(self.base_url),
            )
            provider = OpenAIProvider(openai_client=client)
            profile = _get_openrouter_profile(self.base_url)
            return OpenAIModel(self.model, provider=provider, profile=profile)

        # Otherwise, return model identifier for default behavior
        return self.model_identifier


@dataclass(frozen=True)
class EmbeddingConfig:
    """Embedding model configuration with multi-provider support.

    Supports OpenAI, Chutes.ai, Ollama, and any OpenAI-compatible API.

    Environment Variables:
        EMBEDDING_MODEL: Model name (default: "text-embedding-3-small")
        EMBEDDING_BASE_URL: Custom API base URL for OpenAI-compatible APIs
        EMBEDDING_API_KEY: API key (falls back to LLM_API_KEY, then OPENAI_API_KEY)
        EMBEDDING_BATCH_SIZE: Batch size for processing (default: 100)
        EMBEDDING_MAX_RETRIES: Max retry attempts (default: 3)
        EMBEDDING_RETRY_DELAY: Delay between retries in seconds (default: 1.0)
        EMBEDDING_CACHE_MAX_SIZE: Max cache entries (default: 1000)
        EMBEDDING_TOKENIZER_MODEL: Tokenizer for chunking (default: "sentence-transformers/all-MiniLM-L6-v2")

    Example - OpenAI-compatible embeddings endpoint:
        EMBEDDING_BASE_URL=https://my-endpoint.example.com/v1
        EMBEDDING_MODEL=your-embedding-model
        EMBEDDING_API_KEY=your-api-key
    """

    model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    )
    base_url: Optional[str] = field(default_factory=lambda: os.getenv("EMBEDDING_BASE_URL"))
    api_key: Optional[str] = field(
        default_factory=lambda: (
            _get_clean_env("EMBEDDING_API_KEY")
            or _get_clean_env("LLM_API_KEY")
            or _get_clean_env("OPENAI_API_KEY")
        )
    )
    batch_size: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_BATCH_SIZE", "100")))
    max_retries: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_MAX_RETRIES", "3")))
    retry_delay: float = field(
        default_factory=lambda: float(os.getenv("EMBEDDING_RETRY_DELAY", "1.0"))
    )
    cache_max_size: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_CACHE_MAX_SIZE", "1000"))
    )
    tokenizer_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_TOKENIZER_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )


@dataclass(frozen=True)
class DatabaseConfig:
    """Database connection pool configuration.

    Environment Variables:
        DB_POOL_MIN_SIZE: Minimum pool connections (default: 1)
        DB_POOL_MAX_SIZE: Maximum pool connections (default: 5)
        DB_COMMAND_TIMEOUT: Command timeout in seconds (default: 60)
        DB_CONNECTION_TIMEOUT: Connection timeout in seconds (default: 30)
    """

    pool_min_size: int = field(default_factory=lambda: int(os.getenv("DB_POOL_MIN_SIZE", "1")))
    pool_max_size: int = field(default_factory=lambda: int(os.getenv("DB_POOL_MAX_SIZE", "5")))
    command_timeout: int = field(default_factory=lambda: int(os.getenv("DB_COMMAND_TIMEOUT", "60")))
    connection_timeout: int = field(
        default_factory=lambda: int(os.getenv("DB_CONNECTION_TIMEOUT", "30"))
    )


@dataclass(frozen=True)
class ChunkingConfig:
    """Document chunking configuration.

    Environment Variables:
        CHUNK_SIZE: Target chunk size in characters (default: 1000)
        CHUNK_OVERLAP: Overlap between chunks (default: 200)
        CHUNK_MAX_SIZE: Maximum chunk size (default: 2000)
        CHUNK_MIN_SIZE: Minimum chunk size (default: 100)
        CHUNK_MAX_TOKENS: Maximum tokens per chunk (default: 512)
    """

    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "1000")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "200")))
    max_chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_MAX_SIZE", "2000")))
    min_chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_MIN_SIZE", "100")))
    max_tokens: int = field(default_factory=lambda: int(os.getenv("CHUNK_MAX_TOKENS", "512")))


@dataclass(frozen=True)
class SearchConfig:
    """RAG search configuration.

    Environment Variables:
        SEARCH_DEFAULT_LIMIT: Default number of results (default: 8)
        SEARCH_MAX_LIMIT: Maximum allowed results (default: 100)
        MAX_TOOL_CALLS_PER_TURN: Cap on tool calls (searches) per agent turn (default: 4)
        SEARCH_SIMILARITY_THRESHOLD: Minimum similarity score (default: 0.30)
        OUT_OF_SCOPE_THRESHOLD: If the best relevance score is below this, the question is
            treated as out of scope (default: 0.30)
        OUT_OF_SCOPE_MIN_SIMILARITY: With the reranker on, out of scope also requires the best
            cosine similarity to be below this (default: 0.30)
        RERANK_CANDIDATE_THRESHOLD: With the reranker on, SQL similarity pre-filter (default: 0.30)
        MAX_CHUNKS_PER_DOCUMENT: Maximum chunks to retrieve per document (default: 5)
        RRF_K: Reciprocal Rank Fusion k parameter (default: 50, lower = more weight to top results)
        FTS_LANGUAGE: PostgreSQL text-search configuration of the full-text arm, e.g. english
            (default: french; the full-text index must be built for the same configuration)
        EXCLUDE_TOC: Exclude Table of Contents chunks from search (default: true)
        TITLE_RERANK_ENABLED: Enable title-based re-ranking (default: true)
        TITLE_RERANK_BOOST: Max boost factor for title matches (default: 0.15)
        TITLE_RERANK_CLASSIFIERS: Comma-separated classifiers for keyword extraction (default: "type,classe,categorie,niveau,phase,etape,version")
        QUERY_EXPANSION_ENABLED: Enable LLM-based query expansion for vocabulary mismatch (default: true)

    Also configurable here: the cross-encoder reranker (RERANKER_ENABLED, RERANKER_TYPE,
    RERANKER_MODEL, RERANKER_TOP_K, RERANKER_CANDIDATES, RERANK_THRESHOLD, ...), enabled by
    default with the local FlashRank backend.
    Title-based re-ranking boosts documents whose titles match query keywords.
    Query expansion uses a fast LLM call to add domain-specific synonyms before search.
    """

    # Reduced from 30 to 8 - industry recommends 3-10 for quality focus
    # Fewer chunks = less noise, more focused context for LLM
    default_limit: int = field(default_factory=lambda: int(os.getenv("SEARCH_DEFAULT_LIMIT", "8")))
    # Cap on tool calls (searches) per agent turn, enforced with PydanticAI usage limits
    max_tool_calls_per_turn: int = field(
        default_factory=lambda: int(os.getenv("MAX_TOOL_CALLS_PER_TURN", "4"))
    )
    max_limit: int = field(default_factory=lambda: int(os.getenv("SEARCH_MAX_LIMIT", "100")))
    # 0.30: on the demo benchmark 0.50 left 11 of 34 answerable queries with no vector
    # candidate. Tuned on that same benchmark (no held-out set): re-check on your own corpus
    similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("SEARCH_SIMILARITY_THRESHOLD", "0.30"))
    )
    # Threshold for detecting out-of-scope questions: the tool returns an OUT OF SCOPE refusal
    # if the best cosine similarity (no reranker) or the best rerank score (reranker, see
    # out_of_scope_min_similarity) is below this
    out_of_scope_threshold: float = field(
        default_factory=lambda: float(os.getenv("OUT_OF_SCOPE_THRESHOLD", "0.30"))
    )
    # With the cross-encoder on, a search is out of scope only if BOTH signals reject it: best
    # rerank score < OUT_OF_SCOPE_THRESHOLD and best cosine similarity < this floor. The scores
    # have different scales, so neither threshold is applied to the other score.
    out_of_scope_min_similarity: float = field(
        default_factory=lambda: float(os.getenv("OUT_OF_SCOPE_MIN_SIMILARITY", "0.30"))
    )
    # With the cross-encoder on, the SQL pre-filter is relaxed to this cosine value (never above
    # SEARCH_SIMILARITY_THRESHOLD) so the cross-encoder, not the pre-filter, judges candidates
    rerank_candidate_threshold: float = field(
        default_factory=lambda: float(os.getenv("RERANK_CANDIDATE_THRESHOLD", "0.30"))
    )
    max_chunks_per_document: int = field(
        default_factory=lambda: int(os.getenv("MAX_CHUNKS_PER_DOCUMENT", "5"))
    )
    rrf_k: int = field(default_factory=lambda: int(os.getenv("RRF_K", "50")))
    fts_language: str = field(default_factory=lambda: os.getenv("FTS_LANGUAGE", "french"))
    exclude_toc: bool = field(
        default_factory=lambda: os.getenv("EXCLUDE_TOC", "true").lower() == "true"
    )
    # Title-based re-ranking configuration
    title_rerank_enabled: bool = field(
        default_factory=lambda: os.getenv("TITLE_RERANK_ENABLED", "true").lower() == "true"
    )
    title_rerank_boost: float = field(
        default_factory=lambda: float(os.getenv("TITLE_RERANK_BOOST", "0.15"))
    )
    title_rerank_classifiers: List[str] = field(
        default_factory=lambda: os.getenv(
            "TITLE_RERANK_CLASSIFIERS", "type,classe,categorie,niveau,phase,etape,version"
        ).split(",")
    )
    # Query expansion - uses LLM to add synonyms for vocabulary mismatch
    # Can use cheaper models like Qwen via OpenRouter for cost optimization
    query_expansion_enabled: bool = field(
        default_factory=lambda: os.getenv("QUERY_EXPANSION_ENABLED", "true").lower() == "true"
    )
    query_expansion_model: str = field(
        default_factory=lambda: os.getenv("QUERY_EXPANSION_MODEL", "gpt-5.4-mini")
    )
    query_expansion_base_url: Optional[str] = field(
        default_factory=lambda: os.getenv("QUERY_EXPANSION_BASE_URL")
    )
    query_expansion_api_key: Optional[str] = field(
        default_factory=lambda: (
            _get_clean_env("QUERY_EXPANSION_API_KEY")
            or _get_clean_env("LLM_API_KEY")
            or _get_clean_env("OPENAI_API_KEY")
        )
    )
    # Cross-encoder reranker configuration. OFF by default: on the English demo benchmark
    # (34 in-scope queries, same retrieved set) the default FlashRank MultiBERT model ranks worse
    # than hybrid RRF alone (MRR -0.23, NDCG@10 -0.16, paired 95% CIs exclude 0), and the
    # English-only MiniLM is not distinguishable from RRF (MRR +0.06, CI [-0.02, +0.16]).
    # Nothing here was measured on French. Turn on with RERANKER_ENABLED=true and re-measure
    # (make eval-ablation) on your own corpus first.
    reranker_enabled: bool = field(
        default_factory=lambda: os.getenv("RERANKER_ENABLED", "false").lower() == "true"
    )
    # One model setting for every backend; empty = the backend default (reranker.DEFAULT_MODELS):
    # flashrank ms-marco-MultiBERT-L-12 (multilingual, the only French-capable FlashRank model),
    # bge BAAI/bge-reranker-v2-m3, jina jina-reranker-v2-base-multilingual. Other FlashRank names,
    # e.g. ms-marco-MiniLM-L-12-v2 (English only), are accepted; an unknown name raises an error.
    reranker_model: str = field(default_factory=lambda: os.getenv("RERANKER_MODEL", "").strip())
    reranker_top_k: int = field(default_factory=lambda: int(os.getenv("RERANKER_TOP_K", "10")))
    reranker_batch_size: int = field(
        default_factory=lambda: int(os.getenv("RERANKER_BATCH_SIZE", "32"))
    )
    reranker_fallback_enabled: bool = field(
        default_factory=lambda: os.getenv("RERANKER_FALLBACK_ENABLED", "true").lower() == "true"
    )
    # Minimum rerank score threshold - documents below this are filtered out
    # Set to 0.0 to let reranker rank without filtering — relative ordering still helps.
    # FlashRank/Jina scores for French content are often compressed (0.04-0.15 range),
    # so any positive threshold risks filtering relevant results.
    rerank_threshold: float = field(
        default_factory=lambda: float(os.getenv("RERANK_THRESHOLD", "0.0"))
    )
    # Number of hybrid search candidates to send to cross-encoder
    # Higher = better recall but slower. Trade-off: 15 ~7s, 20 ~10s, 30 ~23s on CPU.
    reranker_candidates: int = field(
        default_factory=lambda: int(os.getenv("RERANKER_CANDIDATES", "10"))
    )
    # Reranker type: "flashrank" (fast, CPU), "bge" (local, highest quality) or "jina" (API)
    # FlashRank is ~10x faster than BGE on CPU (100-200ms vs 800-1500ms)
    reranker_type: str = field(default_factory=lambda: os.getenv("RERANKER_TYPE", "flashrank"))
    # API key for cloud reranker services (Jina AI)
    reranker_api_key: Optional[str] = field(default_factory=lambda: _get_clean_env("JINA_API_KEY"))


@dataclass(frozen=True)
class ContextualRetrievalConfig:
    """Contextual retrieval configuration (Anthropic-style chunk enrichment).

    Based on Anthropic's contextual retrieval paper showing +35% retrieval accuracy.
    Adds LLM-generated context to each chunk during ingestion.

    Can use cheaper models like Qwen 2.5 via OpenRouter for cost optimization
    (high volume, lower quality requirements than main agent).

    Environment Variables:
        CONTEXTUAL_RETRIEVAL_ENABLED: Enable contextual retrieval (default: false)
        CONTEXTUAL_RETRIEVAL_MODEL: LLM model for context generation (default: gpt-5.4-mini)
        CONTEXTUAL_RETRIEVAL_BASE_URL: Custom API base URL (e.g., OpenRouter)
        CONTEXTUAL_RETRIEVAL_API_KEY: API key for custom provider
        CONTEXTUAL_RETRIEVAL_MAX_TOKENS: Max tokens for context (default: 150)
        CONTEXTUAL_RETRIEVAL_BATCH_SIZE: Parallel chunk processing (default: 5)
        CONTEXTUAL_RETRIEVAL_DOCUMENT_TRUNCATE: Max document chars in prompt (default: 30000)

    Example - Using Qwen 2.5 via OpenRouter:
        CONTEXTUAL_RETRIEVAL_MODEL=qwen/qwen-2.5-7b-instruct
        CONTEXTUAL_RETRIEVAL_BASE_URL=https://openrouter.ai/api/v1
        CONTEXTUAL_RETRIEVAL_API_KEY=your-openrouter-key
    """

    enabled: bool = field(
        default_factory=lambda: os.getenv("CONTEXTUAL_RETRIEVAL_ENABLED", "false").lower() == "true"
    )
    model: str = field(
        default_factory=lambda: os.getenv("CONTEXTUAL_RETRIEVAL_MODEL", "gpt-5.4-mini")
    )
    base_url: Optional[str] = field(
        default_factory=lambda: os.getenv("CONTEXTUAL_RETRIEVAL_BASE_URL")
    )
    api_key: Optional[str] = field(
        default_factory=lambda: (
            _get_clean_env("CONTEXTUAL_RETRIEVAL_API_KEY")
            or _get_clean_env("LLM_API_KEY")
            or _get_clean_env("OPENAI_API_KEY")
        )
    )
    max_tokens: int = field(
        default_factory=lambda: int(os.getenv("CONTEXTUAL_RETRIEVAL_MAX_TOKENS", "150"))
    )
    temperature: float = field(
        default_factory=lambda: float(os.getenv("CONTEXTUAL_RETRIEVAL_TEMPERATURE", "0.0"))
    )
    batch_size: int = field(
        default_factory=lambda: int(os.getenv("CONTEXTUAL_RETRIEVAL_BATCH_SIZE", "5"))
    )
    document_truncate_chars: int = field(
        default_factory=lambda: int(os.getenv("CONTEXTUAL_RETRIEVAL_DOCUMENT_TRUNCATE", "30000"))
    )


@dataclass(frozen=True)
class ImageProcessingSettings:
    """Image processing configuration for ingestion.

    Controls how images are processed during document ingestion,
    including size filtering, contextual enrichment behavior, and backend selection.

    Environment Variables:
        MIN_IMAGE_AREA: Minimum image area in pixels² (default: 120000 ~= 350x350)
            Area-based filtering catches thin banners/sidebars that pass dimension checks.
        MIN_IMAGE_WIDTH: Minimum image width in pixels (default: 400, used for logging only)
        MIN_IMAGE_HEIGHT: Minimum image height in pixels (default: 400, used for logging only)
        SKIP_IMAGE_CONTEXT_ENRICHMENT: Skip contextual enrichment for image descriptions (default: true)
        IMAGE_DESCRIPTION_BACKEND: Backend for image descriptions (default: "openai")
            - "gemini": Google Gemini API (recommended - 5x higher rate limits than OpenAI)
            - "granite": Local Granite Vision VLM (no rate limits, ~2.8GB model download)
            - "openai": OpenAI GPT-5.4-mini API (subject to 200k TPM rate limits)
            - "disabled": Skip image descriptions entirely
        IMAGE_DESCRIPTION_CONCURRENCY: Max concurrent image description API calls (default: 1)
            Sequential processing (1) recommended to avoid rate limits on free tier.
        IMAGE_DESCRIPTION_TIMEOUT: Timeout per image description in seconds (default: 60)
        IMAGE_DESCRIPTION_MAX_RETRIES: Max retry attempts on rate limit (default: 3)
        IMAGE_DESCRIPTION_RETRY_DELAY: Base delay between retries in seconds (default: 10.0)
            Uses exponential backoff: 10s, 20s, 40s for Gemini free tier rate limits.
        IMAGE_DESCRIPTION_DELAY_MS: Inter-image delay in milliseconds for rate protection (default: 0)
        IMAGE_DESCRIPTION_SAVE_ENABLED: Persist image descriptions to disk (default: false)
        IMAGE_DESCRIPTION_SAVE_DIR: Output directory for saved descriptions (default: "data/processed/docs")
        IMAGE_DESCRIPTION_SAVE_INCLUDE_ANNOTATIONS: Include annotations in content.md (default: true)
        IMAGE_DESCRIPTION_SAVE_TIMESTAMPED: Create run_YYYYMMDD_HHMMSS subdir (default: true)
        GEMINI_API_KEY: API key for Gemini backend (get at https://aistudio.google.com/app/apikey)
        GEMINI_MODEL: Gemini model for image description (default: "gemini-2.0-flash")

    Note:
        - Gemini backend has 1M TPM (5x OpenAI's 200k), lower cost ($0.10 vs $0.15/1M)
        - Granite backend uses Docling's built-in granite_picture_description
        - Automatic hardware detection (MPS on Mac, CUDA on GPU systems)
        - First run downloads ~2.8GB model from HuggingFace
        - OpenAI backend still available for French descriptions (with rate limiting)
        - Area filtering removes small/thin images (icons, logos, banners) before processing
    """

    min_area: int = field(default_factory=lambda: int(os.getenv("MIN_IMAGE_AREA", "120000")))
    min_width: int = field(default_factory=lambda: int(os.getenv("MIN_IMAGE_WIDTH", "400")))
    min_height: int = field(default_factory=lambda: int(os.getenv("MIN_IMAGE_HEIGHT", "400")))
    skip_contextual_enrichment: bool = field(
        default_factory=lambda: os.getenv("SKIP_IMAGE_CONTEXT_ENRICHMENT", "true").lower() == "true"
    )
    # Backend selection for image descriptions
    description_backend: str = field(
        default_factory=lambda: os.getenv("IMAGE_DESCRIPTION_BACKEND", "openai")
    )
    # Rate limiting for API backends (OpenAI, Gemini)
    description_concurrency: int = field(
        default_factory=lambda: int(os.getenv("IMAGE_DESCRIPTION_CONCURRENCY", "1"))
    )
    description_timeout: int = field(
        default_factory=lambda: int(os.getenv("IMAGE_DESCRIPTION_TIMEOUT", "60"))
    )
    description_max_retries: int = field(
        default_factory=lambda: int(os.getenv("IMAGE_DESCRIPTION_MAX_RETRIES", "3"))
    )
    description_retry_delay: float = field(
        default_factory=lambda: float(os.getenv("IMAGE_DESCRIPTION_RETRY_DELAY", "10.0"))
    )
    # Inter-image delay for rate limit protection (milliseconds)
    description_delay_ms: int = field(
        default_factory=lambda: int(os.getenv("IMAGE_DESCRIPTION_DELAY_MS", "0"))
    )
    # Persist image descriptions and artifacts
    description_save_enabled: bool = field(
        default_factory=lambda: os.getenv("IMAGE_DESCRIPTION_SAVE_ENABLED", "false").lower()
        == "true"
    )
    description_save_dir: str = field(
        default_factory=lambda: os.getenv("IMAGE_DESCRIPTION_SAVE_DIR", "data/processed/docs")
    )
    description_save_include_annotations: bool = field(
        default_factory=lambda: os.getenv(
            "IMAGE_DESCRIPTION_SAVE_INCLUDE_ANNOTATIONS", "true"
        ).lower()
        == "true"
    )
    description_save_timestamped: bool = field(
        default_factory=lambda: os.getenv("IMAGE_DESCRIPTION_SAVE_TIMESTAMPED", "true").lower()
        == "true"
    )
    # Gemini API configuration (recommended for high-volume image processing)
    gemini_api_key: Optional[str] = field(default_factory=lambda: _get_clean_env("GEMINI_API_KEY"))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))


@dataclass(frozen=True)
class SemanticCacheConfig:
    """Semantic query cache configuration.

    Uses pgvector for similarity-based cache lookups to avoid
    redundant LLM calls for semantically similar queries.

    Environment Variables:
        SEMANTIC_CACHE_ENABLED: Enable semantic caching (default: false)
        SEMANTIC_CACHE_THRESHOLD: Similarity threshold for cache hits (default: 0.94)
        SEMANTIC_CACHE_TTL_HOURS: Cache entry TTL in hours (default: 24)
        SEMANTIC_CACHE_MAX_ENTRIES: Maximum cache entries (default: 10000)
    """

    enabled: bool = field(
        default_factory=lambda: os.getenv("SEMANTIC_CACHE_ENABLED", "false").lower() == "true"
    )
    similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.94"))
    )
    ttl_hours: int = field(default_factory=lambda: int(os.getenv("SEMANTIC_CACHE_TTL_HOURS", "24")))
    max_entries: int = field(
        default_factory=lambda: int(os.getenv("SEMANTIC_CACHE_MAX_ENTRIES", "10000"))
    )


@dataclass(frozen=True)
class APIConfig:
    """API server configuration.

    Environment Variables:
        API_HOST: Server host (default: "0.0.0.0")
        API_PORT: Server port (default: 8000)
        SLOW_REQUEST_THRESHOLD_MS: Slow request logging threshold (default: 500)
        CORS_ORIGINS: Comma-separated allowed origins
    """

    host: str = field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("API_PORT", "8000")))
    slow_request_threshold_ms: float = field(
        default_factory=lambda: float(os.getenv("SLOW_REQUEST_THRESHOLD_MS", "500"))
    )
    cors_origins: List[str] = field(
        default_factory=lambda: os.getenv(
            "CORS_ORIGINS",
            "http://localhost:3000,http://localhost:3001,http://127.0.0.1:3000",
        ).split(",")
    )


# ============================================================================
# EXTERNAL TOOL INTEGRATIONS (imported from tools.py)
# ============================================================================
from packages.config.tools import WeatherToolConfig  # noqa: E402


@dataclass(frozen=True)
class Settings:
    """Main application settings aggregating all domain configs.

    Usage:
        from packages.config import settings

        # LLM configuration (supports Chutes.ai, Ollama, etc.)
        agent = Agent(settings.llm.create_model())

        # Other configs
        batch_size = settings.embedding.batch_size
        pool_size = settings.database.pool_max_size
        weather_config = settings.weather.base_url
    """

    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    api: APIConfig = field(default_factory=APIConfig)
    contextual_retrieval: ContextualRetrievalConfig = field(
        default_factory=ContextualRetrievalConfig
    )
    semantic_cache: SemanticCacheConfig = field(default_factory=SemanticCacheConfig)
    image_processing: ImageProcessingSettings = field(default_factory=ImageProcessingSettings)
    weather: WeatherToolConfig = field(default_factory=WeatherToolConfig)

    # RAG agent tool configuration
    # Environment Variable: ENABLED_TOOLS - JSON array of tool names (e.g., '["weather"]')
    # None = all tools, [] = search only, ["weather"] = search + weather
    enabled_tools: Optional[List[str]] = field(
        default_factory=lambda: (
            None
            if not os.getenv("ENABLED_TOOLS")
            else __import__("json").loads(os.getenv("ENABLED_TOOLS"))
        )
    )


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings singleton.

    Settings are loaded once and cached for the lifetime of the application.
    To reload settings, clear the cache: get_settings.cache_clear()
    """
    return Settings()


# Convenience export - import as: from packages.config import settings
settings = get_settings()

# Export all config classes for type hints
__all__ = [
    "Settings",
    "LLMConfig",
    "EmbeddingConfig",
    "DatabaseConfig",
    "ChunkingConfig",
    "SearchConfig",
    "APIConfig",
    "ContextualRetrievalConfig",
    "SemanticCacheConfig",
    "ImageProcessingSettings",
    "WeatherToolConfig",
    "get_settings",
    "settings",
    "PROJECT_ROOT",
    "_get_openrouter_kwargs",
    "_get_openrouter_profile",
]
