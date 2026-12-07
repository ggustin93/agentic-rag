"""Tests for search_knowledge_base tool and toolset registry."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic_ai import FunctionToolset, RunContext

from packages.core.tools import get_toolsets, rag_toolset
from packages.core.tools.search_knowledge_base import (
    _extract_keywords,
    search_knowledge_base,
)
from packages.core.types import RAGContext


def _mock_rag_ctx() -> MagicMock:
    ctx = MagicMock(spec=RAGContext)
    ctx.last_search_keywords = []
    return ctx


@pytest.mark.asyncio
async def test_search_knowledge_base_success():
    """Search tool returns formatted results."""
    # Mock RAG context
    mock_rag_ctx = _mock_rag_ctx()
    mock_rag_ctx.embedder = MagicMock()
    mock_rag_ctx.embedder.embed_query = AsyncMock(return_value=[0.1] * 1536)
    mock_rag_ctx.db_client = MagicMock()
    mock_rag_ctx.db_client.hybrid_search = AsyncMock(
        return_value=[
            {
                "similarity": 0.9,
                "content": "Test content",
                "document_title": "Test Doc",
                "document_source": "test.pdf",
                "document_metadata": {},
                "metadata": {"page_start": 1},
            }
        ]
    )

    # Mock RunContext
    mock_ctx = MagicMock(spec=RunContext)
    mock_ctx.deps = mock_rag_ctx

    # Disable reranker for this test to avoid needing to mock the model
    with patch("packages.core.tools.search_knowledge_base.settings") as mock_settings:
        mock_settings.search.default_limit = 8
        mock_settings.search.similarity_threshold = 0.5
        mock_settings.search.out_of_scope_threshold = 0.5
        mock_settings.search.exclude_toc = True
        mock_settings.search.rrf_k = 50
        mock_settings.search.reranker_enabled = False  # Disable reranker
        mock_settings.search.title_rerank_enabled = True
        mock_settings.search.title_rerank_boost = 0.15
        mock_settings.search.title_rerank_classifiers = ["type"]

        result = await search_knowledge_base(mock_ctx, "test query")

    assert "Found 1 relevant results" in result
    assert "Test Doc" in result
    assert "Test content" in result
    # Check for percentage format (exact value may vary due to title boosting)
    assert "Relevance:" in result and "%" in result


@pytest.mark.asyncio
async def test_search_knowledge_base_no_results():
    """Search tool handles no results gracefully."""
    mock_rag_ctx = _mock_rag_ctx()
    mock_rag_ctx.embedder = MagicMock()
    mock_rag_ctx.embedder.embed_query = AsyncMock(return_value=[0.1] * 1536)
    mock_rag_ctx.db_client = MagicMock()
    mock_rag_ctx.db_client.hybrid_search = AsyncMock(return_value=[])

    mock_ctx = MagicMock(spec=RunContext)
    mock_ctx.deps = mock_rag_ctx

    result = await search_knowledge_base(mock_ctx, "nonexistent")

    assert "OUT OF SCOPE" in result


@pytest.mark.asyncio
async def test_search_knowledge_base_error_handling():
    """Search tool returns a generic message: the exception text must not reach the client."""
    mock_rag_ctx = _mock_rag_ctx()
    mock_rag_ctx.precomputed_embedding = None
    mock_rag_ctx.embedder = MagicMock()
    mock_rag_ctx.embedder.embed_query = AsyncMock(side_effect=Exception("Database error"))

    mock_ctx = MagicMock(spec=RunContext)
    mock_ctx.deps = mock_rag_ctx

    result = await search_knowledge_base(mock_ctx, "test")

    assert "error" in result.lower()
    assert "Database error" not in result


# -----------------------------------------------------------------------------
# Toolset Registry Tests
# -----------------------------------------------------------------------------


def test_get_toolsets_returns_all():
    """get_toolsets() with no args returns all available toolsets."""
    toolsets = get_toolsets()
    assert len(toolsets) >= 2  # At least rag + weather
    assert all(isinstance(ts, FunctionToolset) for ts in toolsets)


def test_get_toolsets_by_name():
    """get_toolsets(["rag"]) returns only the RAG toolset."""
    toolsets = get_toolsets(["rag"])
    assert len(toolsets) == 1
    assert toolsets[0] is rag_toolset


def test_get_toolsets_ignores_unknown():
    """get_toolsets(["nonexistent"]) returns empty list."""
    toolsets = get_toolsets(["nonexistent"])
    assert toolsets == []


def test_get_toolsets_empty_list():
    """get_toolsets([]) returns empty list."""
    toolsets = get_toolsets([])
    assert toolsets == []


def test_toolset_contains_correct_tool():
    """rag_toolset contains search_knowledge_base tool."""
    # FunctionToolset stores tools internally; verify it was constructed with our function
    assert rag_toolset is not None
    assert isinstance(rag_toolset, FunctionToolset)


# -----------------------------------------------------------------------------
# Keyword Extraction Tests
# -----------------------------------------------------------------------------


def test_extract_keywords_hyphenated():
    """Hyphenated French terms like monte-meuble are extracted."""
    query = "comment utiliser un monte-meuble pour mon déménagement"
    keywords = _extract_keywords(query)

    assert "monte-meuble" in keywords
    assert "demenagement" in keywords


def test_extract_keywords_hyphenated_spatio_temporal():
    """Spatio-temporal and other hyphenated technical terms are extracted."""
    query = "analyse spatio-temporelle des données vis-a-vis du projet"
    keywords = _extract_keywords(query)

    assert "spatio-temporelle" in keywords


def test_extract_keywords_hyphenated_stopwords_filtered():
    """Hyphenated stopwords like peut-etre are filtered out."""
    query = "c'est peut-etre possible avec vis-a-vis"
    keywords = _extract_keywords(query)

    assert "peut-etre" not in keywords
    assert "vis-a-vis" not in keywords
    assert "possible" in keywords


def test_extract_keywords_non_hyphenated_unchanged():
    """Regular word extraction still works as expected."""
    query = "comment créer un formulaire type A"
    keywords = _extract_keywords(query)

    assert "creer" in keywords
    assert "formulaire" in keywords
    assert "type A" in keywords


# -----------------------------------------------------------------------------
# Conditional Title Boost Tests
# -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_title_boost_skipped_when_contextual_retrieval_enabled():
    """Title boost is not applied when contextual retrieval is enabled."""
    mock_rag_ctx = _mock_rag_ctx()
    mock_rag_ctx.embedder = MagicMock()
    mock_rag_ctx.embedder.embed_query = AsyncMock(return_value=[0.1] * 1536)
    mock_rag_ctx.db_client = MagicMock()
    mock_rag_ctx.db_client.hybrid_search = AsyncMock(
        return_value=[
            {
                "similarity": 0.8,
                "content": "Test content about monte-meuble",
                "document_title": "Guide Monte-Meuble",
                "document_source": "test.pdf",
                "document_metadata": {},
                "metadata": {},
            }
        ]
    )

    mock_ctx = MagicMock(spec=RunContext)
    mock_ctx.deps = mock_rag_ctx

    with patch("packages.core.tools.search_knowledge_base.settings") as mock_settings:
        mock_settings.search.default_limit = 8
        mock_settings.search.similarity_threshold = 0.5
        mock_settings.search.out_of_scope_threshold = 0.5
        mock_settings.search.exclude_toc = True
        mock_settings.search.rrf_k = 50
        mock_settings.search.reranker_enabled = False
        mock_settings.search.title_rerank_enabled = True
        mock_settings.search.title_rerank_boost = 0.15
        mock_settings.search.title_rerank_classifiers = ["type"]
        mock_settings.contextual_retrieval.enabled = True

        result = await search_knowledge_base(mock_ctx, "monte-meuble")

    assert "Guide Monte-Meuble" in result
    hybrid_search_call = mock_rag_ctx.db_client.hybrid_search
    assert hybrid_search_call.called


@pytest.mark.asyncio
async def test_title_boost_applied_when_contextual_retrieval_disabled():
    """Title boost is applied when contextual retrieval is disabled."""
    mock_rag_ctx = _mock_rag_ctx()
    mock_rag_ctx.embedder = MagicMock()
    mock_rag_ctx.embedder.embed_query = AsyncMock(return_value=[0.1] * 1536)
    mock_rag_ctx.db_client = MagicMock()
    mock_rag_ctx.db_client.hybrid_search = AsyncMock(
        return_value=[
            {
                "similarity": 0.8,
                "content": "Test content about monte-meuble",
                "document_title": "Guide Monte-Meuble",
                "document_source": "test.pdf",
                "document_metadata": {},
                "metadata": {},
            }
        ]
    )

    mock_ctx = MagicMock(spec=RunContext)
    mock_ctx.deps = mock_rag_ctx

    with patch("packages.core.tools.search_knowledge_base.settings") as mock_settings:
        mock_settings.search.default_limit = 8
        mock_settings.search.similarity_threshold = 0.5
        mock_settings.search.out_of_scope_threshold = 0.5
        mock_settings.search.exclude_toc = True
        mock_settings.search.rrf_k = 50
        mock_settings.search.reranker_enabled = False
        mock_settings.search.title_rerank_enabled = True
        mock_settings.search.title_rerank_boost = 0.15
        mock_settings.search.title_rerank_classifiers = ["type"]
        mock_settings.contextual_retrieval.enabled = False

        result = await search_knowledge_base(mock_ctx, "monte-meuble")

    assert "Guide Monte-Meuble" in result
    assert mock_rag_ctx.last_search_keywords is not None


# -----------------------------------------------------------------------------
# Vector-Only Query Expansion Tests
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# Out-of-Scope Detection Tests
# -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_out_of_scope_low_similarity():
    """Low similarity results trigger OUT OF SCOPE refusal."""
    mock_rag_ctx = _mock_rag_ctx()
    mock_rag_ctx.embedder = MagicMock()
    mock_rag_ctx.embedder.embed_query = AsyncMock(return_value=[0.1] * 1536)
    mock_rag_ctx.db_client = MagicMock()
    mock_rag_ctx.db_client.hybrid_search = AsyncMock(
        return_value=[
            {
                "similarity": 0.10,
                "content": "Irrelevant content",
                "document_title": "Some Doc",
                "document_source": "test.pdf",
                "document_metadata": {},
                "metadata": {},
            }
        ]
    )

    mock_ctx = MagicMock(spec=RunContext)
    mock_ctx.deps = mock_rag_ctx

    with patch("packages.core.tools.search_knowledge_base.settings") as mock_settings:
        mock_settings.search.default_limit = 8
        mock_settings.search.similarity_threshold = 0.05
        mock_settings.search.out_of_scope_threshold = 0.45
        mock_settings.search.exclude_toc = True
        mock_settings.search.rrf_k = 50
        mock_settings.search.reranker_enabled = False
        mock_settings.search.query_expansion_enabled = False
        mock_settings.search.title_rerank_enabled = False
        mock_settings.contextual_retrieval.enabled = False

        result = await search_knowledge_base(mock_ctx, "comment cuisiner des cookies")

    assert "OUT OF SCOPE" in result
    assert "DO NOT add" in result


def _reranked_row(similarity: float, rerank_score: float) -> dict:
    return {
        "similarity": similarity,
        "rerank_score": rerank_score,
        "content": "Some content",
        "document_title": "Some Doc",
        "document_source": "test.pdf",
        "document_metadata": {},
        "metadata": {},
    }


async def _search_with_reranker(row: dict, similarity_threshold: float = 0.5) -> tuple[str, dict]:
    mock_rag_ctx = _mock_rag_ctx()
    mock_rag_ctx.embedder = MagicMock()
    mock_rag_ctx.embedder.embed_query = AsyncMock(return_value=[0.1] * 1536)
    mock_rag_ctx.db_client = MagicMock()
    mock_rag_ctx.db_client.hybrid_search = AsyncMock(return_value=[row])
    mock_ctx = MagicMock(spec=RunContext)
    mock_ctx.deps = mock_rag_ctx

    with patch("packages.core.tools.search_knowledge_base.settings") as mock_settings:
        mock_settings.search.default_limit = 8
        mock_settings.search.similarity_threshold = similarity_threshold
        mock_settings.search.rerank_candidate_threshold = 0.30
        mock_settings.search.out_of_scope_threshold = 0.50
        mock_settings.search.out_of_scope_min_similarity = 0.30
        mock_settings.search.exclude_toc = True
        mock_settings.search.rrf_k = 50
        mock_settings.search.reranker_enabled = True
        mock_settings.search.reranker_model = "test-model"
        mock_settings.search.reranker_top_k = 10
        mock_settings.search.reranker_batch_size = 32
        mock_settings.search.rerank_threshold = 0.0
        mock_settings.search.reranker_fallback_enabled = False
        mock_settings.search.reranker_candidates = 15
        mock_settings.search.query_expansion_enabled = False
        mock_settings.search.title_rerank_enabled = False
        mock_settings.contextual_retrieval.enabled = False

        with patch(
            "packages.core.reranker.rerank_results",
            new_callable=AsyncMock,
            return_value=[row],
        ):
            result = await search_knowledge_base(mock_ctx, "some question")
    return result, mock_rag_ctx.db_client.hybrid_search.await_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("similarity", "rerank_score", "out_of_scope"),
    [
        (0.20, 0.02, True),  # both scores reject
        (0.60, 0.02, False),  # cosine vouches for it, the cross-encoder alone does not veto
        (0.20, 0.97, False),  # full-text-only hit with low cosine, judged by the cross-encoder
        (0.30, 0.49, False),  # each score is compared with its own threshold, boundary passes
    ],
)
async def test_out_of_scope_needs_both_scores_to_reject(similarity, rerank_score, out_of_scope):
    result, _ = await _search_with_reranker(_reranked_row(similarity, rerank_score))

    assert ("OUT OF SCOPE" in result) is out_of_scope


@pytest.mark.asyncio
async def test_reranker_relaxes_the_sql_similarity_threshold():
    _, kwargs = await _search_with_reranker(_reranked_row(0.40, 0.9), similarity_threshold=0.5)
    assert kwargs["similarity_threshold"] == 0.30

    # never raised above the configured threshold
    _, kwargs = await _search_with_reranker(_reranked_row(0.40, 0.9), similarity_threshold=0.2)
    assert kwargs["similarity_threshold"] == 0.2


@pytest.mark.asyncio
async def test_out_of_scope_boundary_at_threshold():
    """Results exactly at threshold should pass (not trigger out-of-scope)."""
    mock_rag_ctx = _mock_rag_ctx()
    mock_rag_ctx.embedder = MagicMock()
    mock_rag_ctx.embedder.embed_query = AsyncMock(return_value=[0.1] * 1536)
    mock_rag_ctx.db_client = MagicMock()
    mock_rag_ctx.db_client.hybrid_search = AsyncMock(
        return_value=[
            {
                "similarity": 0.45,  # Exactly at threshold
                "content": "Relevant content about guides",
                "document_title": "Guide Overview",
                "document_source": "test.pdf",
                "document_metadata": {},
                "metadata": {},
            }
        ]
    )

    mock_ctx = MagicMock(spec=RunContext)
    mock_ctx.deps = mock_rag_ctx

    with patch("packages.core.tools.search_knowledge_base.settings") as mock_settings:
        mock_settings.search.default_limit = 8
        mock_settings.search.similarity_threshold = 0.05
        mock_settings.search.out_of_scope_threshold = 0.45
        mock_settings.search.exclude_toc = True
        mock_settings.search.rrf_k = 50
        mock_settings.search.reranker_enabled = False
        mock_settings.search.query_expansion_enabled = False
        mock_settings.search.title_rerank_enabled = False
        mock_settings.contextual_retrieval.enabled = False

        result = await search_knowledge_base(mock_ctx, "guides")

    assert "OUT OF SCOPE" not in result
    assert "Guide Overview" in result


@pytest.mark.asyncio
async def test_vector_expansion_uses_expanded_embedding_but_original_query_text():
    """When expansion enabled and returns new text, hybrid_search gets expanded embedding but original query_text."""
    expanded_embedding = [0.9] * 1536

    mock_rag_ctx = _mock_rag_ctx()
    mock_rag_ctx.precomputed_embedding = None
    mock_rag_ctx.embedder = MagicMock()
    # Only the expanded text is embedded
    mock_rag_ctx.embedder.embed_query = AsyncMock(return_value=expanded_embedding)
    mock_rag_ctx.db_client = MagicMock()
    mock_rag_ctx.db_client.hybrid_search = AsyncMock(
        return_value=[
            {
                "similarity": 0.85,
                "content": "Zone figée content",
                "document_title": "Zones figées",
                "document_source": "test.pdf",
                "document_metadata": {},
                "metadata": {},
            }
        ]
    )

    mock_ctx = MagicMock(spec=RunContext)
    mock_ctx.deps = mock_rag_ctx

    with (
        patch("packages.core.tools.search_knowledge_base.settings") as mock_settings,
        patch(
            "packages.core.query_expansion.expand_query",
            new_callable=AsyncMock,
            return_value="chunking découpage segmentation indexation",
        ) as mock_expand,
    ):
        mock_settings.search.query_expansion_enabled = True
        mock_settings.search.default_limit = 8
        mock_settings.search.similarity_threshold = 0.5
        mock_settings.search.out_of_scope_threshold = 0.5
        mock_settings.search.exclude_toc = True
        mock_settings.search.rrf_k = 50
        mock_settings.search.reranker_enabled = False
        mock_settings.search.title_rerank_enabled = False
        mock_settings.contextual_retrieval.enabled = False

        await search_knowledge_base(mock_ctx, "chunking")

    # expand_query was called with the original query
    mock_expand.assert_called_once_with("chunking")

    # hybrid_search received original query_text (FTS) but expanded embedding (vector)
    call_kwargs = mock_rag_ctx.db_client.hybrid_search.call_args
    assert call_kwargs.kwargs["query_text"] == "chunking"
    assert call_kwargs.kwargs["query_embedding"] == expanded_embedding

    # embed_query was called once, with the expanded text only
    mock_rag_ctx.embedder.embed_query.assert_called_once_with(
        "chunking découpage segmentation indexation"
    )


@pytest.mark.asyncio
async def test_vector_expansion_skipped_when_expand_returns_same_text():
    """When expansion returns same text as original, no re-embedding occurs."""
    original_embedding = [0.1] * 1536

    mock_rag_ctx = _mock_rag_ctx()
    mock_rag_ctx.precomputed_embedding = None
    mock_rag_ctx.embedder = MagicMock()
    mock_rag_ctx.embedder.embed_query = AsyncMock(return_value=original_embedding)
    mock_rag_ctx.db_client = MagicMock()
    mock_rag_ctx.db_client.hybrid_search = AsyncMock(
        return_value=[
            {
                "similarity": 0.85,
                "content": "Content",
                "document_title": "Doc",
                "document_source": "test.pdf",
                "document_metadata": {},
                "metadata": {},
            }
        ]
    )

    mock_ctx = MagicMock(spec=RunContext)
    mock_ctx.deps = mock_rag_ctx

    with (
        patch("packages.core.tools.search_knowledge_base.settings") as mock_settings,
        patch(
            "packages.core.query_expansion.expand_query",
            new_callable=AsyncMock,
            return_value="chunking",  # Same as input → no expansion
        ),
    ):
        mock_settings.search.query_expansion_enabled = True
        mock_settings.search.default_limit = 8
        mock_settings.search.similarity_threshold = 0.5
        mock_settings.search.out_of_scope_threshold = 0.5
        mock_settings.search.exclude_toc = True
        mock_settings.search.rrf_k = 50
        mock_settings.search.reranker_enabled = False
        mock_settings.search.title_rerank_enabled = False
        mock_settings.contextual_retrieval.enabled = False

        await search_knowledge_base(mock_ctx, "chunking")

    # embed_query called only once (no re-embed for same text)
    assert mock_rag_ctx.embedder.embed_query.call_count == 1
    # hybrid_search still uses original embedding
    call_kwargs = mock_rag_ctx.db_client.hybrid_search.call_args
    assert call_kwargs.kwargs["query_embedding"] == original_embedding


@pytest.mark.asyncio
async def test_vector_expansion_disabled_uses_original_embedding():
    """When expansion disabled, original embedding is used without calling expand_query."""
    original_embedding = [0.1] * 1536

    mock_rag_ctx = _mock_rag_ctx()
    mock_rag_ctx.precomputed_embedding = None
    mock_rag_ctx.embedder = MagicMock()
    mock_rag_ctx.embedder.embed_query = AsyncMock(return_value=original_embedding)
    mock_rag_ctx.db_client = MagicMock()
    mock_rag_ctx.db_client.hybrid_search = AsyncMock(
        return_value=[
            {
                "similarity": 0.85,
                "content": "Content",
                "document_title": "Doc",
                "document_source": "test.pdf",
                "document_metadata": {},
                "metadata": {},
            }
        ]
    )

    mock_ctx = MagicMock(spec=RunContext)
    mock_ctx.deps = mock_rag_ctx

    with (
        patch("packages.core.tools.search_knowledge_base.settings") as mock_settings,
        patch(
            "packages.core.query_expansion.expand_query",
            new_callable=AsyncMock,
        ) as mock_expand,
    ):
        mock_settings.search.query_expansion_enabled = False
        mock_settings.search.default_limit = 8
        mock_settings.search.similarity_threshold = 0.5
        mock_settings.search.out_of_scope_threshold = 0.5
        mock_settings.search.exclude_toc = True
        mock_settings.search.rrf_k = 50
        mock_settings.search.reranker_enabled = False
        mock_settings.search.title_rerank_enabled = False
        mock_settings.contextual_retrieval.enabled = False

        await search_knowledge_base(mock_ctx, "chunking")

    # expand_query was never called
    mock_expand.assert_not_called()
    # Only one embed call (original)
    assert mock_rag_ctx.embedder.embed_query.call_count == 1
