"""Several searches in one turn: stable citation numbers and per-query embeddings."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic_ai import RunContext

from packages.core.agent import get_last_sources
from packages.core.tools.search_knowledge_base import search_knowledge_base
from packages.core.types import RAGContext


def _chunk(chunk_id: str, similarity: float = 0.9) -> dict:
    return {
        "chunk_id": chunk_id,
        "similarity": similarity,
        "content": f"content {chunk_id}",
        "document_title": f"Doc {chunk_id}",
        "document_source": f"{chunk_id}.md",
        "document_metadata": {},
        "metadata": {},
    }


def _ctx(*searches: list[dict]) -> tuple[RunContext, RAGContext]:
    """Context whose successive hybrid_search calls return `searches` in order."""
    rag_ctx = RAGContext(db_client=MagicMock(), embedder=MagicMock())
    rag_ctx.embedder.embed_query = AsyncMock(side_effect=lambda q: [float(len(q))])
    rag_ctx.db_client.hybrid_search = AsyncMock(side_effect=list(searches))
    run_ctx = MagicMock(spec=RunContext)
    run_ctx.deps = rag_ctx
    return run_ctx, rag_ctx


@pytest.fixture(autouse=True)
def tool_settings():
    with patch("packages.core.tools.search_knowledge_base.settings") as s:
        s.search.default_limit = 8
        s.search.similarity_threshold = 0.5
        s.search.out_of_scope_threshold = 0.5
        s.search.exclude_toc = True
        s.search.rrf_k = 50
        s.search.reranker_enabled = False
        s.search.title_rerank_enabled = False
        s.search.query_expansion_enabled = False
        yield s


async def test_citation_numbers_are_stable_across_searches():
    run_ctx, rag_ctx = _ctx([_chunk("a"), _chunk("b")], [_chunk("b"), _chunk("c")])

    first = await search_knowledge_base(run_ctx, "first")
    second = await search_knowledge_base(run_ctx, "second")

    assert '[1] Source: "Doc a"' in first and '[2] Source: "Doc b"' in first
    # "b" keeps its number, the new chunk "c" continues the numbering
    assert '[2] Source: "Doc b"' in second and '[3] Source: "Doc c"' in second
    assert "[1]" not in second
    assert [s["title"] for s in rag_ctx.last_search_sources] == ["Doc a", "Doc b", "Doc c"]


async def test_chunks_without_id_are_deduplicated_by_source_and_content():
    row = {k: v for k, v in _chunk("a").items() if k != "chunk_id"}
    run_ctx, rag_ctx = _ctx([row], [dict(row)])

    await search_knowledge_base(run_ctx, "first")
    second = await search_knowledge_base(run_ctx, "second")

    assert len(rag_ctx.last_search_sources) == 1
    assert "[1] Source" in second


async def test_out_of_scope_search_adds_no_sources():
    run_ctx, rag_ctx = _ctx([_chunk("a")], [_chunk("z", similarity=0.2)])

    await search_knowledge_base(run_ctx, "first")
    second = await search_knowledge_base(run_ctx, "second")

    assert "OUT OF SCOPE" in second
    assert len(rag_ctx.last_search_sources) == 1


async def test_get_last_sources_resets_numbering():
    run_ctx, rag_ctx = _ctx([_chunk("a")], [_chunk("b")])

    await search_knowledge_base(run_ctx, "first")
    assert len(get_last_sources(rag_ctx)) == 1
    second = await search_knowledge_base(run_ctx, "second")

    assert '[1] Source: "Doc b"' in second


async def test_precomputed_embedding_is_used_for_the_identical_first_query_only():
    run_ctx, rag_ctx = _ctx([_chunk("a")], [_chunk("b")])
    rag_ctx.precomputed_embedding = [42.0]
    rag_ctx.precomputed_embedding_query = "user question"

    await search_knowledge_base(run_ctx, "user question")
    first_embedding = rag_ctx.db_client.hybrid_search.call_args.kwargs["query_embedding"]
    await search_knowledge_base(run_ctx, "reformulated question")
    second_embedding = rag_ctx.db_client.hybrid_search.call_args.kwargs["query_embedding"]

    assert first_embedding == [42.0]
    assert second_embedding == [float(len("reformulated question"))]
    rag_ctx.embedder.embed_query.assert_awaited_once_with("reformulated question")
    assert rag_ctx.precomputed_embedding is None


async def test_precomputed_embedding_is_not_used_for_a_reformulated_first_query():
    run_ctx, rag_ctx = _ctx([_chunk("a")])
    rag_ctx.precomputed_embedding = [42.0]
    rag_ctx.precomputed_embedding_query = "user question"

    await search_knowledge_base(run_ctx, "something else")

    rag_ctx.embedder.embed_query.assert_awaited_once_with("something else")
    assert rag_ctx.precomputed_embedding is None
