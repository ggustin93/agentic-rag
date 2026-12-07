"""Multi-step retrieval loop through stream_agent_response, with a scripted model.

The model is a PydanticAI FunctionModel driving the real search tool; only the database
and the embedder are mocked.
"""

import itertools
import os
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_ai import Agent
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "services", "api")
)
from app.core import rag_wrapper  # noqa: E402

from packages.core.agents import ensure_agents_registered, get_effective_config  # noqa: E402
from packages.core.tools.search_knowledge_base import search_knowledge_base  # noqa: E402
from packages.core.types import RAGContext  # noqa: E402

REFUSAL = "I could not find this information in the indexed documents."
_ids = itertools.count()


def _chunk(name: str, similarity: float = 0.9) -> dict:
    return {
        "chunk_id": name,
        "similarity": similarity,
        "content": f"content {name}",
        "document_title": f"Doc {name}",
        "document_source": f"{name}.md",
        "document_metadata": {},
        "metadata": {},
    }


def _search(*queries: str) -> dict:
    """Model output: one parallel batch of search_knowledge_base calls."""
    return {
        i: DeltaToolCall(
            name="search_knowledge_base",
            json_args=f'{{"query": "{q}"}}',
            tool_call_id=f"call-{next(_ids)}",
        )
        for i, q in enumerate(queries)
    }


def _tool_returns(messages) -> list[str]:
    return [p.content for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]


class _Switcher:
    current_agent_id = "rag"

    def __init__(self, agent):
        self.agent = agent

    def parse_agent_mention(self, message):
        return None, message

    def switch_to(self, _agent_id):
        return self.agent

    def get_current_config(self):
        return get_effective_config("rag")


async def _turn(script, db_results, cap=4, message="question"):
    """Run one turn. `db_results`: list of per-search rows, or a callable on query_text.

    Returns (events, rag_ctx, db_client).
    """
    ensure_agents_registered()
    rag_ctx = RAGContext(db_client=MagicMock(), embedder=MagicMock())
    rag_ctx.embedder.embed_query = AsyncMock(return_value=[0.1])
    if callable(db_results):
        rag_ctx.db_client.hybrid_search = AsyncMock(
            side_effect=lambda **kw: db_results(kw["query_text"])
        )
    else:
        rag_ctx.db_client.hybrid_search = AsyncMock(side_effect=list(db_results))
    agent = Agent(
        FunctionModel(stream_function=script), deps_type=RAGContext, tools=[search_knowledge_base]
    )
    state = SimpleNamespace(
        create_rag_context=lambda: rag_ctx,
        agent_switcher=_Switcher(agent),
        agent=agent,
    )
    wrapper_settings = SimpleNamespace(
        llm=SimpleNamespace(model="gpt-5.4-mini", complex_model="gpt-5.4", temperature=0.1),
        search=SimpleNamespace(max_tool_calls_per_turn=cap, out_of_scope_threshold=0.5),
    )
    with (
        patch.object(rag_wrapper, "_get_app_state", return_value=state),
        patch.object(rag_wrapper, "_get_semantic_cache", return_value=None),
        patch.object(rag_wrapper, "settings", wrapper_settings),
        patch("packages.core.tools.search_knowledge_base.settings") as tool_settings,
    ):
        tool_settings.search.default_limit = 8
        tool_settings.search.similarity_threshold = 0.5
        tool_settings.search.out_of_scope_threshold = 0.5
        tool_settings.search.reranker_enabled = False
        tool_settings.search.title_rerank_enabled = False
        tool_settings.search.query_expansion_enabled = False
        events = [e async for e in rag_wrapper.stream_agent_response(message)]
    return events, rag_ctx, rag_ctx.db_client


def _text(events) -> str:
    return "".join(e["content"] for e in events if e["type"] == "token")


def _types(events) -> list[str]:
    return [e["type"] for e in events]


def _queries(events) -> list[str]:
    return [e["tool_args"]["query"] for e in events if e["type"] == "tool_call"]


async def test_one_search_then_answer():
    async def script(messages, info: AgentInfo):
        if not _tool_returns(messages):
            yield _search("how to renew")
        else:
            yield "Renew it online [1]."

    events, _, db = await _turn(script, lambda q: [_chunk("a")])

    assert db.hybrid_search.await_count == 1
    assert _queries(events) == ["how to renew"]
    sources = next(e for e in events if e["type"] == "sources")
    assert [s["title"] for s in sources["sources"]] == ["Doc a"]
    assert sources["cited_indices"] == [1]
    assert events[-1]["type"] == "done"


async def test_answer_without_search_when_no_documents_are_needed():
    async def script(messages, info: AgentInfo):
        yield "Hello! Ask me about the knowledge base."

    events, _, db = await _turn(script, lambda q: [])

    db.hybrid_search.assert_not_awaited()
    assert _types(events) == ["agent_used", "token", "done"]


async def test_re_search_after_low_confidence():
    async def script(messages, info: AgentInfo):
        returns = _tool_returns(messages)
        if not returns:
            yield _search("vague words")
        elif "LOW CONFIDENCE" in returns[-1] and len(returns) == 1:
            yield _search("precise reformulation")
        else:
            yield "Answer from the second search [2]."

    weak, good = [_chunk("weak", 0.52)], [_chunk("good", 0.9)]

    events, _, db = await _turn(script, [weak, good])

    assert _queries(events) == ["vague words", "precise reformulation"]
    assert db.hybrid_search.await_args_list[1].kwargs["query_text"] == "precise reformulation"
    sources = next(e for e in events if e["type"] == "sources")
    assert [s["title"] for s in sources["sources"]] == ["Doc weak", "Doc good"]
    assert sources["cited_indices"] == [2]


async def test_citations_cover_every_search_of_the_turn():
    async def script(messages, info: AgentInfo):
        returns = _tool_returns(messages)
        if not returns:
            yield _search("part one")
        elif len(returns) == 1:
            yield _search("part two")
        else:
            yield "One [1], two [3], shared [2]."

    first = [_chunk("a"), _chunk("b")]
    second = [_chunk("b"), _chunk("c")]

    events, _, _ = await _turn(script, [first, second])

    sources = next(e for e in events if e["type"] == "sources")
    # accumulated in citation order (not re-sorted), without the duplicate chunk
    assert [s["title"] for s in sources["sources"]] == ["Doc a", "Doc b", "Doc c"]
    assert sorted(sources["cited_indices"]) == [1, 2, 3]


async def test_cap_ends_the_turn_with_an_answer_from_what_was_retrieved():
    async def script(messages, info: AgentInfo):
        if "search limit" in (info.instructions or ""):
            yield "Best answer from what I found [1]."
        else:
            yield _search(f"query {len(_tool_returns(messages))}")

    events, _, db = await _turn(script, lambda q: [_chunk(q.replace(" ", "-"))], cap=2)

    assert db.hybrid_search.await_count == 2
    assert _queries(events) == ["query 0", "query 1"]
    assert "error" not in _types(events)
    assert _text(events) == "Best answer from what I found [1]."
    sources = next(e for e in events if e["type"] == "sources")
    assert len(sources["sources"]) == 2
    assert events[-1]["type"] == "done"


async def test_cap_breached_mid_batch_runs_none_of_the_batch():
    async def script(messages, info: AgentInfo):
        if "search limit" in (info.instructions or ""):
            yield "Answer [1]."
        else:
            n = len(_tool_returns(messages))
            yield _search(f"left {n}", f"right {n}")

    events, _, db = await _turn(script, lambda q: [_chunk(q.replace(" ", "-"))], cap=3)

    # first batch (2 calls) fits; the second (2 more) would make 4 > 3, so none of it runs
    assert db.hybrid_search.await_count == 2
    assert "error" not in _types(events)
    assert _text(events) == "Answer [1]."


async def test_cap_with_a_model_that_keeps_searching_sends_the_refusal():
    async def script(messages, info: AgentInfo):
        yield _search(f"query {len(_tool_returns(messages))}")

    events, _, db = await _turn(script, lambda q: [_chunk(q.replace(" ", "-"))], cap=1)

    assert db.hybrid_search.await_count == 1  # the forced final answer runs no more searches
    assert _text(events) == rag_wrapper.CAP_REFUSAL_MESSAGE
    assert "sources" not in _types(events)
    assert "error" not in _types(events)
    assert events[-1] == {"type": "done", "content": ""}


async def test_refusal_after_searches_still_suppresses_sources():
    async def script(messages, info: AgentInfo):
        returns = _tool_returns(messages)
        if not returns:
            yield _search("first")
        elif len(returns) == 1:
            yield _search("second")
        else:
            yield REFUSAL

    events, _, db = await _turn(script, [[_chunk("a")], [_chunk("z", 0.2)]])

    assert db.hybrid_search.await_count == 2  # sources were retrieved, then hidden
    assert "sources" not in _types(events)
    assert _text(events) == REFUSAL
    assert events[-1]["type"] == "done"
