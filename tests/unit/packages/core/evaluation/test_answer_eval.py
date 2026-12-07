"""Answer-level evaluation: capped agent turn, keyword scores, per-type summary, comparison."""

from unittest.mock import MagicMock

from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from packages.core.agent_loop import CAP_REFUSAL_MESSAGE, run_capped
from packages.core.evaluation.answer_eval import (
    compare,
    keyword_scores,
    run_query,
    summarize,
)
from packages.core.types import RAGContext


def _agent(script):
    agent = Agent(FunctionModel(script), deps_type=RAGContext)

    @agent.tool_plain
    def search_knowledge_base(query: str) -> str:
        return f"passage for {query}"

    return agent


def _n_returns(messages) -> int:
    return sum(isinstance(p, ToolReturnPart) for m in messages for p in m.parts)


async def test_cap_one_allows_exactly_one_search_then_a_final_answer():
    async def script(messages, info: AgentInfo):
        if "search limit" in (info.instructions or "") or _n_returns(messages) == 1:
            return ModelResponse(parts=[TextPart("Answer [1].")])
        return ModelResponse(parts=[ToolCallPart("search_knowledge_base", {"query": "a"})])

    out, usage, hit_cap = await run_capped(_agent(script), "q", cap=1)
    assert (out, usage["tool_calls"], hit_cap) == ("Answer [1].", 1, False)


async def test_cap_breached_forces_a_final_answer_from_the_retrieved_passages():
    async def script(messages, info: AgentInfo):
        if "search limit" in (info.instructions or ""):
            return ModelResponse(parts=[TextPart("From what I found [1].")])
        return ModelResponse(
            parts=[ToolCallPart("search_knowledge_base", {"query": str(_n_returns(messages))})]
        )

    out, usage, hit_cap = await run_capped(_agent(script), "q", cap=2)
    assert out == "From what I found [1]."
    assert usage["tool_calls"] == 2 and usage["requests"] == 4 and hit_cap


async def test_model_that_keeps_searching_gets_the_refusal_message():
    async def script(messages, info: AgentInfo):
        return ModelResponse(parts=[ToolCallPart("search_knowledge_base", {"query": "x"})])

    out, usage, hit_cap = await run_capped(_agent(script), "q", cap=1)
    assert out == CAP_REFUSAL_MESSAGE and usage["tool_calls"] == 1 and hit_cap


async def test_run_query_reports_searches_and_refusal():
    async def script(messages, info: AgentInfo):
        if _n_returns(messages) == 0:
            return ModelResponse(parts=[ToolCallPart("search_knowledge_base", {"query": "a"})])
        return ModelResponse(parts=[TextPart(CAP_REFUSAL_MESSAGE)])

    ctx = RAGContext(db_client=MagicMock(), embedder=MagicMock())
    m = await run_query(_agent(script), "q", ctx, cap=4, temperature=0.0)
    assert m["searches"] == 1 and m["refused"] and not m["cited"] and not m["hit_cap"]


def test_keyword_scores_ignore_case_and_thousands_separators():
    assert keyword_scores("Tokens last 3,600 seconds and use AES-256.", ["3600", "aes-256"]) == (
        1.0,
        1.0,
    )
    assert keyword_scores("Only 12 companies.", ["12", "15"]) == (0.5, 0.0)
    assert keyword_scores("anything", None) is None


def _rec(query, type_, run=1, **kw):
    return {"query": query, "type": type_, "run": run, "refused": False, **kw}


def test_summarize_averages_runs_per_query_and_splits_by_type():
    records = [
        _rec("a", "single-fact", 1, keyword_recall=1.0, searches=1),
        _rec("a", "single-fact", 2, keyword_recall=0.0, searches=3),
        _rec("b", "single-fact", 1, keyword_recall=1.0, searches=1),
        _rec("o", "out-of-scope", 1, refused=True, searches=1),
    ]
    s = summarize(records)
    assert s["single-fact"]["keyword_recall"]["mean"] == 0.75  # (0.5 + 1.0) / 2 queries
    assert (
        s["single-fact"]["n_queries"] == 2 and s["single-fact"]["searches"] == 1.667
    )  # mean over records
    assert s["out-of-scope"]["refusals"] == "1/1" and s["out-of-scope"]["keyword_recall"] is None
    assert s["all"]["n_queries"] == 3


def test_compare_counts_per_query_wins_and_losses_on_in_scope_queries():
    a = [_rec("q1", "single-fact", keyword_recall=0.0), _rec("q2", "multi-hop", keyword_recall=1.0)]
    b = [_rec("q1", "single-fact", keyword_recall=1.0), _rec("q2", "multi-hop", keyword_recall=1.0)]
    c = compare(a, b, keys=("keyword_recall",))["keyword_recall"]
    assert (c["wins"], c["losses"], c["ties"], c["n"]) == (1, 0, 1, 2)
    assert c["mean_diff"] == 0.5
