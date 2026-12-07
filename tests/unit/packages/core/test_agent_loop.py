"""Usage accounting of the capped agent loop."""

from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart

from packages.core.agent_loop import _usage


def test_usage_lists_only_executed_searches():
    messages = [
        ModelResponse(
            parts=[
                ToolCallPart("search", {"query": "ran"}, tool_call_id="a"),
                ToolCallPart("search", {"query": "refused by the cap"}, tool_call_id="b"),
            ]
        ),
        ModelRequest(parts=[ToolReturnPart("search", "result", tool_call_id="a")]),
    ]
    usage = _usage(messages)
    assert usage["tool_calls"] == 1
    assert usage["search_queries"] == ["ran"]
