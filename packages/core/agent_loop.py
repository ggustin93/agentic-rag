"""Per-turn tool-call cap shared by the streaming API and the answer-level evaluation.

``services/api/app/core/rag_wrapper.py`` runs the same loop with ``agent.run_stream``.
"""

from pydantic_ai import capture_run_messages
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.usage import UsageLimits

# Shown when the tool-call cap is hit and the agent still cannot answer (matches refusal phrases)
CAP_REFUSAL_MESSAGE = (
    "I could not find this information in the indexed documents. "
    "Ask me a question about the content of the knowledge base."
)
CAP_FINAL_ANSWER_INSTRUCTIONS = (
    "The search limit for this turn is reached. Do NOT call any tool. Answer using only the "
    "search results already retrieved above, citing them as [n], or say that you could not "
    "find this information in the indexed documents."
)


def _usage(messages: list, extra=None) -> dict:
    """Tokens, requests and executed searches over `messages` (+ the usage of a final run)."""
    responses = [m for m in messages if isinstance(m, ModelResponse)]
    usage = {
        "input_tokens": sum(m.usage.input_tokens for m in responses),
        "output_tokens": sum(m.usage.output_tokens for m in responses),
        "requests": len(responses),
        "tool_calls": sum(isinstance(p, ToolReturnPart) for m in messages for p in m.parts),
        "search_queries": [
            p.args_as_dict().get("query")
            for m in messages
            for p in m.parts
            if isinstance(p, ToolCallPart)
        ],
        "out_of_scope_results": sum(
            isinstance(p, ToolReturnPart) and "OUT OF SCOPE" in str(p.content)
            for m in messages
            for p in m.parts
        ),
    }
    if extra is not None:
        usage["input_tokens"] += extra.input_tokens
        usage["output_tokens"] += extra.output_tokens
        usage["requests"] += extra.requests
    return usage


async def run_capped(agent, prompt: str, *, cap: int, **kwargs):
    """`agent.run` with at most `cap` tool calls; returns (output text, usage dict, hit_cap).

    Same recovery as the API: when the cap is breached, retry once from the captured messages
    (minus the unexecuted tool calls) asking for a final answer from what was retrieved. If the
    model still calls a tool, the refusal message is the answer. Usage covers both runs,
    including the response whose tool calls the cap refused (it was billed).
    """
    try:
        with capture_run_messages() as captured:
            result = await agent.run(
                prompt, usage_limits=UsageLimits(tool_calls_limit=cap), **kwargs
            )
        return result.output, _usage(result.all_messages()), False
    except UsageLimitExceeded:
        kwargs.pop("message_history", None)
        try:
            result = await agent.run(
                None,
                message_history=captured[:-1],
                instructions=CAP_FINAL_ANSWER_INSTRUCTIONS,
                usage_limits=UsageLimits(tool_calls_limit=0),
                **kwargs,
            )
        except UsageLimitExceeded:
            return CAP_REFUSAL_MESSAGE, _usage(captured), True
        return result.output, _usage(captured, result.usage()), True
