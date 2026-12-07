"""Tests for _filter_history_for_rag — ensures previous user queries are
converted to a context summary (not raw messages) to prevent hallucination
and redundant responses."""

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from services.api.app.core.rag_wrapper import _filter_history_for_rag


def _user_msg(text: str) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(content=text)])


def _assistant_msg(text: str) -> ModelResponse:
    return ModelResponse(parts=[TextPart(content=text)])


def _tool_call_msg() -> ModelResponse:
    return ModelResponse(
        parts=[ToolCallPart(tool_name="search_knowledge_base", args='{"query":"test"}')]
    )


def _tool_return_msg() -> ModelRequest:
    return ModelRequest(
        parts=[
            ToolReturnPart(tool_name="search_knowledge_base", content="result", tool_call_id="x")
        ]
    )


def _extract_context_note(result: list) -> str:
    """Extract the context note text from the filtered result."""
    assert len(result) == 1
    assert isinstance(result[0], ModelRequest)
    part = result[0].parts[0]
    assert isinstance(part, UserPromptPart)
    assert isinstance(part.content, str)
    return part.content


# ── Context summary injection ─────────────────────────────────────


def test_previous_query_becomes_context_summary():
    """Previous user query should be converted to a context note, not kept raw."""
    history = [_user_msg("chunking?")]
    result = _filter_history_for_rag(history, current_query="vector search?")

    note = _extract_context_note(result)
    assert "chunking?" in note
    assert "Previous conversation context" in note
    assert "ONLY" in note


def test_context_summary_not_a_raw_question():
    """The output should NOT contain a raw user question that could be re-answered."""
    history = [_user_msg("Qu'est-ce que le chunking?")]
    result = _filter_history_for_rag(history, current_query="vector search?")

    note = _extract_context_note(result)
    # Should be wrapped in context, not a standalone question
    assert note.startswith("[Previous conversation context")
    assert note.endswith("]")


def test_multiple_previous_topics_summarized():
    """Multiple previous queries should be summarized together."""
    history = [
        _user_msg("chunking?"),
        _assistant_msg("Answer..."),
        _user_msg("peux-tu élaborer?"),
    ]
    result = _filter_history_for_rag(history, current_query="vector search?", max_messages=2)

    note = _extract_context_note(result)
    assert "chunking?" in note
    assert "peux-tu élaborer?" in note


# ── Assistant/tool parts are excluded ─────────────────────────────


def test_assistant_text_excluded():
    """Assistant responses should not appear in context summary."""
    history = [_user_msg("chunking?"), _assistant_msg("Long answer...")]
    result = _filter_history_for_rag(history, current_query="autre question")

    note = _extract_context_note(result)
    assert "Long answer" not in note
    assert "chunking?" in note


def test_tool_call_parts_excluded():
    """Tool call/return messages should not appear in output."""
    history = [
        _user_msg("test query"),
        _tool_call_msg(),
        _tool_return_msg(),
        _assistant_msg("Answer after tool call"),
    ]
    result = _filter_history_for_rag(history, current_query="new question")

    note = _extract_context_note(result)
    assert "test query" in note
    assert "search_knowledge_base" not in note


def test_tool_return_only_returns_empty():
    """History with only ToolReturnPart should return empty."""
    history = [_tool_return_msg()]
    result = _filter_history_for_rag(history)
    assert len(result) == 0


def test_tool_call_only_returns_empty():
    """A ModelResponse with only ToolCallPart should produce empty output."""
    result = _filter_history_for_rag([_tool_call_msg()])
    assert len(result) == 0


# ── Duplicate detection ───────────────────────────────────────────


def test_duplicate_question_returns_empty():
    """When current_query matches the only previous message, return empty."""
    history = [_user_msg("Qu'est-ce que le chunking?")]
    result = _filter_history_for_rag(history, current_query="Qu'est-ce que le chunking?")

    assert result == []


def test_duplicate_with_full_exchange():
    """Same question asked twice should return empty history."""
    history = [
        _user_msg("Qu'est-ce que le chunking?"),
        _tool_call_msg(),
        _tool_return_msg(),
        _assistant_msg("Une chunking est une zone géographique..."),
    ]
    result = _filter_history_for_rag(history, current_query="Qu'est-ce que le chunking?")

    assert result == []


def test_duplicate_detection_strips_whitespace():
    """Whitespace differences should still trigger duplicate detection."""
    history = [_user_msg("  chunking?  ")]
    result = _filter_history_for_rag(history, current_query="chunking?")

    assert result == []


# ── Edge cases ────────────────────────────────────────────────────


def test_empty_history():
    assert _filter_history_for_rag([]) == []


def test_no_current_query_still_summarizes():
    """Without current_query, previous topics are still summarized."""
    history = [_user_msg("chunking?")]
    result = _filter_history_for_rag(history)

    assert len(result) == 1
    note = _extract_context_note(result)
    assert "chunking?" in note


def test_max_messages_caps_topics():
    """Only the last max_messages topics should appear in the summary."""
    history = [_user_msg(f"topic-{i}") for i in range(10)]
    result = _filter_history_for_rag(history, current_query="new question", max_messages=2)

    note = _extract_context_note(result)
    # Only last 2 topics
    assert "topic-8" in note
    assert "topic-9" in note
    assert "topic-0" not in note


def test_default_max_messages_is_1():
    """Default max_messages=1 limits context to the most recent topic only."""
    history = [_user_msg(f"topic-{i}") for i in range(5)]
    result = _filter_history_for_rag(history, current_query="new question")

    note = _extract_context_note(result)
    assert "topic-4" in note
    assert "topic-0" not in note


def test_hallucination_prevention():
    """Core bug fix: follow-up should NOT contain raw previous questions.

    Previously, "chunking?" was passed as a raw UserPromptPart, causing
    less obedient models (gpt5_mini, Mistral) to hallucinate answers
    instead of calling search_knowledge_base.
    """
    history = [
        _user_msg("chunking?"),
        _tool_call_msg(),
        _tool_return_msg(),
        _assistant_msg("Detailed answer about chunking..."),
    ]
    result = _filter_history_for_rag(history, current_query="vector search?")

    note = _extract_context_note(result)
    # The context note should mention the topic but NOT be a raw question
    assert "chunking?" in note
    assert note.startswith("[Previous conversation context")
    # Should instruct to only answer new question
    assert "ONLY" in note
    assert "Do NOT include" in note


def test_redundancy_prevention():
    """Core bug fix: LLM should not see two unanswered user questions.

    Previously, both "chunking?" and "vector search?" appeared as
    UserPromptPart messages, causing the LLM to answer both.
    """
    history = [_user_msg("chunking?")]
    result = _filter_history_for_rag(history, current_query="vector search?")

    # Output should be exactly 1 context summary, not a raw user question
    assert len(result) == 1
    note = result[0].parts[0].content
    # Should be a context note, not a bare question
    assert not note.endswith("?") or note.endswith("]")


def test_non_string_content_skipped():
    """UserPromptPart with non-string content (e.g. multimodal) should be skipped."""
    msg = ModelRequest(parts=[UserPromptPart(content=["image data"])])
    result = _filter_history_for_rag([msg], current_query="new question")
    assert result == []


def test_mixed_parts_in_single_request():
    """UserPromptPart is extracted even when sharing a ModelRequest with ToolReturnPart."""
    msg = ModelRequest(
        parts=[
            UserPromptPart(content="user question"),
            ToolReturnPart(tool_name="search_knowledge_base", content="result", tool_call_id="x"),
        ]
    )
    result = _filter_history_for_rag([msg], current_query="new question")
    note = _extract_context_note(result)
    assert "user question" in note
    assert "search_knowledge_base" not in note


def test_max_messages_zero_returns_empty():
    """max_messages=0 should return empty list, not everything."""
    history = [_user_msg("topic")]
    result = _filter_history_for_rag(history, current_query="new", max_messages=0)
    assert result == []


def test_empty_string_content_skipped():
    """UserPromptPart with empty or whitespace-only content should be skipped."""
    history = [
        ModelRequest(parts=[UserPromptPart(content="")]),
        ModelRequest(parts=[UserPromptPart(content="   ")]),
    ]
    result = _filter_history_for_rag(history, current_query="new question")
    assert result == []
