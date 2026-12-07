"""SSE contract of the chat stream: what the frontend receives for each agent event."""

import json
import os
import sys
from unittest.mock import patch

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "services", "api")
)
from app.api import chat  # noqa: E402


async def _sse_events(agent_events: list[dict]) -> list[tuple[str, dict]]:
    """Run event_stream over fake agent events and parse the SSE output."""

    async def fake_agent(*_args, **_kwargs):
        for event in agent_events:
            yield event

    with patch.object(chat, "stream_agent_response", fake_agent):
        raw = "".join([chunk async for chunk in chat.event_stream("question")])

    events = []
    for block in raw.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


async def test_confidence_warning_carries_max_similarity():
    events = await _sse_events(
        [
            {"type": "confidence_warning", "content": "Low confidence", "max_similarity": 0.31},
            {"type": "done", "content": ""},
        ]
    )

    assert events[0] == (
        "confidence_warning",
        {"content": "Low confidence", "max_similarity": 0.31},
    )


async def test_token_event_is_unchanged():
    events = await _sse_events([{"type": "token", "content": "Bonjour"}])

    assert events == [("token", {"content": "Bonjour"})]
