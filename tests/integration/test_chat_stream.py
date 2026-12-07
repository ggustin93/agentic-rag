"""
Chat Stream Integration Tests.

Tests that the chat stream endpoint always terminates properly with done or error events,
ensuring the frontend never gets stuck in "Thinking..." state.
"""

import json
import os
import sys
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

# Import the FastAPI app
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "services", "api"))
from app.main import app  # noqa: E402


@pytest.fixture
async def client():
    """Create test client for FastAPI app."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


class TestChatStreamTermination:
    """Test that chat stream always terminates properly with done or error events."""

    @pytest.mark.asyncio
    async def test_chat_stream_returns_done_or_error_event(self, client):
        """
        Verify stream always sends done or error event before closing.

        This is critical for frontend to exit "Thinking..." state.
        The stream must NEVER close without one of these terminal events.
        """
        events = []
        event_types = []

        response = await client.post(
            "/api/v1/chat/stream",
            json={"message": "What is the capital of France?"},
        )

        # Parse SSE events from response
        content = response.content.decode("utf-8")
        for line in content.split("\n"):
            if line.startswith("event:"):
                event_type = line.split(":", 1)[1].strip()
                event_types.append(event_type)
                events.append({"type": event_type})

        # Stream must end with done or error event
        terminal_events = {"done", "error"}
        has_terminal_event = bool(terminal_events & set(event_types))

        assert has_terminal_event, (
            f"Stream ended without done/error event. "
            f"Received events: {event_types}. "
            f"This will cause frontend to be stuck on 'Thinking...'"
        )

    @pytest.mark.asyncio
    async def test_chat_stream_exception_sends_error_event(self, client):
        """
        Verify that when an exception occurs during streaming,
        an error event is sent before the stream closes.

        This tests the try/except wrapper in event_stream().
        """

        # Mock stream_agent_response to raise an exception mid-stream
        async def mock_stream_that_fails(*args, **kwargs):
            yield {"type": "token", "content": "Starting..."}
            raise RuntimeError("Simulated backend failure")

        with patch(
            "app.api.chat.stream_agent_response",
            side_effect=mock_stream_that_fails,
        ):
            response = await client.post(
                "/api/v1/chat/stream",
                json={"message": "trigger error"},
            )

            content = response.content.decode("utf-8")
            event_types = []

            for line in content.split("\n"):
                if line.startswith("event:"):
                    event_type = line.split(":", 1)[1].strip()
                    event_types.append(event_type)

            # Must have error event when exception occurs
            assert "error" in event_types, (
                f"Exception during stream did not produce error event. "
                f"Events: {event_types}. "
                f"Frontend will be stuck on 'Thinking...' forever."
            )

    @pytest.mark.asyncio
    async def test_chat_stream_error_event_contains_message(self, client):
        """
        Verify error events contain a useful error message.
        """

        async def mock_stream_with_error(*args, **kwargs):
            yield {"type": "token", "content": "Partial response"}
            raise ValueError("Database connection failed")

        with patch(
            "app.api.chat.stream_agent_response",
            side_effect=mock_stream_with_error,
        ):
            response = await client.post(
                "/api/v1/chat/stream",
                json={"message": "test"},
            )

            content = response.content.decode("utf-8")

            # Find the error event data
            lines = content.split("\n")
            error_data = None
            for i, line in enumerate(lines):
                if line.strip() == "event: error":
                    # Next line should be data
                    if i + 1 < len(lines) and lines[i + 1].startswith("data:"):
                        data_line = lines[i + 1].split("data:", 1)[1].strip()
                        error_data = json.loads(data_line)
                        break

            assert error_data is not None, "Error event should have data"
            assert "content" in error_data, "Error event should have content field"
            assert error_data["content"], "Error content should not be empty"

    @pytest.mark.asyncio
    async def test_chat_stream_normal_completion_sends_done(self, client):
        """
        Verify successful stream completion sends done event.
        """

        # Use side_effect with callable for consistent pattern across all tests
        async def mock_successful_stream(*args, **kwargs):
            yield {"type": "token", "content": "Hello"}
            yield {"type": "token", "content": " world"}
            yield {"type": "done", "content": ""}

        with patch(
            "app.api.chat.stream_agent_response",
            side_effect=mock_successful_stream,
        ):
            response = await client.post(
                "/api/v1/chat/stream",
                json={"message": "test"},
            )

            content = response.content.decode("utf-8")
            event_types = []

            for line in content.split("\n"):
                if line.startswith("event:"):
                    event_type = line.split(":", 1)[1].strip()
                    event_types.append(event_type)

            assert "done" in event_types, (
                f"Successful stream should end with done. Events: {event_types}"
            )
            # Should not have error
            assert "error" not in event_types, "Successful stream should not have error event"
