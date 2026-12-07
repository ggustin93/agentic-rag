"""Security checks on the chat and documents endpoints."""

import os
import sys
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "services", "api")
)
from app.api import chat  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


def test_allowed_model_passes_validation():
    assert chat.ChatRequest(message="hi", model="gpt-5.4-mini").model == "gpt-5.4-mini"


async def test_unknown_model_is_rejected_with_422(client):
    response = await client.post(
        "/api/v1/chat/stream", json={"message": "hi", "model": "evil-model"}
    )

    assert response.status_code == 422


async def test_exception_text_is_not_leaked_to_client():
    async def failing_agent(*_args, **_kwargs):
        raise RuntimeError("secret-db-password")
        yield  # pragma: no cover

    with patch.object(chat, "stream_agent_response", failing_agent):
        raw = "".join([chunk async for chunk in chat.event_stream("question")])

    assert "event: error" in raw
    assert "secret-db-password" not in raw
    assert chat.GENERIC_ERROR_MESSAGE in raw


async def test_glob_characters_in_document_name_are_rejected(client):
    response = await client.get("/api/v1/documents/raw/*.pdf")

    assert response.status_code == 400
