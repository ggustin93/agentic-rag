"""Chat API endpoints for streaming responses."""

import json
import logging
import re
from typing import AsyncGenerator, Optional

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app.core.rag_wrapper import clear_session_state, stream_agent_response
from packages.config import settings
from packages.core.factory import MODEL_PROVIDERS

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])

# Constants
MAX_MESSAGE_LENGTH = 10000
MAX_SESSION_ID_LENGTH = 100
MAX_MODEL_LENGTH = 50
GENERIC_ERROR_MESSAGE = "An internal error occurred. Please try again."


class ChatRequest(BaseModel):
    """Request model for chat endpoint with validation."""

    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_LENGTH)
    session_id: Optional[str] = Field(None, max_length=MAX_SESSION_ID_LENGTH)
    model: Optional[str] = Field(None, max_length=MAX_MODEL_LENGTH)

    @field_validator("message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        """Validate and sanitize message content."""
        v = v.strip()
        if not v:
            raise ValueError("Message cannot be empty")
        # Basic XSS prevention (script tags)
        if re.search(r"<script", v, re.IGNORECASE):
            raise ValueError("Invalid message content")
        return v

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, v: Optional[str]) -> Optional[str]:
        """Validate session ID format."""
        if v is None:
            return v
        # Allow alphanumeric, underscore, hyphen only
        if not re.match(r"^[a-zA-Z0-9_-]+$", v):
            raise ValueError("Invalid session ID format")
        return v

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> Optional[str]:
        """Only accept models the factory knows (or the configured default)."""
        if v is None:
            return v
        if v not in MODEL_PROVIDERS and v != settings.llm.model:
            raise ValueError("Unknown model")
        return v


async def event_stream(
    message: str,
    session_id: Optional[str] = None,
    model: Optional[str] = None,
) -> AsyncGenerator[str, None]:
    """
    Generate Server-Sent Events stream from agent responses.

    Args:
        message: User's message
        session_id: Optional session ID for conversation history
        model: Optional LLM model override

    Yields:
        Formatted SSE events

    Note:
        This generator MUST always yield either a 'done' or 'error' event
        before completing. The frontend relies on this to exit "Thinking..." state.
    """
    try:
        async for event in stream_agent_response(message, session_id, model):
            # Format as SSE
            event_type = event["type"]

            if event_type == "sources":
                # Send sources as JSON with the sources array and cited indices
                data = {
                    "content": "",
                    "sources": event.get("sources", []),
                    "cited_indices": event.get("cited_indices", []),
                    "highlight_keywords": event.get("highlight_keywords", []),
                }
                yield f"event: {event_type}\n"
                yield f"data: {json.dumps(data)}\n\n"
            elif event_type == "tool_call":
                # Send tool call metadata with optional result for debug
                data = {
                    "tool_name": event.get("tool_name", ""),
                    "tool_args": event.get("tool_args", {}),
                    "execution_time_ms": event.get("execution_time_ms", 0),
                    "tool_result": event.get("tool_result"),  # Include result for debug display
                }
                try:
                    yield f"event: {event_type}\n"
                    yield f"data: {json.dumps(data)}\n\n"
                except (TypeError, ValueError) as e:
                    # Fallback with minimal safe data if serialization fails
                    logger.warning(f"Failed to serialize tool_call event: {e}")
                    safe_data = {
                        "tool_name": str(data.get("tool_name", "")),
                        "tool_args": {},
                        "execution_time_ms": 0,
                        "tool_result": None,
                    }
                    yield f"event: {event_type}\n"
                    yield f"data: {json.dumps(safe_data)}\n\n"
            elif event_type == "agent_used":
                # Notify frontend which agent is actually handling the request
                data = {"agent_id": event.get("content", "")}
                yield f"event: agent_used\ndata: {json.dumps(data)}\n\n"
            elif event_type == "confidence_warning":
                # Low retrieval confidence: the client shows the warning with its score
                data = {
                    "content": event.get("content", ""),
                    "max_similarity": event.get("max_similarity"),
                }
                yield f"event: {event_type}\n"
                yield f"data: {json.dumps(data)}\n\n"
            else:
                # Normal events (token, done, error)
                content = event.get("content", "")
                yield f"event: {event_type}\n"
                yield f"data: {json.dumps({'content': content})}\n\n"
    except Exception as e:
        # Critical: Always send error event on exception to prevent frontend "Thinking..." hang
        logger.error(f"Event stream error: {e}", exc_info=True)
        yield "event: error\n"
        yield f"data: {json.dumps({'content': GENERIC_ERROR_MESSAGE})}\n\n"


@router.post("/stream")
async def chat_stream(request: ChatRequest):
    """
    Stream chat responses using Server-Sent Events.

    Args:
        request: Chat request with message, optional session_id, and optional model

    Returns:
        StreamingResponse with SSE events
    """
    return StreamingResponse(
        event_stream(
            request.message,
            request.session_id,
            request.model,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable buffering in nginx
        },
    )


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Clear server-side session state (history, model).

    Called by frontend when user clicks "Clear" to keep
    backend and frontend in sync.
    """
    # Validate session_id format (same rules as ChatRequest)
    if not re.match(r"^[a-zA-Z0-9_-]+$", session_id):
        return {"status": "invalid", "detail": "Invalid session ID format"}

    existed = clear_session_state(session_id)
    return {"status": "cleared" if existed else "not_found"}


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "chat"}
