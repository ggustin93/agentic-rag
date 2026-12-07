"""Simplified wrapper that uses singleton RAG agent from application state.

This module provides the streaming interface for RAG responses, using
shared resources managed by FastAPI's lifespan to prevent connection
pool exhaustion.

Architecture:
- Singleton agent: Reused across all requests (stateless)
- Agent switcher: Manages multiple agents with @mention support (e.g., @weather, @rag)
- Singleton db_client: Shared connection pool
- Singleton embedder: Shared OpenAI client
- Per-request RAGContext: Wraps singletons with request-specific mutable state
- Semantic cache: Optional query caching using pgvector similarity search
"""

import asyncio
import logging
import re
from collections import defaultdict
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime, timedelta
from time import perf_counter
from typing import AsyncGenerator, Optional

from pydantic_ai import capture_run_messages
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.usage import UsageLimits

from packages.config import settings
from packages.core.agent import get_last_sources
from packages.core.factory import MODEL_PROVIDERS, create_rag_agent
from packages.core.query_router import classify_query_complexity
from packages.utils.semantic_cache import SemanticCache

# Timeout for agent streaming (prevents indefinite hangs)
# Increased from 60s to 90s for multi-tool scenarios
STREAM_TIMEOUT_SECONDS = 90

logger = logging.getLogger(__name__)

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


@asynccontextmanager
async def _run_stream_capped(agent, prompt: str, message_history: list, **kwargs):
    """`agent.run_stream` with the per-turn tool-call cap (``max_tool_calls_per_turn``).

    PydanticAI checks the cap before running a batch of tool calls, so a breach (also
    mid-batch with parallel tool calls) raises UsageLimitExceeded on entry, before any text
    streams, and leaves no result. Then retry once from the messages captured so far, minus
    the unexecuted tool calls, asking for a final answer from what was already retrieved. If
    the model still calls a tool, UsageLimitExceeded propagates to the caller.
    """
    limits = UsageLimits(tool_calls_limit=settings.search.max_tool_calls_per_turn)
    async with AsyncExitStack() as stack:
        try:
            with capture_run_messages() as captured:
                run = agent.run_stream(
                    prompt, message_history=message_history, usage_limits=limits, **kwargs
                )
                result = await stack.enter_async_context(run)
        except UsageLimitExceeded as exc:
            logger.warning(f"🛑 Tool-call cap reached, forcing a final answer: {exc}")
            run = agent.run_stream(
                None,
                message_history=captured[:-1],
                instructions=CAP_FINAL_ANSWER_INSTRUCTIONS,
                usage_limits=UsageLimits(tool_calls_limit=0),
                **kwargs,
            )
            result = await stack.enter_async_context(run)
        yield result


def _get_app_state():
    """Get singleton app state (lazy import to avoid circular imports)."""
    from app.main import app_state

    return app_state


def _best_relevance_score(source: dict) -> float:
    """Return the best available relevance score for sorting.

    Prefers rerank_score (cross-encoder) when available, falls back to
    similarity (vector distance). Matches frontend logic in GroupedSourcesList.
    """
    rerank = source.get("rerank_score")
    return rerank if rerank is not None else source.get("similarity", 0)


def extract_cited_indices(response_text: str) -> set[int]:
    """Extract source indices like [1], [2], [3] from response text.

    Uses negative lookbehind/lookahead to avoid false positives from:
    - Markdown links: [text](url)
    - Nested brackets: [[1]]
    - Other bracketed contexts

    Args:
        response_text: The complete agent response text

    Returns:
        Set of 1-based indices that were cited in the response
    """
    matches = re.findall(r"(?<!\w)\[(\d+)\](?!\()", response_text)
    indices = {int(m) for m in matches}
    if indices:
        logger.info(f"Extracted cited source indices: {sorted(indices)}")
    return indices


# Session-based message history storage
# In-memory session storage with TTL cleanup (KISS approach)
# For multi-server deployments, migrate to Redis or database
_message_histories: dict = defaultdict(list)
_session_timestamps: dict[str, datetime] = {}
_session_models: dict[str, str] = {}  # Track model per session to detect switches
SESSION_TTL_HOURS = 1  # Clean up inactive sessions after 1 hour

# Semantic cache singleton (lazily initialized)
_semantic_cache: SemanticCache | None = None


def _get_semantic_cache() -> SemanticCache | None:
    """Get or create semantic cache singleton.

    Returns None if cache is disabled in settings.
    """
    global _semantic_cache

    if not settings.semantic_cache.enabled:
        return None

    if _semantic_cache is None:
        app_state = _get_app_state()
        _semantic_cache = SemanticCache(app_state.db_client)
        logger.info(
            f"SemanticCache initialized: threshold={settings.semantic_cache.similarity_threshold}, "
            f"ttl={settings.semantic_cache.ttl_hours}h"
        )

    return _semantic_cache


async def _cleanup_old_sessions():
    """Remove sessions inactive for > TTL hours.

    Prevents unbounded memory growth by automatically cleaning up
    sessions that haven't been accessed within the TTL window.
    Called on every session update for passive cleanup.
    """
    cutoff = datetime.now() - timedelta(hours=SESSION_TTL_HOURS)
    expired = [sid for sid, ts in _session_timestamps.items() if ts < cutoff]

    if expired:
        logger.info(f"🧹 Cleaning up {len(expired)} expired sessions (TTL: {SESSION_TTL_HOURS}h)")
        for sid in expired:
            _message_histories.pop(sid, None)
            _session_timestamps.pop(sid, None)
            _session_models.pop(sid, None)


def _filter_history_for_rag(messages: list, current_query: str = "", max_messages: int = 1) -> list:
    """Convert previous user queries into a context summary to prevent hallucination.

    Instead of passing raw previous user messages (which the LLM treats as
    unanswered questions), this injects a single context note summarizing
    prior topics. This prevents:

    - **Hallucination**: LLM seeing old questions without tool results would
      skip ``search_knowledge_base`` and hallucinate answers.
    - **Redundant responses**: LLM answering both the previous AND current
      question when it sees two unanswered user messages.

    Returns at most one ``ModelRequest`` containing a context summary.
    """
    from pydantic_ai.messages import (
        ModelRequest,
        UserPromptPart,
    )

    if max_messages <= 0:
        return []

    # Extract previous user queries for context (not to re-answer)
    previous_topics = []
    current_query_stripped = current_query.strip()
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, UserPromptPart):
                    # Skip non-string content (e.g. multimodal images)
                    if not isinstance(part.content, str):
                        continue
                    text = part.content.strip()
                    if text and text != current_query_stripped:
                        previous_topics.append(text)

    if not previous_topics:
        return []

    # Instead of raw user messages, inject a context hint.
    # This gives the LLM conversation context WITHOUT looking like
    # unanswered questions that need to be answered again.
    topics_summary = ", ".join(previous_topics[-max_messages:])
    context_note = (
        f"[Previous conversation context: the user asked about: "
        f"{topics_summary}. "
        f"Answer ONLY the new question below. "
        f"Do NOT include answers to the previous questions.]"
    )

    logger.debug("📝 Injecting context summary instead of raw history: %s", topics_summary)
    return [ModelRequest(parts=[UserPromptPart(content=context_note)])]


def get_message_history(session_id: str, model: str | None = None) -> list:
    """Get message history for a session (excludes system prompt).

    If model differs from session's previous model, returns empty history
    to avoid tool_call_id format incompatibilities between providers.
    """
    if model and session_id in _session_models:
        previous_model = _session_models[session_id]
        if previous_model != model:
            logger.info(f"🔄 Model switch detected ({previous_model} → {model}), clearing history")
            _message_histories.pop(session_id, None)
            return []
    return _message_histories.get(session_id, [])


async def update_message_history_with_model(
    session_id: str, messages: list, model: str | None = None
):
    """Update message history with new messages and track the model used.

    Stores only user/assistant messages for conversation continuity.
    The agent adds its own system prompt on each run.
    Also tracks the model used to detect model switches.
    """
    await _cleanup_old_sessions()

    # Track the model used for this session
    if model:
        _session_models[session_id] = model

    # Filter out system prompt messages - agent adds its own
    from pydantic_ai.messages import ModelRequest, SystemPromptPart

    filtered = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            # Remove SystemPromptPart from requests, keep user parts
            non_system_parts = [p for p in msg.parts if not isinstance(p, SystemPromptPart)]
            if non_system_parts:
                filtered.append(ModelRequest(parts=non_system_parts))
        else:
            filtered.append(msg)

    _message_histories[session_id] = filtered
    _session_timestamps[session_id] = datetime.now()


def clear_session_state(session_id: str) -> bool:
    """Clear all server-side state for a session.

    Called when the frontend "Clear" button is pressed to keep
    backend and frontend in sync.

    Returns True if the session existed and was cleared.
    """
    existed = session_id in _message_histories or session_id in _session_timestamps
    _message_histories.pop(session_id, None)
    _session_timestamps.pop(session_id, None)
    _session_models.pop(session_id, None)
    if existed:
        logger.info(f"🧹 Session {session_id[:8]}... cleared by client")
    return existed


async def stream_agent_response(
    message: str,
    session_id: Optional[str] = None,
    model: Optional[str] = None,
) -> AsyncGenerator[dict, None]:
    """
    Stream agent responses using the RAG agent with dependency injection.

    Creates a new RAG context with all dependencies, then creates an agent instance
    with proper typing for tools to access context via RunContext[RAGContext].

    Features semantic query caching to avoid redundant LLM calls for similar queries.
    Cache is checked before running the agent, and responses are cached after completion.

    Args:
        message: User's message/query
        session_id: Optional session ID for conversation history
        model: Optional LLM model override (creates new agent if different from default)

    Yields:
        dict: Event data with type and content
    """
    try:
        t_start = perf_counter()

        # Get singleton app state (shared agent, db_client, embedder)
        app_state = _get_app_state()

        # Create per-request RAGContext using shared singleton resources
        # The context wraps shared resources but has per-request mutable state
        rag_context = app_state.create_rag_context()

        logger.info("RAG context initialized with shared singleton resources")

        # === SEMANTIC CACHE CHECK ===
        # Only check cache for fresh conversations (no history) and default agent
        # This avoids caching multi-turn conversations or specialized agent responses
        semantic_cache = _get_semantic_cache()
        query_embedding: list[float] | None = None
        cache_eligible = (
            semantic_cache is not None
            and session_id is None  # Fresh queries only, no conversation context
            and not message.startswith("@")  # Skip @agent mentions
        )

        if cache_eligible:
            # Generate embedding for cache lookup
            query_embedding = await app_state.embedder.embed_query(message)

            # Check cache for similar query
            cache_entry = await semantic_cache.get(query_embedding)
            if cache_entry:
                logger.info(
                    f"🎯 Cache HIT: similarity={cache_entry.similarity:.3f}, "
                    f"query='{cache_entry.query_text[:40]}...'"
                )

                # Stream cached response as tokens (simulate streaming for UX consistency)
                cached_content = cache_entry.response.get("content", "")
                # Yield in small chunks for smooth streaming effect
                chunk_size = 20
                for i in range(0, len(cached_content), chunk_size):
                    yield {"type": "token", "content": cached_content[i : i + chunk_size]}
                    await asyncio.sleep(0.01)  # Small delay for streaming effect

                # Yield cached sources if available (sorted by best relevance desc)
                if cache_entry.sources:
                    sorted_sources = sorted(
                        cache_entry.sources,
                        key=_best_relevance_score,
                        reverse=True,
                    )
                    yield {
                        "type": "sources",
                        "content": "",
                        "sources": sorted_sources,
                        "cited_indices": [],
                        "from_cache": True,
                    }

                # Indicate cache hit in done event
                yield {"type": "done", "content": "", "from_cache": True}
                return  # Exit early, no need to run agent

        # Pass precomputed embedding to RAG context to avoid re-embedding in search tool
        if query_embedding is not None:
            rag_context.precomputed_embedding = query_embedding
            rag_context.precomputed_embedding_query = message.strip()

        t_cache = perf_counter()
        cache_ms = (t_cache - t_start) * 1000
        logger.info(
            f"⏱️ cache_check: {cache_ms:.0f}ms", extra={"timing_ms": cache_ms, "step": "cache_check"}
        )

        # Parse @agent mention and get appropriate agent
        # Example: "@weather Weather in Paris?" → agent_id="weather", clean_message="Weather in Paris?"
        agent_id = None
        clean_message = message
        if app_state.agent_switcher:
            agent_id, clean_message = app_state.agent_switcher.parse_agent_mention(message)
            if agent_id:
                logger.info(f"🔀 Agent switch detected: @{agent_id}")

        # Use singleton agent or create new agent with model/agent override
        # Priority: @agent resolved first, then model override applied on top
        effective_model = model if model else settings.llm.model

        # Resolve the effective agent (the default agent when there is no @mention) for model
        # validation and smart routing
        from packages.core.agents import get_effective_config

        agent_config = None
        if agent_id or app_state.agent_switcher:
            agent_config = get_effective_config(agent_id or "rag")
        if (
            agent_config
            and agent_config.allowed_models
            and effective_model not in agent_config.allowed_models
        ):
            yield {
                "type": "error",
                "content": f"Model '{effective_model}' is not allowed for this agent.",
            }
            return

        # Smart routing: use cheap model for simple queries, premium for complex.
        # The UI always sends the agent's default model, so treat it like "no model chosen".
        agent_default_model = (agent_config.model if agent_config else None) or settings.llm.model
        if not model or model == agent_default_model:
            complexity = classify_query_complexity(clean_message)
            routed_model = (
                settings.llm.complex_model if complexity == "complex" else effective_model
            )
            # Only apply smart routing if the routed model is allowed for this agent
            if agent_config and agent_config.allowed_models:
                if routed_model not in agent_config.allowed_models:
                    logger.info(
                        f"🧠 Smart routing: {routed_model} blocked by allowed_models, "
                        f"keeping {effective_model}"
                    )
                    routed_model = effective_model
            if routed_model != effective_model:
                logger.info(f"🧠 Smart routing: {complexity} → {routed_model}")
                effective_model = routed_model

        if agent_id and app_state.agent_switcher:
            # Use agent from switcher (cached or creates new with agent's default model)
            rag_agent = app_state.agent_switcher.switch_to(agent_id)
            logger.info(f"🤖 Using agent: {agent_id}")
            # If model differs (user override or smart routing), create fresh agent with config
            if effective_model != settings.llm.model:
                config = app_state.agent_switcher.get_current_config()
                if config:
                    logger.info(f"🔀 Agent @{agent_id} + model: {effective_model}")
                    rag_agent = create_rag_agent(
                        system_prompt=config.system_prompt,
                        enabled_tools=config.enabled_tools,
                        enabled_toolsets=config.enabled_toolsets,
                        enabled_skills=config.enabled_skills,
                        model=effective_model,
                    )
        elif effective_model != settings.llm.model:
            logger.info(f"Using model: {effective_model}")
            rag_agent = create_rag_agent(model=effective_model)
        else:
            # Default to RAG agent for plain messages (no @mention)
            # Never read mutable singleton state — it leaks across requests
            if app_state.agent_switcher:
                rag_agent = app_state.agent_switcher.switch_to("rag")
                agent_id = "rag"
            else:
                rag_agent = app_state.agent

        # === EMIT AGENT USED EVENT ===
        # Notify frontend which agent is actually handling the request
        effective_agent_id = (
            agent_id
            if agent_id
            else (app_state.agent_switcher.current_agent_id if app_state.agent_switcher else "rag")
        )
        yield {"type": "agent_used", "content": effective_agent_id}

        # Get existing message history for this session
        # Pass model to detect model switches and clear incompatible history
        message_history = []
        if session_id:
            message_history = get_message_history(session_id, model=effective_model)

        # Strip tool call/return parts from RAG history so the LLM always
        # calls search_knowledge_base fresh (prevents reusing stale results)
        if message_history:
            raw_len = len(message_history)
            message_history = _filter_history_for_rag(message_history, current_query=clean_message)
            if len(message_history) != raw_len:
                logger.info(
                    f"🧹 Filtered history: {raw_len} → {len(message_history)} msgs (tool parts stripped)"
                )

        agent_label = f"@{agent_id}" if agent_id else "default"
        logger.info(
            f"🚀 Agent run ({agent_label}): '{clean_message[:50]}...' (history: {len(message_history)} msgs)"
        )

        # Run agent with streaming and message history
        # Use clean_message (without @agent prefix) for the actual query
        async with asyncio.timeout(STREAM_TIMEOUT_SECONDS):
            # Only send parallel_tool_calls for providers that support it
            # OpenRouter models (Mistral, Qwen3) don't support this parameter
            is_openrouter = MODEL_PROVIDERS.get(effective_model) == "openrouter"
            model_settings = {} if is_openrouter else {"parallel_tool_calls": True}

            # Use agent-specific temperature (from overrides) or fall back to global default
            agent_temperature = settings.llm.temperature
            if agent_id and app_state.agent_switcher:
                agent_config = app_state.agent_switcher.get_current_config()
                if agent_config:
                    agent_temperature = agent_config.temperature
            model_settings["temperature"] = agent_temperature

            async with _run_stream_capped(
                rag_agent,
                clean_message,
                message_history,
                deps=rag_context,
                model_settings=model_settings,
            ) as result:
                # === EMIT TOOL CALLS FIRST ===
                # Tool calls have already executed by the time we enter this context
                # Emit them immediately so frontend receives them even if text streaming times out
                from pydantic_ai.messages import (
                    ModelRequest,
                    ModelResponse,
                    ToolCallPart,
                    ToolReturnPart,
                )

                all_messages = result.all_messages()

                # Only process NEW messages from this turn
                # Skip messages that were already in history to avoid showing
                # tool calls from previous agents (e.g., weather tool after switch to RAG)
                new_messages = all_messages[len(message_history) :]

                # Collect tool calls with their results
                tool_calls_with_results: list[dict] = []
                tool_results_by_id: dict[str, str] = {}

                # First pass: collect all tool results by tool_call_id
                for msg in new_messages:
                    if isinstance(msg, ModelRequest):
                        for part in msg.parts:
                            if isinstance(part, ToolReturnPart):
                                tool_results_by_id[part.tool_call_id] = part.content

                # Second pass: collect tool calls and match with results
                for msg in new_messages:
                    if isinstance(msg, ModelResponse):
                        for part in msg.parts:
                            if isinstance(part, ToolCallPart):
                                tool_result = tool_results_by_id.get(part.tool_call_id)
                                tool_calls_with_results.append(
                                    {
                                        "part": part,
                                        "result": tool_result,
                                    }
                                )

                # Observability: the agent may answer without searching when no documents are
                # needed, but for a knowledge question that would be a hallucination risk
                if not tool_calls_with_results and effective_agent_id == "rag":
                    logger.info(
                        "RAG agent answered without searching "
                        f"(history: {len(message_history)} msgs)"
                    )

                t_tools = perf_counter()
                tool_phase_ms = (t_tools - t_start) * 1000
                if tool_calls_with_results:
                    logger.info(
                        f"⏱️ agent_tool_phase: {tool_phase_ms:.0f}ms ({len(tool_calls_with_results)} tool call(s))",
                        extra={"timing_ms": tool_phase_ms, "step": "agent_tool_phase"},
                    )

                # Emit tool calls BEFORE streaming text
                for tool_data in tool_calls_with_results:
                    try:
                        tool_part = tool_data["part"]
                        tool_result = tool_data["result"]
                        tool_name = tool_part.tool_name
                        tool_args = tool_part.args_as_dict() if tool_part.args else {}

                        logger.info(f"🔧 Emitting tool_call: {tool_name} with args: {tool_args}")
                        yield {
                            "type": "tool_call",
                            "tool_name": tool_name,
                            "tool_args": tool_args,
                            "tool_result": tool_result,  # Include the result for debug display
                            "execution_time_ms": round(tool_phase_ms),
                        }
                    except Exception as tool_err:
                        logger.error(f"Tool event error: {tool_err}")

                # === THEN STREAM TEXT ===
                # Even if this times out, tool calls have already been sent to frontend
                async for text in result.stream_text(delta=True):
                    yield {"type": "token", "content": text}

                # Update message history with the new messages and track model
                if session_id:
                    await update_message_history_with_model(
                        session_id, result.all_messages(), model=effective_model
                    )

                # Extract cited source indices from complete response
                final_text = await result.get_output()
                cited_indices = extract_cited_indices(final_text)
                rag_context.cited_source_indices = cited_indices

        t_stream = perf_counter()
        stream_ms = (t_stream - t_tools) * 1000
        logger.info(
            f"⏱️ agent_stream_phase: {stream_ms:.0f}ms",
            extra={"timing_ms": stream_ms, "step": "agent_stream_phase"},
        )

        # Get sources after streaming completes
        sources = get_last_sources(rag_context)

        # === CITATION VALIDATION ===
        # Validate that citations reference existing sources (anti-hallucination)
        if sources and cited_indices:
            valid_indices = set(range(1, len(sources) + 1))
            invalid_citations = cited_indices - valid_indices
            if invalid_citations:
                logger.warning(
                    f"⚠️ Invalid citations detected: {sorted(invalid_citations)} "
                    f"(valid range: 1-{len(sources)})"
                )

        # Detect refusal responses — don't show sources for off-topic queries
        # Safe: legitimate answers always have cited_indices (system prompt requires citations)
        is_refusal = (
            not cited_indices  # No citations = LLM didn't use sources
            and any(
                phrase in final_text.lower()
                for phrase in [
                    "ne fait pas partie de mon domaine",
                    "ne peux pas vous aider",
                    "hors périmètre",
                    "pas partie de mon domaine d'expertise",
                    "hors perimetre",
                    "pas dans mon domaine",
                    "pas trouvé cette information",
                    "en dehors de mon périmètre",
                    "en dehors de mon perimetre",
                    "could not find this information in the indexed documents",
                    "i cannot help you with",
                    "not part of my knowledge base",
                    "outside the scope of my knowledge base",
                ]
            )
        )

        if is_refusal and sources:
            logger.info(f"🚫 Suppressing {len(sources)} sources for refusal response")

        # Keep citation order: the frontend maps cited [n] to the n-th source, so sources of
        # all the turn's searches must not be re-sorted by relevance here
        shown_sources = []
        if sources and not is_refusal:
            shown_sources = sources
            logger.info(f"📚 Returning {len(shown_sources)} sources")

            # === CONFIDENCE WARNING ===
            # Emit warning if max similarity is below confidence threshold
            # This helps users understand when responses may be less reliable
            max_sim = max(s.get("similarity", 0) for s in shown_sources)
            if max_sim < 0.55:
                logger.warning(f"⚠️ Low confidence response: max_similarity={max_sim:.3f}")
                yield {
                    "type": "confidence_warning",
                    "content": "Answer based on moderate-confidence sources",
                    "max_similarity": max_sim,
                }

            yield {
                "type": "sources",
                "content": "",
                "sources": shown_sources,
                "cited_indices": list(cited_indices),
                "highlight_keywords": rag_context.last_search_keywords,
            }
        elif not is_refusal:
            logger.warning("⚠️ No sources retrieved - tool may not have been called")

        # === SEMANTIC CACHE STORAGE ===
        # Store successful responses in cache for future similar queries
        # Don't cache refusal responses (off-topic queries shouldn't pollute cache)
        if cache_eligible and query_embedding and sources and not is_refusal:
            try:
                # Prepare response for caching
                cache_response = {
                    "content": final_text,
                    "model": effective_model,
                }

                # Store in cache (fire-and-forget, don't block response)
                cache_id = await semantic_cache.set(
                    query_text=clean_message,
                    query_embedding=query_embedding,
                    response=cache_response,
                    sources=shown_sources,
                    model_version=effective_model,
                )
                if cache_id:
                    logger.info(
                        f"💾 Cache SET: id={cache_id[:8]}..., query='{clean_message[:40]}...'"
                    )
            except Exception as cache_err:
                # Cache failures should not break the response
                logger.warning(f"Cache storage failed (non-fatal): {cache_err}")

        # Send completion event
        total_ms = (perf_counter() - t_start) * 1000
        logger.info(
            f"⏱️ TOTAL stream_agent_response: {total_ms:.0f}ms "
            f"(cache={cache_ms:.0f}ms, tools={tool_phase_ms:.0f}ms, stream={stream_ms:.0f}ms)",
            extra={
                "timing_ms": total_ms,
                "step": "stream_agent_response_total",
                "step_timings": {
                    "cache_ms": round(cache_ms),
                    "tool_phase_ms": round(tool_phase_ms),
                    "stream_ms": round(stream_ms),
                },
            },
        )
        yield {"type": "done", "content": ""}

    except UsageLimitExceeded:
        # Cap reached and the forced final answer still tried to call a tool: refuse, no sources
        logger.warning("🛑 Tool-call cap reached without an answer, sending the refusal message")
        yield {"type": "token", "content": CAP_REFUSAL_MESSAGE}
        yield {"type": "done", "content": ""}

    except Exception as e:
        # Bug 6 fix: Log exceptions for debugging (was silent before)
        logger.error(f"❌ Stream error: {e}", exc_info=True)
        # Send error event to frontend
        yield {"type": "error", "content": "An internal error occurred. Please try again."}
