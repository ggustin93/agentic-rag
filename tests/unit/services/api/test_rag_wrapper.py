"""stream_agent_response: error branch, model allowlist, smart routing and refusal detection."""

import os
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "services", "api")
)
from app.core import rag_wrapper  # noqa: E402

from packages.core.agents import ensure_agents_registered, get_effective_config  # noqa: E402

COMPLEX_MESSAGE = "Compare the options and explain the difference between A and B"
SOURCES = [{"similarity": 0.9, "title": "doc"}]
# Hermetic: a local .env may set LLM_MODEL / LLM_COMPLEX_MODEL
SETTINGS = SimpleNamespace(
    llm=SimpleNamespace(model="gpt-5.4-mini", complex_model="gpt-5.4", temperature=0.1),
    search=SimpleNamespace(max_tool_calls_per_turn=4, out_of_scope_threshold=0.5),
)


class FakeAgent:
    """Agent whose run_stream either raises or streams `answer`."""

    def __init__(self, answer: str | None = None):
        self.answer = answer

    @asynccontextmanager
    async def run_stream(self, *_args, **_kwargs):
        if self.answer is None:
            raise RuntimeError("secret-db-password")
        answer = self.answer

        class Result:
            def all_messages(self):
                return []

            async def stream_text(self, delta=True):
                yield answer

            async def get_output(self):
                return answer

        yield Result()


class FakeSwitcher:
    current_agent_id = "rag"

    def __init__(self, agent):
        self.agent = agent

    def parse_agent_mention(self, message):
        return None, message

    def switch_to(self, _agent_id):
        return self.agent

    def get_current_config(self):
        return get_effective_config("rag")


async def _run(message="hi", model=None, agent=None, created=None):
    ensure_agents_registered()
    agent = agent or FakeAgent()
    state = SimpleNamespace(
        create_rag_context=lambda: SimpleNamespace(
            last_search_keywords=[], cited_source_indices=set()
        ),
        agent_switcher=FakeSwitcher(agent),
        agent=agent,
    )

    def fake_create_rag_agent(**kwargs):
        if created is not None:
            created.append(kwargs["model"])
        return agent

    with (
        patch.object(rag_wrapper, "_get_app_state", return_value=state),
        patch.object(rag_wrapper, "_get_semantic_cache", return_value=None),
        patch.object(rag_wrapper, "settings", SETTINGS),
        patch.object(rag_wrapper, "create_rag_agent", fake_create_rag_agent),
        patch.object(rag_wrapper, "get_last_sources", return_value=SOURCES),
    ):
        return [e async for e in rag_wrapper.stream_agent_response(message, model=model)]


async def test_internal_error_is_generic_and_does_not_leak():
    events = await _run()

    assert events[-1] == {
        "type": "error",
        "content": "An internal error occurred. Please try again.",
    }
    assert "secret-db-password" not in str(events)


async def test_model_outside_default_agent_allowlist_is_rejected():
    events = await _run(model="gpt-5.4-nano")

    assert events == [
        {"type": "error", "content": "Model 'gpt-5.4-nano' is not allowed for this agent."}
    ]


@pytest.mark.parametrize("model", [None, "gpt-5.4-mini"])
async def test_complex_query_is_routed_when_user_kept_the_default_model(model):
    created = []

    await _run(COMPLEX_MESSAGE, model=model, created=created)

    assert created == ["gpt-5.4"]


async def test_complex_query_is_not_routed_when_user_picked_another_model():
    created = []
    config = get_effective_config("rag")
    open_config = SimpleNamespace(**{**vars(config), "allowed_models": None})

    with patch("packages.core.agents.get_effective_config", return_value=open_config):
        await _run(COMPLEX_MESSAGE, model="gpt-5.4-nano", created=created)

    assert created == ["gpt-5.4-nano"]


async def test_refusal_in_french_suppresses_sources():
    agent = FakeAgent("Je n'ai pas trouvé cette information dans les documents indexés.")

    events = await _run(agent=agent)

    assert "sources" not in [e["type"] for e in events]
    assert events[-1]["type"] == "done"


async def test_answer_without_citation_hides_sources():
    """An uncited answer is not supported by the retrieved passages, in any language."""
    events = await _run(agent=FakeAgent("I can't answer that from the knowledge base."))

    assert "sources" not in [e["type"] for e in events]
