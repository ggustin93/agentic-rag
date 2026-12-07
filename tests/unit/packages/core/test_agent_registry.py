"""The README recipe for adding an agent: register_agent + register_tool + enabled_tools."""

from packages.core import agents, tools
from packages.core.agents import AgentConfig, get_agent_config, register_agent
from packages.core.tools import get_tools, register_tool


async def _my_tool(ctx, query: str) -> str:
    return query


def test_registered_agent_is_returned_with_only_its_enabled_tools(monkeypatch):
    monkeypatch.setattr(agents, "AGENTS", dict(agents.AGENTS))
    monkeypatch.setattr(tools, "_AVAILABLE_TOOLS", dict(tools._AVAILABLE_TOOLS))
    register_tool("my_tool", _my_tool)
    config = AgentConfig(
        id="my_agent",
        name="My Agent",
        icon="x",
        system_prompt="You are ...",
        enabled_tools=["my_tool"],
        aliases=["mine"],
    )

    register_agent(config)

    assert get_agent_config("my_agent") is config
    assert get_agent_config("mine") is config
    assert get_tools(config.enabled_tools) == [_my_tool]


def test_rag_agent_accepts_the_configured_models():
    """A custom LLM_MODEL (e.g. an Ollama model) must not be rejected by the rag allowlist."""
    from packages.config import settings
    from packages.core.agents.rag_agent import RAG_AGENT

    assert settings.llm.model in RAG_AGENT.allowed_models
    assert settings.llm.complex_model in RAG_AGENT.allowed_models
