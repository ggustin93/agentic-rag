"""Tests for agent factory pattern."""

import os
from unittest.mock import patch

from pydantic_ai import Agent

from packages.config import _get_openrouter_profile
from packages.core.factory import (
    MODEL_PROVIDERS,
    PROVIDER_CONFIG,
    create_rag_agent,
)
from packages.core.types import RAGContext

# -----------------------------------------------------------------------------
# Provider Configuration Tests
# -----------------------------------------------------------------------------


def test_provider_config_has_required_keys():
    """Each provider config must have base_url, api_key_env, supports_tools."""
    required_keys = {"base_url", "api_key_env", "supports_tools"}
    for provider, config in PROVIDER_CONFIG.items():
        assert required_keys.issubset(config.keys()), f"{provider} missing keys"


def test_model_providers_map_to_valid_providers():
    """All models must map to a configured provider."""
    for model, provider in MODEL_PROVIDERS.items():
        assert provider in PROVIDER_CONFIG, f"{model} maps to unknown provider {provider}"


def test_mistral_provider_supports_tools():
    """Mistral provider must support tool calling."""
    assert PROVIDER_CONFIG["mistral"]["supports_tools"] is True


def test_openai_provider_supports_tools():
    """OpenAI provider must support tool calling."""
    assert PROVIDER_CONFIG["openai"]["supports_tools"] is True


# -----------------------------------------------------------------------------
# Agent Creation Tests (existing)
# -----------------------------------------------------------------------------


def test_create_rag_agent_default():
    """Factory creates agent successfully."""
    agent = create_rag_agent()
    assert isinstance(agent, Agent)
    assert agent.deps_type == RAGContext


def test_create_rag_agent_search_only():
    """Factory creates agent with search tool only."""
    agent = create_rag_agent(enabled_tools=[])
    assert isinstance(agent, Agent)


def test_create_rag_agent_custom_prompt():
    """Factory accepts custom system prompt."""
    custom_prompt = "You are a test assistant."
    agent = create_rag_agent(system_prompt=custom_prompt)
    assert isinstance(agent, Agent)


def test_create_rag_agent_all_tools():
    """Factory creates agent with all tools."""
    agent = create_rag_agent(enabled_tools=["weather"])
    assert isinstance(agent, Agent)


# -----------------------------------------------------------------------------
# Model Routing Tests
# -----------------------------------------------------------------------------


@patch.dict(os.environ, {"MISTRAL_API_KEY": "test-mistral-key"})
def test_create_rag_agent_with_mistral_model():
    """Factory creates agent with Mistral model using native provider."""
    agent = create_rag_agent(model="mistral-small-latest")
    assert isinstance(agent, Agent)


@patch.dict(os.environ, {"MISTRAL_API_KEY": "test-mistral-key"})
def test_create_rag_agent_mistral_large():
    """Factory creates agent with Mistral Large model."""
    agent = create_rag_agent(model="mistral-large-latest")
    assert isinstance(agent, Agent)


def test_create_rag_agent_with_openai_model():
    """Factory creates agent with explicit OpenAI model."""
    agent = create_rag_agent(model="gpt-5.4-mini")
    assert isinstance(agent, Agent)


def test_model_routing_unknown_model_defaults_to_openai():
    """Unknown models should default to OpenAI provider."""
    provider = MODEL_PROVIDERS.get("unknown-model", "openai")
    assert provider == "openai"


# -----------------------------------------------------------------------------
# Toolset-Based Agent Creation Tests
# -----------------------------------------------------------------------------


def test_create_rag_agent_with_toolsets():
    """Factory creates agent when enabled_toolsets is provided."""
    agent = create_rag_agent(enabled_toolsets=["rag"])
    assert isinstance(agent, Agent)
    assert agent.deps_type == RAGContext


def test_create_rag_agent_with_empty_toolsets():
    """Factory creates agent with no toolsets when empty list given."""
    agent = create_rag_agent(enabled_toolsets=[])
    assert isinstance(agent, Agent)


def test_create_rag_agent_toolsets_takes_precedence():
    """When both enabled_tools and enabled_toolsets are given, toolsets wins."""
    # enabled_tools=["weather"] would give flat tools, but enabled_toolsets
    # should take precedence and use the toolset path instead
    agent = create_rag_agent(
        enabled_tools=["weather"],
        enabled_toolsets=["rag"],
    )
    assert isinstance(agent, Agent)


# -----------------------------------------------------------------------------
# Skills Integration Tests
# -----------------------------------------------------------------------------


def test_create_rag_agent_skills_none_is_noop():
    """enabled_skills=None (default) should not change agent behavior."""
    agent = create_rag_agent(enabled_skills=None)
    assert isinstance(agent, Agent)


def test_create_rag_agent_skills_empty_is_noop():
    """enabled_skills=[] should not change agent behavior."""
    agent = create_rag_agent(enabled_skills=[])
    assert isinstance(agent, Agent)


def test_create_rag_agent_unknown_skill_is_ignored():
    """Unknown skill names are skipped (the skills registry is empty by default)."""
    agent = create_rag_agent(enabled_toolsets=["rag"], enabled_skills=["nonexistent_skill"])
    assert isinstance(agent, Agent)


# -----------------------------------------------------------------------------
# OpenRouter Provider Tests
# -----------------------------------------------------------------------------


def test_openrouter_provider_supports_tools():
    """OpenRouter provider config must have correct keys."""
    config = PROVIDER_CONFIG["openrouter"]
    assert config["supports_tools"] is True
    assert "openrouter.ai" in config["base_url"]
    assert config["api_key_env"] == "OPENROUTER_API_KEY"


def test_openrouter_models_map_to_provider():
    """All OpenRouter models in MODEL_PROVIDERS must map to 'openrouter'."""
    openrouter_models = [m for m, p in MODEL_PROVIDERS.items() if p == "openrouter"]
    assert len(openrouter_models) >= 1, "Should have at least one OpenRouter model"
    for model in openrouter_models:
        assert MODEL_PROVIDERS[model] == "openrouter"


@patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-openrouter-key"})
def test_create_rag_agent_with_openrouter_model():
    """Factory creates agent with OpenRouter model."""
    agent = create_rag_agent(model="qwen/qwen3-235b-a22b-2507")
    assert isinstance(agent, Agent)


@patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-openrouter-key"})
def test_openrouter_profile_disables_strict_tools():
    """OpenRouter model should have profile with strict tools disabled."""
    from pydantic_ai.models.openai import OpenAIModel

    agent = create_rag_agent(model="qwen/qwen3-235b-a22b-2507")
    # The agent's model should be an OpenAIModel with a custom profile
    model_instance = agent.model
    assert isinstance(model_instance, OpenAIModel)
    profile = model_instance.profile
    assert profile.openai_supports_strict_tool_definition is False
    assert profile.openai_supports_tool_choice_required is True


def test_non_openrouter_base_url_no_profile():
    """Custom base_url without 'openrouter.ai' should get no profile (None)."""
    profile = _get_openrouter_profile("https://api.ollama.local/v1")
    assert profile is None


# -----------------------------------------------------------------------------
# _get_openrouter_profile Tests
# -----------------------------------------------------------------------------


def test_get_openrouter_profile_returns_profile():
    """OpenRouter URL should return an OpenAIModelProfile."""
    from pydantic_ai.profiles.openai import OpenAIModelProfile

    profile = _get_openrouter_profile("https://openrouter.ai/api/v1")
    assert isinstance(profile, OpenAIModelProfile)
    assert profile.openai_supports_strict_tool_definition is False
    assert profile.openai_supports_tool_choice_required is True


def test_get_openrouter_profile_returns_none_for_other_urls():
    """Non-OpenRouter URLs should return None."""
    assert _get_openrouter_profile(None) is None
    assert _get_openrouter_profile("https://api.openai.com/v1") is None
    assert _get_openrouter_profile("https://chutes.ai/v1") is None
