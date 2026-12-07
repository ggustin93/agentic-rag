"""Agent factory for consistent RAG agent creation."""

import os

from pydantic_ai import Agent

from packages.config import _get_openrouter_kwargs, _get_openrouter_profile, settings
from packages.core.skills import get_skill_toolsets
from packages.core.tools import get_tools, get_toolsets
from packages.core.types import RAGContext

# Provider configuration for model routing
PROVIDER_CONFIG = {
    "openai": {
        "base_url": None,  # Use default OpenAI API
        "api_key_env": "OPENAI_API_KEY",
        "supports_tools": True,
    },
    "mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "api_key_env": "MISTRAL_API_KEY",
        "supports_tools": True,  # Mistral AI supports function calling
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "supports_tools": True,
    },
}

# Model to provider mapping
MODEL_PROVIDERS = {
    "gpt-5.4-mini": "openai",
    "gpt-5.4-nano": "openai",
    "gpt-5.4": "openai",
    "mistral-small-latest": "mistral",
    "mistral-large-latest": "mistral",
    "mistralai/mistral-small-3.2-24b-instruct": "openrouter",
    "mistralai/mistral-small-3.1-24b-instruct:free": "openrouter",
    "mistralai/mistral-nemo": "openrouter",
    "qwen/qwen3-235b-a22b-2507": "openrouter",
}


def create_rag_agent(
    system_prompt: str | None = None,
    enabled_tools: list[str] | None = None,
    enabled_toolsets: list[str] | None = None,
    enabled_skills: list[str] | None = None,
    deps_type=RAGContext,
    model: str | None = None,
) -> Agent:
    """Create RAG agent with consistent configuration.

    Args:
        system_prompt: Override default system prompt
        enabled_tools: List of tool names to enable (flat).
                      None = all tools, [] = search only
        enabled_toolsets: List of toolset group names to enable.
                         When provided, uses FunctionToolset-based grouping
                         and takes precedence over enabled_tools.
        enabled_skills: List of skill toolset names to enable (opt-in).
                       None = no skills, [] = no skills.
                       Skills are additive to tools/toolsets.
        deps_type: Dependency type (RAGContext or None)
        model: Override LLM model (routes to correct provider automatically)

    Returns:
        Configured Agent instance
    """
    prompt = system_prompt or settings.llm.system_prompt

    # Create model instance and determine provider capabilities
    supports_tools = True
    if model:
        # Route to correct provider based on model
        provider_name = MODEL_PROVIDERS.get(model, "openai")
        provider_config = PROVIDER_CONFIG.get(provider_name, PROVIDER_CONFIG["openai"])

        base_url = provider_config["base_url"]
        api_key = (
            os.getenv(provider_config["api_key_env"])
            or os.getenv("LLM_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or ""
        )
        supports_tools = provider_config.get("supports_tools", True)

        if provider_name == "mistral":
            # Native Mistral support with proper tool calling
            from pydantic_ai.models.mistral import MistralModel
            from pydantic_ai.providers.mistral import MistralProvider

            mistral_provider = MistralProvider(api_key=api_key)
            model_instance = MistralModel(model, provider=mistral_provider)
        elif base_url:
            # Custom provider (OpenAI-compatible APIs)
            from openai import AsyncOpenAI
            from pydantic_ai.models.openai import OpenAIModel
            from pydantic_ai.providers.openai import OpenAIProvider

            client = AsyncOpenAI(
                base_url=base_url,
                api_key=api_key,
                **_get_openrouter_kwargs(base_url),
            )
            provider = OpenAIProvider(openai_client=client)
            # profile=None is fine — PydanticAI uses default profile for non-OpenRouter
            profile = _get_openrouter_profile(base_url)
            model_instance = OpenAIModel(model, provider=provider, profile=profile)
        else:
            # Default OpenAI
            model_instance = model
    else:
        # Use default model from settings
        model_instance = settings.llm.create_model()

    # Resolve skill toolsets (independent of tools/toolsets choice)
    skill_toolsets = get_skill_toolsets(enabled_skills) if supports_tools else []

    # Determine tools vs toolsets
    if enabled_toolsets is not None:
        # New path: use FunctionToolsets
        toolsets = get_toolsets(enabled_toolsets) if supports_tools else []
        all_toolsets = toolsets + skill_toolsets
        agent = Agent(
            model_instance,
            deps_type=deps_type,
            system_prompt=prompt,
            toolsets=all_toolsets or None,
        )
    else:
        # Existing path: flat tool list (backward compat)
        if supports_tools:
            tools = get_tools(
                enabled_tools if enabled_tools is not None else settings.enabled_tools
            )
        else:
            tools = []
        agent = Agent(
            model_instance,
            deps_type=deps_type,
            system_prompt=prompt,
            tools=tools,
            toolsets=skill_toolsets or None,
        )

    # Attach skill instructions hooks (progressive disclosure)
    for st in skill_toolsets:

        @agent.instructions
        async def _add_skill_instructions(ctx, _st=st):
            return await _st.get_instructions(ctx)

    return agent
