"""Tool registry for RAG agent.

Available Tools:
- search_knowledge_base: Semantic search over knowledge base
- weather: Weather information via Open-Meteo API

Available Toolsets (FunctionToolset groupings):
- rag: search_knowledge_base
- weather: get_weather

Add your own with ``register_tool`` (see below).
"""

from pydantic_ai import FunctionToolset

from packages.core.tools.search_knowledge_base import search_knowledge_base
from packages.core.tools.weather_tool import get_weather

# Tool registry (flat, backward-compatible)
_AVAILABLE_TOOLS = {
    "search_knowledge_base": search_knowledge_base,
    "weather": get_weather,
}

# Toolset registry (grouped via FunctionToolset)
rag_toolset = FunctionToolset(tools=[search_knowledge_base])
weather_toolset = FunctionToolset(tools=[get_weather])

_AVAILABLE_TOOLSETS: dict[str, FunctionToolset] = {
    "rag": rag_toolset,
    "weather": weather_toolset,
}


def get_toolsets(enabled: list[str] | None = None) -> list[FunctionToolset]:
    """Get FunctionToolsets by name.

    Args:
        enabled: Toolset names to include. None = all available.

    Returns:
        List of FunctionToolset instances.

    Examples:
        >>> get_toolsets()  # All available toolsets
        [rag_toolset, weather_toolset, ...]

        >>> get_toolsets(["rag"])  # Only RAG toolset
        [rag_toolset]

        >>> get_toolsets([])  # No toolsets
        []
    """
    if enabled is None:
        return list(_AVAILABLE_TOOLSETS.values())
    return [_AVAILABLE_TOOLSETS[name] for name in enabled if name in _AVAILABLE_TOOLSETS]


def get_tools(enabled_tools: list[str] | None = None) -> list:
    """Get list of tools for agent.

    Args:
        enabled_tools: List of tool names to enable.
                      If None, returns all available tools.
                      If list, returns ONLY the specified tools (strict isolation).

    Returns:
        List of tool functions

    Examples:
        >>> get_tools()  # All available tools
        [search_knowledge_base, get_weather, ...]

        >>> get_tools(["weather"])  # ONLY weather (strict isolation)
        [get_weather]

        >>> get_tools(["search_knowledge_base"])  # RAG search only
        [search_knowledge_base]
    """
    if enabled_tools is None:
        # Default: all tools
        return list(_AVAILABLE_TOOLS.values())

    # Strict isolation: ONLY return explicitly enabled tools
    tools = []
    for tool_name in enabled_tools:
        if tool_name in _AVAILABLE_TOOLS:
            tools.append(_AVAILABLE_TOOLS[tool_name])

    return tools


def register_tool(name: str, tool_fn):
    """Register a new tool.

    Args:
        name: Tool identifier
        tool_fn: Async function with RunContext[RAGContext] signature

    Example:
        >>> from packages.core.tools import register_tool
        >>> register_tool("my_api", fetch_my_api)
    """
    _AVAILABLE_TOOLS[name] = tool_fn


__all__ = [
    "search_knowledge_base",
    "get_weather",
    "get_tools",
    "get_toolsets",
    "register_tool",
    "rag_toolset",
    "weather_toolset",
]
