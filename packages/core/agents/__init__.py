"""Agent configuration and registry.

Provides a simple way to define and manage multiple agents with different
prompts and tool access.
"""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path


@dataclass
class AgentConfig:
    """Configuration for an agent."""

    id: str
    name: str
    icon: str
    system_prompt: str
    enabled_tools: list[str] | None = None  # None = all tools
    enabled_toolsets: list[str] | None = None  # None = use enabled_tools path
    enabled_skills: list[str] | None = None  # None = no skills (opt-in)
    allowed_models: list[str] | None = None  # None = all models allowed
    model: str | None = None  # None = use global default (settings.llm.model)
    temperature: float = 0.7
    description: str = ""
    aliases: list[str] = field(default_factory=list)


# Global agent registry
AGENTS: dict[str, AgentConfig] = {}

# Path to agent config overrides file
OVERRIDES_PATH = Path(__file__).parent.parent.parent.parent / "config" / "agent_overrides.json"


def load_overrides() -> dict:
    """Load agent config overrides from JSON file."""
    if OVERRIDES_PATH.exists():
        try:
            return json.loads(OVERRIDES_PATH.read_text())
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def save_overrides(overrides: dict) -> None:
    """Save agent config overrides to JSON file (atomic write)."""
    OVERRIDES_PATH.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(overrides, indent=2) + "\n"
    tmp = OVERRIDES_PATH.with_suffix(".json.tmp")
    tmp.write_text(content)
    tmp.replace(OVERRIDES_PATH)  # Atomic on POSIX


def get_effective_config(agent_id: str) -> AgentConfig | None:
    """Get agent config with overrides applied."""
    config = get_agent_config(agent_id)
    if not config:
        return None
    agent_overrides = load_overrides().get(config.id, {})
    if not agent_overrides:
        return config
    return replace(
        config,
        model=agent_overrides.get("model", config.model),
        temperature=agent_overrides.get("temperature", config.temperature),
    )


def register_agent(config: AgentConfig) -> None:
    """Register an agent configuration."""
    AGENTS[config.id] = config
    # Also register aliases
    for alias in config.aliases:
        AGENTS[alias] = config


def get_agent_config(agent_id: str) -> AgentConfig | None:
    """Get an agent configuration by ID or alias."""
    return AGENTS.get(agent_id)


def list_agents() -> list[dict]:
    """List all registered agents (excluding aliases), with overrides applied."""
    overrides = load_overrides()
    seen_ids = set()
    agents = []
    for config in AGENTS.values():
        if config.id not in seen_ids:
            seen_ids.add(config.id)
            agent_overrides = overrides.get(config.id, {})
            agents.append(
                {
                    "id": config.id,
                    "name": config.name,
                    "icon": config.icon,
                    "description": config.description,
                    "model": agent_overrides.get("model", config.model),
                    "temperature": agent_overrides.get("temperature", config.temperature),
                    "is_default": config.id not in overrides,
                }
            )
    return agents


_builtin_registered = False


def _register_builtin_agents() -> None:
    """Register built-in agents. Called lazily to avoid circular imports."""
    global _builtin_registered
    if _builtin_registered:
        return
    _builtin_registered = True
    # Import triggers registration via register_agent() calls
    from packages.core.agents import (
        rag_agent,  # noqa: F401
        weather_agent,  # noqa: F401
    )


def ensure_agents_registered() -> None:
    """Ensure all built-in agents are registered."""
    _register_builtin_agents()
