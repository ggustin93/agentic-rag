"""Skills registry for RAG agent (extension point, empty by default).

Skills use pydantic-ai-skills (SkillsToolset) for progressive disclosure:
LLM calls load_skill -> reads instructions -> calls run_skill_script.

To add a skill:
1. Create a module in this package that builds a ``SkillsToolset``
   (requires the optional ``pydantic-ai-skills`` dependency).
2. Register it in ``_AVAILABLE_SKILL_TOOLSETS`` under a name, e.g.
   ``_AVAILABLE_SKILL_TOOLSETS["my_skill"] = my_skills_toolset``.
3. Enable it with ``create_rag_agent(enabled_skills=["my_skill"])``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pydantic_ai_skills import SkillsToolset

_AVAILABLE_SKILL_TOOLSETS: dict[str, SkillsToolset] = {}


def get_skill_toolsets(enabled: list[str] | None = None) -> list[SkillsToolset]:
    """Get SkillsToolsets by name.

    Args:
        enabled: Names to include. None = no skills (opt-in, not all).

    Returns:
        List of SkillsToolset instances (empty until a skill is registered).
    """
    if enabled is None:
        return []
    return [_AVAILABLE_SKILL_TOOLSETS[n] for n in enabled if n in _AVAILABLE_SKILL_TOOLSETS]


def list_available_skills() -> list[str]:
    """List names of all registered skill toolsets."""
    return list(_AVAILABLE_SKILL_TOOLSETS.keys())


__all__ = [
    "get_skill_toolsets",
    "list_available_skills",
]
