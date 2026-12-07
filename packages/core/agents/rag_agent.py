"""RAG Agent - Knowledge base search."""

from packages.config import settings
from packages.core.agents import AgentConfig, register_agent

RAG_AGENT = AgentConfig(
    id="rag",
    name="Documents Agent",
    icon="📚",
    system_prompt=settings.llm.system_prompt,
    enabled_tools=["search_knowledge_base"],
    # The configured default and complex-query models, so LLM_MODEL / LLM_COMPLEX_MODEL just work
    allowed_models=list(dict.fromkeys([settings.llm.model, settings.llm.complex_model])),
    temperature=settings.llm.temperature,  # Use env config (0.1 for deterministic)
    description="Assistant with access to the knowledge base only",
    aliases=["assistant", "default", "kb"],
)

register_agent(RAG_AGENT)
