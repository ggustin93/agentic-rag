"""System information and configuration API endpoints."""

import json
import os
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from packages.config import settings
from packages.core.factory import MODEL_PROVIDERS

router = APIRouter(prefix="/system", tags=["system"])

# Data directory paths
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Model display info (id -> display properties)
# Provider is derived from MODEL_PROVIDERS in factory.py
# Can be overridden via AVAILABLE_MODELS env var (JSON format)
DEFAULT_MODEL_DISPLAY_INFO = {
    "gpt-5.4-mini": {"name": "GPT-5.4 Mini", "description": "Fast, cost-effective"},
    "gpt-5.4": {"name": "GPT-5.4", "description": "Stronger reasoning, slower"},
}


def _get_model_display_info() -> dict:
    """Get model display info from env var or use defaults.

    Environment Variable:
        AVAILABLE_MODELS: JSON array of model IDs to display in UI dropdown.
                         Example: '["gpt-5.4", "mistral-large-latest"]'
                         If not set, all default models are shown.

    Returns:
        Filtered model display info dict based on AVAILABLE_MODELS env var.
    """
    models_env = os.getenv("AVAILABLE_MODELS")
    if models_env:
        try:
            allowed_models = json.loads(models_env)
            if isinstance(allowed_models, list):
                return {k: v for k, v in DEFAULT_MODEL_DISPLAY_INFO.items() if k in allowed_models}
        except json.JSONDecodeError:
            pass  # Fall through to return all defaults
    return DEFAULT_MODEL_DISPLAY_INFO


@router.get("/config")
async def get_system_config():
    """
    Get current system configuration including LLM, embeddings, chunking, and vector DB settings.

    Returns detailed configuration of the RAG system including:
    - Language model configuration (provider, model, temperature)
    - Embeddings configuration (model, dimensions, provider)
    - Chunking strategy (size, overlap)
    - Vector database information
    """
    # Get embedding dimensions from model name
    embedding_dimensions = 1536  # default for text-embedding-3-small
    if "text-embedding-3-large" in settings.embedding.model:
        embedding_dimensions = 3072
    elif "ada-002" in settings.embedding.model:
        embedding_dimensions = 1536

    return {
        "llm": {
            "model": settings.llm.model,
            "provider": settings.llm.provider,
            "temperature": 0.7,  # Default temperature for chat
        },
        "embeddings": {
            "model": settings.embedding.model,
            "provider": "OpenAI" if not settings.embedding.base_url else "Custom",
            "dimensions": embedding_dimensions,
        },
        "chunking": {
            "strategy": "Recursive Character Text Splitter",
            "chunk_size": settings.chunking.chunk_size,
            "chunk_overlap": settings.chunking.chunk_overlap,
        },
        "vector_db": {
            "provider": "Supabase pgvector",
            "collection": "documents",
        },
        "retrieval": {
            "query_expansion_enabled": settings.search.query_expansion_enabled,
            "query_expansion_model": settings.search.query_expansion_model,
            "title_rerank_enabled": settings.search.title_rerank_enabled,
            "title_rerank_boost": settings.search.title_rerank_boost,
            "rrf_k": settings.search.rrf_k,
            "similarity_threshold": settings.search.similarity_threshold,
            "reranker_enabled": settings.search.reranker_enabled,
            "reranker_model": settings.search.reranker_model,
            "reranker_top_k": settings.search.reranker_top_k,
        },
    }


@router.get("/models")
async def get_available_models(agent_id: str | None = None):
    """
    Get list of available LLM models for user selection.

    Args:
        agent_id: Optional agent ID to get the model configured for that agent
                 (reads from agent_overrides.json).

    Returns a list of models that users can choose from in the chat interface.
    Model provider is derived from MODEL_PROVIDERS in factory.py (single source of truth).
    Models displayed can be filtered via AVAILABLE_MODELS env var.
    """
    models = []

    # Determine current model based on agent override or global default
    if agent_id:
        from packages.core.agents import get_effective_config

        config = get_effective_config(agent_id)
        current_model = config.model if config and config.model else settings.llm.model
    else:
        current_model = settings.llm.model
    model_display_info = _get_model_display_info()

    # Filter by agent's allowed_models if agent_id is provided
    if agent_id:
        from packages.core.agents import get_effective_config

        agent_config = get_effective_config(agent_id)
        if agent_config and agent_config.allowed_models:
            model_display_info = {
                k: v for k, v in model_display_info.items() if k in agent_config.allowed_models
            }

    # Ensure current model is always present in the display info
    if current_model not in model_display_info:
        # Generate a readable short name from the model ID
        # Strip provider prefix (e.g. "mistralai/mistral-small-3.2" -> "mistral-small-3.2")
        short_id = current_model.split("/")[-1] if "/" in current_model else current_model
        pretty = short_id.replace("-", " ").replace("_", " ").title()
        model_display_info[current_model] = {
            "name": pretty,
            "description": "Currently configured model",
        }

    for model_id, display_info in model_display_info.items():
        provider = MODEL_PROVIDERS.get(model_id, "openai")
        models.append(
            {
                "id": model_id,
                "name": display_info["name"],
                "provider": provider,
                "description": display_info["description"],
                "is_current": model_id == current_model,
            }
        )

    return {"models": models, "current": current_model}


@router.get("/agents")
async def get_agents():
    """Get list of registered agents with their default models.

    Returns agent configurations including default LLM model per agent.
    Agents with model=None use the global default (settings.llm.model).
    """
    from packages.core.agents import ensure_agents_registered, list_agents

    ensure_agents_registered()
    return {"agents": list_agents()}


class AgentConfigPatch(BaseModel):
    """Partial update for agent configuration."""

    model: str | None = None
    temperature: float | None = Field(None, ge=0.0, le=2.0)


@router.patch("/agents/{agent_id}/config")
async def update_agent_config(agent_id: str, patch: AgentConfigPatch):
    """Update agent config overrides (model, temperature)."""
    from packages.core.agents import (
        ensure_agents_registered,
        get_agent_config,
        load_overrides,
        save_overrides,
    )

    ensure_agents_registered()
    config = get_agent_config(agent_id)
    if not config:
        raise HTTPException(404, f"Agent '{agent_id}' not found")

    # Validate model against agent's allowed_models (if defined)
    if patch.model is not None:
        if patch.model not in MODEL_PROVIDERS:
            raise HTTPException(400, f"Unknown model '{patch.model}'")
        if config.allowed_models and patch.model not in config.allowed_models:
            raise HTTPException(
                400,
                f"Model '{patch.model}' not allowed for agent '{agent_id}'. "
                f"Allowed: {', '.join(config.allowed_models)}",
            )

    overrides = load_overrides()
    current = overrides.get(config.id, {})

    if patch.model is not None:
        current["model"] = patch.model
    if patch.temperature is not None:
        current["temperature"] = patch.temperature

    # If all values match code defaults, remove the override entry
    if current.get("model") in (None, config.model) and current.get("temperature") in (
        None,
        config.temperature,
    ):
        overrides.pop(config.id, None)
    else:
        overrides[config.id] = current

    save_overrides(overrides)

    # Invalidate switcher cache for this agent
    from services.api.app.main import app_state

    if app_state.agent_switcher:
        app_state.agent_switcher.invalidate(config.id)

    return {"status": "updated", "agent_id": config.id}


@router.delete("/agents/{agent_id}/config")
async def reset_agent_config(agent_id: str):
    """Reset agent to code defaults (remove overrides)."""
    from packages.core.agents import (
        ensure_agents_registered,
        get_agent_config,
        load_overrides,
        save_overrides,
    )

    ensure_agents_registered()
    config = get_agent_config(agent_id)
    if not config:
        raise HTTPException(404, f"Agent '{agent_id}' not found")

    overrides = load_overrides()
    overrides.pop(config.id, None)
    save_overrides(overrides)

    from services.api.app.main import app_state

    if app_state.agent_switcher:
        app_state.agent_switcher.invalidate(config.id)

    return {"status": "reset", "agent_id": config.id}


@router.get("/documents")
async def get_ingested_documents():
    """
    Get list of all ingested documents with metadata.

    Returns information about documents in both raw and processed directories:
    - Filename and full path
    - File size in bytes
    - File type (pdf, markdown, html, etc.)
    - Last modified timestamp (as ingested_at)
    """
    documents = []

    # Scan raw directory for PDFs and other documents
    if RAW_DIR.exists():
        for file_path in RAW_DIR.rglob("*"):
            if file_path.is_file() and not file_path.name.startswith("."):
                # Determine file type
                suffix = file_path.suffix.lower()
                if suffix == ".pdf":
                    file_type = "pdf"
                elif suffix in [".md", ".markdown"]:
                    file_type = "markdown"
                elif suffix in [".html", ".htm"]:
                    file_type = "html"
                elif suffix in [".txt", ".text"]:
                    file_type = "text"
                elif suffix in [".json"]:
                    file_type = "json"
                else:
                    file_type = "other"

                # Get file stats
                stats = file_path.stat()

                documents.append(
                    {
                        "filename": file_path.name,
                        "path": str(file_path.relative_to(PROJECT_ROOT)),
                        "size": stats.st_size,
                        "ingested_at": datetime.fromtimestamp(stats.st_mtime).isoformat(),
                        "type": file_type,
                    }
                )

    # Scan processed directory for scraped content
    if PROCESSED_DIR.exists():
        for file_path in PROCESSED_DIR.rglob("*"):
            if file_path.is_file() and not file_path.name.startswith("."):
                # Determine file type
                suffix = file_path.suffix.lower()
                if suffix in [".md", ".markdown"]:
                    file_type = "markdown"
                elif suffix in [".html", ".htm"]:
                    file_type = "html"
                elif suffix in [".json"]:
                    file_type = "json"
                else:
                    file_type = "other"

                # Get file stats
                stats = file_path.stat()

                documents.append(
                    {
                        "filename": file_path.name,
                        "path": str(file_path.relative_to(PROJECT_ROOT)),
                        "size": stats.st_size,
                        "ingested_at": datetime.fromtimestamp(stats.st_mtime).isoformat(),
                        "type": file_type,
                    }
                )

    # Sort by most recently ingested
    documents.sort(key=lambda x: x["ingested_at"], reverse=True)

    return {"documents": documents}


@router.get("/sources")
async def get_scraped_sources():
    """
    Get list of scraped websites and their metadata.

    Returns information about web sources that have been scraped:
    - Source URL
    - Page title
    - Number of pages scraped
    - Timestamp of scraping operation
    """
    sources = []

    # Scan processed/scraped directory for website metadata
    scraped_dir = PROCESSED_DIR / "scraped"
    if scraped_dir.exists():
        # Group files by website (by parent directory)
        website_dirs = {}
        for file_path in scraped_dir.rglob("*.md"):
            if file_path.is_file():
                # Use parent directory as website grouping
                website_name = file_path.parent.name
                if website_name not in website_dirs:
                    website_dirs[website_name] = {
                        "files": [],
                        "latest_mtime": 0,
                    }

                stats = file_path.stat()
                website_dirs[website_name]["files"].append(file_path)
                website_dirs[website_name]["latest_mtime"] = max(
                    website_dirs[website_name]["latest_mtime"], stats.st_mtime
                )

        # Create source entries for each website
        for website_name, data in website_dirs.items():
            # Try to extract URL from first file's frontmatter or filename
            url = f"https://{website_name}"  # Default fallback
            title = website_name.replace("-", " ").title()  # Default title

            # Try to read URL from first file
            if data["files"]:
                try:
                    with open(data["files"][0], "r", encoding="utf-8") as f:
                        content = f.read(500)  # Read first 500 chars
                        # Look for URL in frontmatter or content
                        if "http" in content:
                            lines = content.split("\n")
                            for line in lines[:10]:  # Check first 10 lines
                                if "http" in line:
                                    # Extract URL
                                    parts = line.split("http")
                                    if len(parts) > 1:
                                        url_part = "http" + parts[1].split()[0].strip("[]()\"',")
                                        url = url_part
                                        break
                except Exception:
                    pass  # Use default if reading fails

            sources.append(
                {
                    "url": url,
                    "title": title,
                    "pages_count": len(data["files"]),
                    "scraped_at": datetime.fromtimestamp(data["latest_mtime"]).isoformat(),
                }
            )

    # Sort by most recently scraped
    sources.sort(key=lambda x: x["scraped_at"], reverse=True)

    return {"sources": sources}
