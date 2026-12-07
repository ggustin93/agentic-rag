"""Contextual Retrieval implementation for RAG.

Based on Anthropic's contextual retrieval paper:
https://www.anthropic.com/news/contextual-retrieval

This module adds LLM-generated context to each chunk to improve
retrieval accuracy by 20-35% by situating chunks within their
source document.

Usage:
    from packages.ingestion.contextual_chunker import ContextualChunker

    chunker = ContextualChunker()
    enriched_chunks = await chunker.add_context_to_chunks(chunks, document_content)
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Optional

from packages.config import PROJECT_ROOT, settings
from packages.utils.prompt_loader import load_prompt

logger = logging.getLogger(__name__)


def get_representative_content(full_text: str, max_chars: int = 30000) -> str:
    """Extract beginning, middle, and end for better document representation.

    For long documents, taking only the first N characters can miss important
    content in later sections. This function samples from beginning, middle,
    and end to provide a more representative view of the document.

    Args:
        full_text: The full document text
        max_chars: Maximum characters to return (default: 30000)

    Returns:
        Representative sample of the document (10k beginning + 10k middle + 10k end)
    """
    if len(full_text) <= max_chars:
        return full_text

    # Split into thirds: 10k beginning, 10k middle, 10k end
    third = max_chars // 3

    # Beginning: first 10k chars
    beginning = full_text[:third]

    # Middle: 10k chars centered around the middle of the document
    middle_start = len(full_text) // 2 - third // 2
    middle = full_text[middle_start : middle_start + third]

    # End: last 10k chars
    end = full_text[-third:]

    return f"{beginning}\n\n[... middle section ...]\n\n{middle}\n\n[... end section ...]\n\n{end}"


# Document-level context generation prompt
# Generates ONE context for the entire document (applied to all chunks)
# This is much more efficient than per-chunk context generation
DEFAULT_DOCUMENT_CONTEXT_PROMPT = """<document>
{document_content}
</document>

Summarize this document in 3-4 sentences to give context to its passages:
- Document type and title
- Main subject and scope
- Key entities/organizations mentioned
- Date or version if available

PRESERVE acronyms, proper names and technical terms exactly as written in the document.
Write the summary in the language of the document.

Reply with the context only, nothing else."""

# Legacy per-chunk prompt (kept for reference/fallback, but not used by default)
DEFAULT_CHUNK_CONTEXT_PROMPT = """<document>
{document_content}
</document>

<chunk>
{chunk_content}
</chunk>

Write a 3-4 sentence context, in the language of the document, to situate
this passage within the whole document. Include:
- Document title and type
- Relevant section
- Key entities mentioned

PRESERVE acronyms, proper names and technical terms of the document EXACTLY.

Reply with the context only, nothing else."""


def _load_document_context_prompt() -> str:
    """Load document-level context generation prompt from file with fallback."""
    return load_prompt(
        default_prompt=DEFAULT_DOCUMENT_CONTEXT_PROMPT,
        prompt_name="document_context_generation",
        env_var_content="CONTEXTUAL_RETRIEVAL_PROMPT",
        env_var_file="CONTEXTUAL_RETRIEVAL_PROMPT_FILE",
        default_path=PROJECT_ROOT / "config" / "prompts" / "document_context_generation.txt",
    )


@dataclass
class ContextualChunkerConfig:
    """Configuration for contextual chunker.

    Attributes:
        enabled: Whether contextual retrieval is enabled
        model: LLM model for context generation (default: from settings or gpt-5.4-mini)
        max_tokens: Maximum tokens for context (default: 150, French needs more than English)
        temperature: LLM temperature (default: 0.0 for consistency)
        batch_size: Number of chunks to process in parallel (default: 5)
        max_retries: Maximum retry attempts on failure (default: 3)
        retry_delay: Delay between retries in seconds (default: 1.0)
        document_truncate_chars: Max chars of document to include in prompt (default: 30000)
    """

    enabled: bool = True
    model: Optional[str] = None
    max_tokens: int = 150
    temperature: float = 0.0
    batch_size: int = 5
    max_retries: int = 3
    retry_delay: float = 1.0
    document_truncate_chars: int = 30000

    def __post_init__(self):
        """Apply defaults from environment/settings."""
        import os

        if self.model is None:
            # Allow separate model for context generation (cost optimization)
            self.model = os.getenv(
                "CONTEXTUAL_RETRIEVAL_MODEL",
                settings.search.query_expansion_model,
            )


class ContextualChunker:
    """Adds LLM-generated context to chunks for improved retrieval.

    Based on Anthropic's contextual retrieval approach, this class
    enriches each chunk with context about its position and meaning
    within the source document.

    The generated context is prepended to the chunk content for
    embedding, which significantly improves retrieval accuracy
    by providing semantic grounding.
    """

    def __init__(self, config: Optional[ContextualChunkerConfig] = None):
        """Initialize contextual chunker.

        Args:
            config: Configuration options (defaults from env/settings)
        """
        self.config = config or ContextualChunkerConfig()
        self._client = None
        self._document_prompt_template = _load_document_context_prompt()

        logger.info(
            f"ContextualChunker initialized: model={self.config.model}, "
            f"enabled={self.config.enabled}, mode=document-level"
        )

    @property
    def client(self):
        """Lazy load OpenAI client for context generation.

        Uses contextual retrieval-specific configuration if available,
        enabling cost optimization with cheaper models like Qwen.
        """
        if self._client is None:
            from packages.utils.providers import get_contextual_retrieval_client

            self._client = get_contextual_retrieval_client()
        return self._client

    async def generate_document_context(
        self,
        document_content: str,
        document_title: Optional[str] = None,
    ) -> str:
        """Generate a single context for the entire document.

        This context will be shared by all chunks from this document,
        dramatically reducing LLM calls (1 per document instead of N per chunk).

        Args:
            document_content: The full document text (may be truncated)
            document_title: Optional document title for additional context

        Returns:
            Generated context string (3-4 sentences) for the whole document
        """
        if not self.config.enabled:
            return ""

        # Use smart truncation: 10k beginning + 10k middle + 10k end
        # This provides better representation of long documents
        doc_content = get_representative_content(
            document_content, self.config.document_truncate_chars
        )

        # Build prompt using document-level template
        prompt = self._document_prompt_template.format(
            document_content=doc_content,
        )

        # Add document title if available
        if document_title:
            prompt = f"Document: {document_title}\n\n{prompt}"

        for attempt in range(self.config.max_retries):
            try:
                response = await self.client.chat.completions.create(
                    model=self.config.model,
                    messages=[{"role": "user", "content": prompt}],
                    max_completion_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                )

                context = response.choices[0].message.content.strip()

                # Validate response
                if len(context) < 20:
                    logger.warning(f"Document context too short ({len(context)} chars), retrying")
                    continue

                logger.info(f"Generated document context: {len(context)} chars")
                return context

            except Exception as e:
                logger.warning(f"Document context generation attempt {attempt + 1} failed: {e}")
                if attempt < self.config.max_retries - 1:
                    await asyncio.sleep(self.config.retry_delay * (2**attempt))
                else:
                    logger.error(
                        f"Document context generation failed after {self.config.max_retries} attempts"
                    )
                    return ""

        return ""

    async def add_context_to_chunks(
        self,
        chunks: list,
        document_content: str,
        document_title: Optional[str] = None,
        progress_callback: Optional[callable] = None,
    ) -> list:
        """Add document-level context to all chunks.

        OPTIMIZED: Generates ONE context for the entire document and applies it
        to all chunks. This reduces LLM calls from N (per chunk) to 1 (per document).

        Each chunk gets:
        - context: The shared document context string
        - contextualized_content: context + original content (for embedding/FTS)

        Image description chunks (is_image_description=True) are skipped as they
        already have their own context from the image description process.

        Args:
            chunks: List of DocumentChunk objects
            document_content: Full document text
            document_title: Optional document title
            progress_callback: Optional callback(current, total, stage) for progress updates

        Returns:
            Chunks with context and contextualized_content added
        """
        if not self.config.enabled:
            logger.info("Contextual retrieval disabled, skipping")
            return chunks

        if not chunks:
            return chunks

        # Count image vs text chunks
        image_chunks = [c for c in chunks if getattr(c, "is_image_description", False)]
        text_chunks = [c for c in chunks if not getattr(c, "is_image_description", False)]

        logger.info(
            f"Adding document-level context to {len(text_chunks)} text chunks "
            f"(skipping {len(image_chunks)} image description chunks)"
        )

        # Report start via callback
        if progress_callback:
            progress_callback(0, len(chunks), "generating document context")

        # Generate ONE context for the entire document
        document_context = await self.generate_document_context(
            document_content=document_content,
            document_title=document_title,
        )

        if not document_context:
            logger.warning("Failed to generate document context, chunks will not be enriched")
            # Set empty context for all chunks
            for chunk in chunks:
                chunk.context = ""
                chunk.contextualized_content = chunk.content
            return chunks

        # Apply document context to all text chunks
        enriched_count = 0
        for i, chunk in enumerate(chunks):
            # Skip image description chunks - they have their own context
            if getattr(chunk, "is_image_description", False):
                chunk.context = ""
                chunk.contextualized_content = chunk.content
                logger.debug(f"Skipped image chunk {i}: {chunk.content[:50]}...")
            else:
                # Apply shared document context
                chunk.context = document_context
                chunk.contextualized_content = f"{document_context}\n\n{chunk.content}"
                enriched_count += 1

            # Update metadata
            if hasattr(chunk, "metadata") and isinstance(chunk.metadata, dict):
                chunk.metadata["has_context"] = bool(chunk.context)
                chunk.metadata["context_length"] = len(chunk.context)
                chunk.metadata["context_type"] = "document-level" if chunk.context else "none"

            # Report progress via callback (every 10 chunks or at end)
            if progress_callback and (i % 10 == 0 or i == len(chunks) - 1):
                progress_callback(i + 1, len(chunks), "applying context")

        logger.info(
            f"Document-level context applied: {enriched_count}/{len(chunks)} chunks enriched "
            f"(1 LLM call for {len(text_chunks)} text chunks)"
        )

        return chunks

    async def enrich_existing_chunks(
        self,
        db_client,
        document_id: str,
        document_content: str,
        document_title: Optional[str] = None,
    ) -> int:
        """Enrich existing chunks in database with document-level context.

        OPTIMIZED: Uses ONE LLM call per document instead of N calls per chunk.
        This is used for re-processing existing documents without full re-ingestion.

        Args:
            db_client: Database client (SupabaseRestClient)
            document_id: UUID of the document
            document_content: Full document text
            document_title: Optional document title

        Returns:
            Number of chunks enriched
        """
        if not self.config.enabled:
            return 0

        # Fetch existing chunks for document (exclude image descriptions)
        response = (
            db_client.client.table("chunks")
            .select("id, content, metadata")
            .eq("document_id", document_id)
            .is_("context", "null")  # Only unenriched chunks
            .execute()
        )

        chunks = response.data
        if not chunks:
            logger.info(f"No unenriched chunks found for document {document_id}")
            return 0

        # Filter out image description chunks
        text_chunks = [
            c for c in chunks if not (c.get("metadata") or {}).get("is_image_description", False)
        ]

        if not text_chunks:
            logger.info(f"No text chunks to enrich for document {document_id}")
            return 0

        logger.info(
            f"Enriching {len(text_chunks)} text chunks for document {document_id} (1 LLM call)"
        )

        # Generate ONE context for the entire document
        document_context = await self.generate_document_context(
            document_content=document_content,
            document_title=document_title,
        )

        if not document_context:
            logger.warning(f"Failed to generate context for document {document_id}")
            return 0

        # Apply document context to all text chunks
        enriched_count = 0
        batch_size = 50  # Batch DB updates for efficiency

        for i in range(0, len(text_chunks), batch_size):
            batch = text_chunks[i : i + batch_size]

            for chunk in batch:
                contextualized_content = f"{document_context}\n\n{chunk['content']}"

                db_client.client.table("chunks").update(
                    {
                        "context": document_context,
                        "contextualized_content": contextualized_content,
                    }
                ).eq("id", chunk["id"]).execute()

                enriched_count += 1

            logger.info(f"Updated batch {i // batch_size + 1}, total: {enriched_count}")

        logger.info(
            f"Document-level enrichment complete: {enriched_count} chunks updated "
            f"with shared context"
        )

        return enriched_count


def create_contextual_chunker(
    config: Optional[ContextualChunkerConfig] = None,
) -> ContextualChunker:
    """Factory function to create contextual chunker."""
    return ContextualChunker(config)
