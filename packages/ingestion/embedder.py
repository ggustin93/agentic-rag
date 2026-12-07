"""
Document embedding generation for vector search.

Supports OpenAI, Chutes.ai, Ollama, and any OpenAI-compatible API
via centralized configuration in packages.config.
"""

import asyncio
import logging
from datetime import datetime
from typing import List, Optional

from dotenv import load_dotenv
from openai import APIError, RateLimitError

from packages.config import settings

from ..utils.providers import get_embedding_client
from .chunker import DocumentChunk

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generates embeddings for document chunks."""

    def __init__(
        self,
        model: str | None = None,
        batch_size: int | None = None,
        max_retries: int | None = None,
        retry_delay: float | None = None,
    ):
        """
        Initialize embedding generator.

        Args:
            model: Embedding model to use (default from settings)
            batch_size: Number of texts to process in parallel (default from settings)
            max_retries: Maximum number of retry attempts (default from settings)
            retry_delay: Delay between retries in seconds (default from settings)
        """
        # Use settings defaults if not provided
        self.model = model if model is not None else settings.embedding.model
        self.batch_size = batch_size if batch_size is not None else settings.embedding.batch_size
        self.max_retries = (
            max_retries if max_retries is not None else settings.embedding.max_retries
        )
        self.retry_delay = (
            retry_delay if retry_delay is not None else settings.embedding.retry_delay
        )

        # Lazy load embedding client when first needed
        self._client = None

        # Model-specific configurations
        # Note: text-embedding-3-large uses Matryoshka dimensions (1536) for cost/speed optimization
        # while maintaining quality. Full 3072 dimensions available if needed.
        self.model_configs = {
            "text-embedding-3-small": {"dimensions": None, "max_tokens": 8191},
            "text-embedding-3-large": {"dimensions": 1536, "max_tokens": 8191},  # Matryoshka
            "text-embedding-ada-002": {"dimensions": None, "max_tokens": 8191},
        }

        if self.model not in self.model_configs:
            logger.warning(f"Unknown model {self.model}, using default config")
            self.config = {"dimensions": None, "max_tokens": 8191}
        else:
            self.config = self.model_configs[self.model]

        # For dimension property, use explicit or default to 1536
        self._effective_dimensions = self.config.get("dimensions") or 1536

    @property
    def client(self):
        """Lazy load embedding client on first access."""
        if self._client is None:
            self._client = get_embedding_client()
        return self._client

    async def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector
        """
        # Truncate text if too long
        if len(text) > self.config["max_tokens"] * 4:  # Rough token estimation
            text = text[: self.config["max_tokens"] * 4]

        for attempt in range(self.max_retries):
            try:
                # Use dimensions parameter for Matryoshka models (text-embedding-3-*)
                create_kwargs = {"model": self.model, "input": text}
                if self.config.get("dimensions"):
                    create_kwargs["dimensions"] = self.config["dimensions"]

                response = await self.client.embeddings.create(**create_kwargs)

                return response.data[0].embedding

            except RateLimitError:
                if attempt == self.max_retries - 1:
                    raise

                # Exponential backoff for rate limits
                delay = self.retry_delay * (2**attempt)
                logger.warning(f"Rate limit hit, retrying in {delay}s")
                await asyncio.sleep(delay)

            except APIError as e:
                logger.error(f"OpenAI API error: {e}")
                if attempt == self.max_retries - 1:
                    raise
                await asyncio.sleep(self.retry_delay)

            except Exception as e:
                logger.error(f"Unexpected error generating embedding: {e}")
                if attempt == self.max_retries - 1:
                    raise
                await asyncio.sleep(self.retry_delay)

    async def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        # Filter and truncate texts
        processed_texts = []
        for text in texts:
            if not text or not text.strip():
                processed_texts.append("")
                continue

            # Truncate if too long
            if len(text) > self.config["max_tokens"] * 4:
                text = text[: self.config["max_tokens"] * 4]

            processed_texts.append(text)

        for attempt in range(self.max_retries):
            try:
                # Use dimensions parameter for Matryoshka models (text-embedding-3-*)
                create_kwargs = {"model": self.model, "input": processed_texts}
                if self.config.get("dimensions"):
                    create_kwargs["dimensions"] = self.config["dimensions"]

                response = await self.client.embeddings.create(**create_kwargs)

                return [data.embedding for data in response.data]

            except RateLimitError:
                if attempt == self.max_retries - 1:
                    raise

                delay = self.retry_delay * (2**attempt)
                logger.warning(f"Rate limit hit, retrying batch in {delay}s")
                await asyncio.sleep(delay)

            except APIError as e:
                logger.error(f"OpenAI API error in batch: {e}")
                if attempt == self.max_retries - 1:
                    # Fallback to individual processing
                    return await self._process_individually(processed_texts)
                await asyncio.sleep(self.retry_delay)

            except Exception as e:
                logger.error(f"Unexpected error in batch embedding: {e}")
                if attempt == self.max_retries - 1:
                    return await self._process_individually(processed_texts)
                await asyncio.sleep(self.retry_delay)

    async def _process_individually(self, texts: List[str]) -> List[List[float]]:
        """
        Process texts individually as fallback.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        embeddings = []

        for text in texts:
            try:
                if not text or not text.strip():
                    logger.warning(
                        "Empty text provided, using zero vector (may impact search quality)"
                    )
                    embeddings.append([0.0] * self.config["dimensions"])
                    continue

                embedding = await self.generate_embedding(text)
                embeddings.append(embedding)

                # Small delay to avoid overwhelming the API
                await asyncio.sleep(0.1)

            except Exception as e:
                logger.error(f"Failed to embed text: {e}")
                logger.warning("Using zero vector as fallback (may impact search quality)")
                # Use zero vector as fallback
                embeddings.append([0.0] * self.config["dimensions"])

        return embeddings

    async def embed_chunks(
        self, chunks: List[DocumentChunk], progress_callback: Optional[callable] = None
    ) -> List[DocumentChunk]:
        """
        Generate embeddings for document chunks.

        Args:
            chunks: List of document chunks
            progress_callback: Optional callback for progress updates

        Returns:
            Chunks with embeddings added
        """
        if not chunks:
            return chunks

        logger.info(f"Generating embeddings for {len(chunks)} chunks")

        # Process chunks in batches
        embedded_chunks = []
        total_batches = (len(chunks) + self.batch_size - 1) // self.batch_size

        for i in range(0, len(chunks), self.batch_size):
            batch_chunks = chunks[i : i + self.batch_size]
            # Use contextualized_content if available (contextual retrieval), else content
            batch_texts = [chunk.contextualized_content or chunk.content for chunk in batch_chunks]

            try:
                # Generate embeddings for this batch
                embeddings = await self.generate_embeddings_batch(batch_texts)

                # Add embeddings to chunks
                for chunk, embedding in zip(batch_chunks, embeddings):
                    # Create a new chunk with embedding
                    embedded_chunk = DocumentChunk(
                        content=chunk.content,
                        index=chunk.index,
                        start_char=chunk.start_char,
                        end_char=chunk.end_char,
                        metadata={
                            **chunk.metadata,
                            "embedding_model": self.model,
                            "embedding_generated_at": datetime.now().isoformat(),
                        },
                        token_count=chunk.token_count,
                        is_toc=chunk.is_toc,
                        is_image_description=getattr(chunk, "is_image_description", False),
                        context=getattr(chunk, "context", None),
                        contextualized_content=getattr(chunk, "contextualized_content", None),
                    )

                    # Add embedding as a separate attribute
                    embedded_chunk.embedding = embedding
                    embedded_chunks.append(embedded_chunk)

                # Progress update
                current_batch = (i // self.batch_size) + 1
                if progress_callback:
                    progress_callback(current_batch, total_batches)

                logger.info(f"Processed batch {current_batch}/{total_batches}")

            except Exception as e:
                logger.error(f"Failed to process batch {i // self.batch_size + 1}: {e}")
                logger.warning(
                    f"Using zero vectors for {len(batch_chunks)} chunks (may impact search quality)"
                )

                # Add chunks without embeddings as fallback
                for chunk in batch_chunks:
                    chunk.metadata.update(
                        {
                            "embedding_error": str(e),
                            "embedding_generated_at": datetime.now().isoformat(),
                        }
                    )
                    chunk.embedding = [0.0] * self.config["dimensions"]
                    embedded_chunks.append(chunk)

        logger.info(f"Generated embeddings for {len(embedded_chunks)} chunks")
        return embedded_chunks

    async def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for a search query.

        Args:
            query: Search query

        Returns:
            Query embedding
        """
        return await self.generate_embedding(query)

    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings for this model."""
        return self._effective_dimensions


# Factory function
def create_embedder(model: str | None = None, **kwargs) -> EmbeddingGenerator:
    """Create embedding generator instance."""
    return EmbeddingGenerator(model=model, **kwargs)
