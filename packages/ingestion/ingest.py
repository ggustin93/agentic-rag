"""
Main ingestion script for processing documents into vector DB.
"""

# Early environment configuration (must be before any imports)
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import asyncio
import glob
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

# Ensure imports work when run directly
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from packages.config import settings
from packages.utils.db_utils import close_database, initialize_database
from packages.utils.supabase_client import SupabaseRestClient

from .chunker import ChunkingConfig, create_chunker
from .contextual_chunker import ContextualChunker, ContextualChunkerConfig
from .embedder import create_embedder
from .extractors.metadata_extractor import MetadataExtractor
from .models import IngestionConfig, IngestionResult
from .persistence.postgres_persistence import PostgresPersistence
from .readers.cache import CacheConfig
from .readers.document_reader import DocumentReader
from .readers.image_description_saver import ImageDescriptionSaver

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)

# Constants
_NOISY_LOGGERS = [
    "httpx",
    "httpcore",
    "openai",
    "openai._base_client",
    "docling",
    "docling.document_converter",
    "docling.datamodel.base_models",
    "packages.ingestion.chunker",
    "packages.ingestion.embedder",
    "packages.ingestion.contextual_chunker",
    "packages.ingestion.readers",
    "packages.ingestion.readers.document_reader",
    "__main__",
    "urllib3",
    "asyncio",
    "PIL",
    "pdfminer",
    "transformers",
    "sentence_transformers",
    "huggingface_hub",
    "torch",
    "tqdm",
    "filelock",
]

_DISPLAY_TRUNCATE_LENGTH = 35
_DISPLAY_MAX_LENGTH = 38
_STAGE_NAMES = {
    "reading": "📖 Reading",
    "chunking": "🧩 Chunking",
    "enriching": "🧠 Enriching",
    "embedding": "📊 Embedding",
    "saving": "💾 Saving",
}


class DocumentIngestionPipeline:
    """Pipeline for ingesting documents into vector DB."""

    def __init__(
        self,
        config: IngestionConfig,
        documents_folder: str = "documents",
        clean_before_ingest: bool = True,
        use_rest_api: bool = True,
        enable_cache: bool = True,
    ):
        """
        Initialize ingestion pipeline.

        Args:
            config: Ingestion configuration
            documents_folder: Folder containing markdown documents
            clean_before_ingest: Whether to clean existing data before ingestion (default: True)
            use_rest_api: Whether to use REST API instead of direct PostgreSQL connection (default: True)
            enable_cache: Whether to enable document caching for faster re-ingestion (default: True)
        """
        self.config = config

        # Security: Validate and normalize documents_folder path
        normalized_path = os.path.abspath(os.path.normpath(documents_folder))
        project_root = os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        if not normalized_path.startswith(project_root):
            raise ValueError(f"Documents folder must be within project directory: {project_root}")
        self.documents_folder = normalized_path

        self.clean_before_ingest = clean_before_ingest
        self.use_rest_api = use_rest_api

        # Initialize components
        self.chunker_config = ChunkingConfig(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            max_chunk_size=config.max_chunk_size,
        )

        self.chunker = create_chunker(self.chunker_config)
        self.embedder = create_embedder()

        # Initialize delegated components (extracted modules)
        # Enable document caching for faster re-ingestion (10x+ speedup on cache hit)
        if enable_cache:
            cache_config = CacheConfig()
            self.reader = DocumentReader(cache_config=cache_config)
            logger.info("Document caching enabled - 10x+ speedup on re-ingestion!")
        else:
            self.reader = DocumentReader()
            logger.info("Document caching disabled")

        self.extractor = MetadataExtractor()
        self.rest_client = SupabaseRestClient() if use_rest_api else None
        self.persistence = PostgresPersistence(
            use_rest_api=use_rest_api, rest_client=self.rest_client
        )

        # Initialize contextual chunker (Anthropic-style chunk enrichment)
        # Disabled by default, enable via CONTEXTUAL_RETRIEVAL_ENABLED=true
        self.contextual_chunker = None
        if settings.contextual_retrieval.enabled:
            contextual_config = ContextualChunkerConfig(
                enabled=True,
                model=settings.contextual_retrieval.model,
                max_tokens=settings.contextual_retrieval.max_tokens,
                temperature=settings.contextual_retrieval.temperature,
                batch_size=settings.contextual_retrieval.batch_size,
                document_truncate_chars=settings.contextual_retrieval.document_truncate_chars,
            )
            self.contextual_chunker = ContextualChunker(contextual_config)
            logger.info("Contextual retrieval enabled for chunk enrichment")

        self._initialized = False

    async def initialize(self):
        """Initialize database connections."""
        if self._initialized:
            return

        logger.info("Initializing ingestion pipeline...")

        # Initialize database connections
        if self.use_rest_api:
            if self.rest_client:
                await self.rest_client.initialize()
                logger.info("Using Supabase REST API (HTTPS)")
        else:
            await initialize_database()
            logger.info("Using direct PostgreSQL connection")

        self._initialized = True
        logger.info("Ingestion pipeline initialized")

    async def close(self):
        """Close database connections."""
        if self._initialized:
            if self.use_rest_api and self.rest_client:
                await self.rest_client.close()
            else:
                await close_database()
            self._initialized = False

    async def ingest_documents(
        self, progress_callback: Optional[callable] = None
    ) -> List[IngestionResult]:
        """
        Ingest all documents from the documents folder.

        Args:
            progress_callback: Optional callback for progress updates

        Returns:
            List of ingestion results
        """
        if not self._initialized:
            await self.initialize()

        # Clean existing data if requested using delegated persistence
        if self.clean_before_ingest:
            await self.persistence.clean_database()

        # Find all supported document files
        document_files = self._find_document_files()

        if not document_files:
            logger.warning(f"No supported document files found in {self.documents_folder}")
            return []

        logger.info(f"Found {len(document_files)} document files to process")

        results = []

        for i, file_path in enumerate(document_files):
            try:
                logger.info(f"Processing file {i + 1}/{len(document_files)}: {file_path}")

                result = await self._ingest_single_document(file_path)
                results.append(result)

                if progress_callback:
                    progress_callback(i + 1, len(document_files))

            except Exception as e:
                logger.error(f"Failed to process {file_path}: {e}")
                results.append(
                    IngestionResult(
                        document_id="",
                        title=os.path.basename(file_path),
                        chunks_created=0,
                        processing_time_ms=0,
                        errors=[str(e)],
                    )
                )

        # Log summary
        total_chunks = sum(r.chunks_created for r in results)
        total_errors = sum(len(r.errors) for r in results)

        logger.info(
            f"Ingestion complete: {len(results)} documents, {total_chunks} chunks, {total_errors} errors"
        )

        return results

    async def _ingest_single_document(
        self,
        file_path: str,
        stage_callback: Optional[callable] = None,
    ) -> IngestionResult:
        """
        Ingest a single document.

        Args:
            file_path: Path to the document file
            stage_callback: Optional callback(stage, current, total) for progress updates.
                           Stages: "reading", "chunking", "enriching", "embedding", "saving"

        Returns:
            Ingestion result
        """
        start_time = datetime.now()

        # Stage: Reading
        if stage_callback:
            stage_callback("reading", 0, 1)

        # Read document using delegated reader with caching (10x+ speedup on re-ingestion)
        read_start = datetime.now()
        document_content, docling_doc = self.reader.read_with_cache(file_path, use_cache=True)
        read_duration_ms = int((datetime.now() - read_start).total_seconds() * 1000)
        document_title = self.extractor.extract_title(document_content, file_path)
        document_source = os.path.relpath(file_path, self.documents_folder)

        # Persist image descriptions/artifacts if enabled
        if docling_doc and settings.image_processing.description_save_enabled:
            try:
                model_name = None
                if settings.image_processing.description_backend == "gemini":
                    model_name = settings.image_processing.gemini_model
                elif settings.image_processing.description_backend == "openai":
                    model_name = "gpt-5.4-mini"
                elif settings.image_processing.description_backend == "granite":
                    model_name = "ibm-granite/granite-vision-3.3-2b"
                else:
                    model_name = "disabled"

                run_metadata = {
                    "model_name": model_name,
                    "pipeline_version": os.getenv("GIT_SHA") or os.getenv("CODE_VERSION"),
                    "read_duration_ms": read_duration_ms,
                }

                # Get cache path for unified storage (cache = export)
                cache_path = self.reader.get_cache_path(file_path)

                saver = ImageDescriptionSaver()
                save_result = saver.save(
                    docling_doc,
                    source_path=file_path,
                    source_relpath=document_source,
                    backend=settings.image_processing.description_backend,
                    run_metadata=run_metadata,
                    base_markdown=document_content,
                    include_annotations=settings.image_processing.description_save_include_annotations,
                    cache_dir=cache_path,  # Write directly to cache directory
                )
                logger.info(
                    "Saved image descriptions: %s/%s → %s",
                    save_result.described_images,
                    save_result.total_images,
                    save_result.output_dir,
                )
            except Exception as e:
                logger.warning(f"Failed to save image descriptions: {e}")

        # Extract metadata using delegated extractor
        document_metadata = self.extractor.extract_metadata(document_content, file_path)

        if stage_callback:
            stage_callback("reading", 1, 1)

        logger.info(f"Processing document: {document_title}")

        # Stage: Chunking
        if stage_callback:
            stage_callback("chunking", 0, 1)

        # Chunk the document - pass DoclingDocument for HybridChunker
        chunks = await self.chunker.chunk_document(
            content=document_content,
            title=document_title,
            source=document_source,
            metadata=document_metadata,
            docling_doc=docling_doc,  # Pass DoclingDocument for HybridChunker
        )

        if stage_callback:
            stage_callback("chunking", len(chunks), len(chunks) if chunks else 1)

        if not chunks:
            logger.warning(f"No chunks created for {document_title}")
            return IngestionResult(
                document_id="",
                title=document_title,
                chunks_created=0,
                processing_time_ms=(datetime.now() - start_time).total_seconds() * 1000,
                errors=["No chunks created"],
            )

        logger.info(f"Created {len(chunks)} chunks")

        # Stage: Enriching (with chunk-by-chunk progress)
        # Add contextual retrieval enrichment (if enabled)
        # This adds LLM-generated context to each chunk for improved retrieval
        if self.contextual_chunker:
            logger.info("Enriching chunks with contextual retrieval...")

            def enriching_progress(current: int, total: int, _stage: str):
                if stage_callback:
                    stage_callback("enriching", current, total)

            chunks = await self.contextual_chunker.add_context_to_chunks(
                chunks=chunks,
                document_content=document_content,
                document_title=document_title,
                progress_callback=enriching_progress,
            )
            enriched_count = sum(1 for c in chunks if getattr(c, "context", None))
            logger.info(f"Contextual enrichment complete: {enriched_count}/{len(chunks)} chunks")

        # Stage: Embedding (use existing callback)
        def embedding_progress(current_batch: int, total_batches: int):
            if stage_callback:
                stage_callback("embedding", current_batch, total_batches)

        # Generate embeddings (uses contextualized_content if available)
        embedded_chunks = await self.embedder.embed_chunks(
            chunks,
            progress_callback=embedding_progress,
        )
        logger.info(f"Generated embeddings for {len(embedded_chunks)} chunks")

        # Stage: Saving
        if stage_callback:
            stage_callback("saving", 0, 1)

        # Save to PostgreSQL using delegated persistence
        document_id = await self.persistence.save_document(
            title=document_title,
            source=document_source,
            content=document_content,
            chunks=embedded_chunks,
            metadata=document_metadata,
        )

        if stage_callback:
            stage_callback("saving", 1, 1)

        logger.info(f"Saved document to PostgreSQL with ID: {document_id}")

        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds() * 1000

        return IngestionResult(
            document_id=document_id,
            title=document_title,
            chunks_created=len(chunks),
            processing_time_ms=processing_time,
        )

    def _find_document_files(self) -> List[str]:
        """Find all supported document files in the documents folder."""
        if not os.path.exists(self.documents_folder):
            logger.error(f"Documents folder not found: {self.documents_folder}")
            return []

        # Supported file patterns - Docling + text formats + audio
        patterns = [
            "*.md",
            "*.markdown",
            "*.txt",  # Text formats
            "*.pdf",  # PDF
            "*.docx",
            "*.doc",  # Word
            "*.pptx",
            "*.ppt",  # PowerPoint
            "*.xlsx",
            "*.xls",  # Excel
            "*.html",
            "*.htm",  # HTML
            "*.mp3",
            "*.wav",
            "*.m4a",
            "*.flac",  # Audio formats
        ]
        files = []

        for pattern in patterns:
            files.extend(
                glob.glob(
                    os.path.join(glob.escape(self.documents_folder), "**", pattern), recursive=True
                )
            )

        # Filter out examples/, web/, and archived/ directories (not documents to ingest)
        # (matched relative to the documents folder, so the folder itself may live under examples/)
        skip = {"examples", "web", "archived"}
        files = [
            f
            for f in files
            if not skip & set(Path(f).relative_to(self.documents_folder).parts[:-1])
        ]

        return sorted(files)


async def main():
    """Main function for running ingestion."""
    parser = argparse.ArgumentParser(description="Ingest documents into vector DB")
    parser.add_argument("--documents", "-d", default="documents", help="Documents folder path")
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Skip cleaning existing data before ingestion (default: cleans automatically)",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=1000, help="Chunk size for splitting documents"
    )
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap size")
    parser.add_argument("--no-semantic", action="store_true", help="Disable semantic chunking")
    # Graph-related arguments removed
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Create ingestion configuration
    config = IngestionConfig(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        use_semantic_chunking=not args.no_semantic,
    )

    # Create and run pipeline - clean by default unless --no-clean is specified
    pipeline = DocumentIngestionPipeline(
        config=config,
        documents_folder=args.documents,
        clean_before_ingest=not args.no_clean,  # Clean by default
    )

    console = Console()

    # Silence noisy loggers during Rich display
    for log_name in _NOISY_LOGGERS:
        logging.getLogger(log_name).setLevel(logging.ERROR)
    logger.setLevel(logging.ERROR)

    # Create Rich progress display (only for document processing)
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=40, complete_style="green", finished_style="bright_green"),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TextColumn("•"),
        TextColumn("[cyan]{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
        transient=False,
        refresh_per_second=2,
    )

    try:
        start_time = datetime.now()

        console.print()
        console.print(
            Panel.fit("[bold cyan]📚 Document Ingestion Pipeline[/bold cyan]", border_style="cyan")
        )
        console.print()

        # Show config
        console.print(f"  [dim]📁 Source:[/dim] [white]{args.documents}[/white]")
        console.print(f"  [dim]🧩 Chunk size:[/dim] [white]{config.chunk_size}[/white]")
        console.print(f"  [dim]🔗 Overlap:[/dim] [white]{config.chunk_overlap}[/white]")
        console.print(f"  [dim]🧹 Clean before:[/dim] [white]{not args.no_clean}[/white]")
        console.print(
            f"  [dim]🧠 Contextual:[/dim] [white]{pipeline.contextual_chunker is not None}[/white]"
        )
        console.print()

        # Initialize pipeline (outside progress context to avoid display issues)
        console.print("[dim]Initializing pipeline...[/dim]")
        await pipeline.initialize()
        console.print("[green]✓ Pipeline ready[/green]")

        # Find documents
        doc_files = pipeline._find_document_files()
        if not doc_files:
            console.print("[yellow]⚠ No documents found[/yellow]")
            return

        # Clean if needed
        if pipeline.clean_before_ingest:
            console.print("[dim]Cleaning database...[/dim]")
            await pipeline.persistence.clean_database()
            console.print("[green]✓ Database cleaned[/green]")

        with progress:
            # Process documents
            doc_task = progress.add_task("[blue]Processing documents...", total=len(doc_files))

            results = []
            total_chunks_so_far = 0

            def _make_update_stage(task_id: int):
                """Create stage update function bound to specific task."""

                def update_stage(stage: str, current: int, total: int):
                    pct = (current / total * 100) if total > 0 else 0
                    stage_label = _STAGE_NAMES.get(stage, stage)
                    progress.update(
                        task_id,
                        description=f"  {stage_label} [{current}/{total}]",
                        completed=pct,
                    )

                return update_stage

            for _, file_path in enumerate(doc_files):
                filename = os.path.basename(file_path)
                # Truncate filename for display
                display_name = (
                    filename[:_DISPLAY_TRUNCATE_LENGTH] + "..."
                    if len(filename) > _DISPLAY_MAX_LENGTH
                    else filename
                )
                progress.update(doc_task, description=f"[blue]📄 {display_name}")

                # Create sub-task for stage progress
                stage_task = progress.add_task(
                    "  [dim]Starting...[/dim]",
                    total=100,
                    visible=True,
                )

                try:
                    result = await pipeline._ingest_single_document(
                        file_path,
                        stage_callback=_make_update_stage(stage_task),
                    )
                    results.append(result)
                    total_chunks_so_far += result.chunks_created
                    # Update with chunk count
                    progress.update(
                        doc_task,
                        description=f"[cyan]✓ {display_name} ({result.chunks_created} chunks)",
                    )
                except Exception as e:
                    results.append(
                        IngestionResult(
                            document_id="",
                            title=filename,
                            chunks_created=0,
                            processing_time_ms=0,
                            errors=[str(e)],
                        )
                    )
                    progress.update(doc_task, description=f"[red]✗ {display_name}")

                # Remove stage sub-task and advance document progress
                progress.remove_task(stage_task)
                progress.update(doc_task, advance=1)

            progress.update(
                doc_task,
                description=f"[green]✓ {len(results)} documents → {total_chunks_so_far} chunks",
            )

        end_time = datetime.now()
        total_time = (end_time - start_time).total_seconds()

        # Summary table
        console.print()

        total_chunks = sum(r.chunks_created for r in results)
        total_errors = sum(len(r.errors) for r in results)
        success_count = sum(1 for r in results if not r.errors)

        summary = Table(title="📊 Ingestion Summary", border_style="cyan", show_header=False)
        summary.add_column("Metric", style="dim")
        summary.add_column("Value", style="bold")

        summary.add_row("Documents", f"[green]{success_count}[/green] / {len(results)}")
        summary.add_row("Chunks created", f"[cyan]{total_chunks:,}[/cyan]")
        if total_errors > 0:
            summary.add_row("Errors", f"[red]{total_errors}[/red]")
        summary.add_row("Duration", f"[yellow]{total_time:.1f}s[/yellow]")

        console.print(summary)
        console.print()

        # Details table
        if args.verbose or total_errors > 0:
            details = Table(title="📋 Details", border_style="dim")
            details.add_column("Status", width=3)
            details.add_column("Document", style="white", max_width=50)
            details.add_column("Chunks", justify="right", style="cyan")
            details.add_column("Time", justify="right", style="dim")

            for result in results:
                status = "[green]✓[/green]" if not result.errors else "[red]✗[/red]"
                time_str = (
                    f"{result.processing_time_ms / 1000:.1f}s" if result.processing_time_ms else "-"
                )
                details.add_row(status, result.title[:50], str(result.chunks_created), time_str)

                if result.errors:
                    for error in result.errors:
                        details.add_row("", f"  [red dim]└ {error[:60]}[/red dim]", "", "")

            console.print(details)
            console.print()

        # Final message
        if total_errors == 0:
            console.print("[bold green]✅ Ingestion completed successfully![/bold green]")
        else:
            console.print(
                f"[bold yellow]⚠ Ingestion completed with {total_errors} error(s)[/bold yellow]"
            )

    except KeyboardInterrupt:
        console.print("\n[yellow]⚠ Ingestion interrupted by user[/yellow]")
    except Exception as e:
        console.print(f"\n[bold red]❌ Ingestion failed: {e}[/bold red]")
        logger.error(f"Ingestion failed: {e}")
        raise
    finally:
        await pipeline.close()


if __name__ == "__main__":
    asyncio.run(main())
