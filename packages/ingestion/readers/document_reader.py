"""
Multi-format document reader module.

Supports PDF, DOCX, audio files via Docling and Whisper ASR.
Extracts content and converts to markdown format for consistent processing.

Image Description Backends:
    - "gemini": Google Gemini API (RECOMMENDED - 5x higher rate limits than OpenAI)
      Uses Gemini 2.0 Flash with 1M TPM limit and lower cost ($0.10 vs $0.15/1M tokens).
    - "granite": Local Granite Vision VLM (no rate limits, ~2.8GB model download)
      Uses Docling's built-in granite_picture_description with automatic hardware detection.
    - "openai": OpenAI GPT-5.4-mini API (subject to 200k TPM rate limits)
      Best for French descriptions, uses retry with exponential backoff.
    - "disabled": Skip image descriptions entirely (fastest ingestion)

Environment Variables:
    IMAGE_DESCRIPTION_BACKEND: "openai" (default), "gemini", "granite", or "disabled"
    GEMINI_API_KEY: Required for "gemini" backend (get at https://aistudio.google.com/app/apikey)
    GEMINI_MODEL: Gemini model to use (default: "gemini-2.0-flash")
"""

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.text import Text

from packages.config import settings
from packages.ingestion.readers.cache import CacheConfig, CacheManager
from packages.ingestion.readers.exceptions import RateLimitExhaustedError
from packages.ingestion.readers.image_processor import ImageProcessor
from packages.ingestion.readers.vision_api_client import VisionAPIClient

# Load .env file if present
load_dotenv()

logger = logging.getLogger(__name__)

# Rich console for beautiful output
console = Console()


def _format_duration(seconds: float) -> str:
    """Format duration in human-readable format."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}m {secs}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"


def _format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def _print_processing_header(file_name: str, file_size: int, file_ext: str):
    """Print beautiful Rich panel for document processing start."""
    header_text = Text()
    header_text.append(f"📄 {file_name}\n", style="bold cyan")
    header_text.append("   📁 Size: ", style="dim")
    header_text.append(f"{_format_file_size(file_size)}  ", style="white")
    header_text.append("🏷️  Format: ", style="dim")
    header_text.append(f"{file_ext.upper()}", style="white")

    console.print()
    console.print(Panel(header_text, border_style="cyan", padding=(0, 2)))


def _print_processing_footer(
    file_name: str, content_length: int, duration: float, images_described: int = 0
):
    """Print beautiful Rich panel for document processing completion."""
    footer_text = Text()
    footer_text.append("✅ ", style="bold green")
    footer_text.append(f"{file_name}\n", style="bold white")
    footer_text.append("   📝 Content: ", style="dim")
    footer_text.append(f"{content_length:,} chars  ", style="white")
    if images_described > 0:
        footer_text.append("🖼️  Images: ", style="dim")
        footer_text.append(f"{images_described} described  ", style="bright_magenta")
    footer_text.append("⏱️  Time: ", style="dim")
    footer_text.append(f"{_format_duration(duration)}", style="bright_yellow")

    console.print(Panel(footer_text, border_style="green", padding=(0, 2)))
    console.print()


def _print_stage_banner(stage: str, backend: str = ""):
    """Print stage banner with Rich formatting."""
    stage_emojis = {
        "reading": "📖",
        "converting": "🔄",
        "analyzing": "🔍",
        "describing": "🖼️ ",
        "complete": "✅",
    }
    emoji = stage_emojis.get(stage, "⚙️ ")

    if backend:
        console.print(f"{emoji} [bold blue]{stage.title()}[/bold blue] [dim]via {backend}[/dim]")
    else:
        console.print(f"{emoji} [bold blue]{stage.title()}[/bold blue]")


class DocumentReader:
    """
    Multi-format document reader with Docling and Whisper ASR support.

    Handles:
    - Office formats (PDF, DOCX, PPTX, XLSX) via Docling
    - Audio formats (MP3, WAV, M4A, FLAC) via Whisper ASR transcription
    - Text formats (TXT, MD, HTML) via direct reading

    Image Description Backends:
    - "gemini": Google Gemini API (recommended - 5x higher rate limits)
    - "granite": Local Granite Vision VLM with MLX/MPS acceleration
    - "openai": OpenAI GPT-5.4-mini API with rate limiting
    - "disabled": Skip image descriptions
    """

    def __init__(
        self,
        enable_picture_description: Optional[bool] = None,
        cache_config: Optional[CacheConfig] = None,
    ):
        """
        Initialize DocumentReader.

        Args:
            enable_picture_description: If True, enables picture description.
                                       If False, disables it. If None, uses backend setting
                                       (disabled if backend="disabled", otherwise enabled).
            cache_config: Optional cache configuration for document caching.
                         If None, caching is disabled.
        """
        # Load image processing settings
        self.image_settings = settings.image_processing

        # Initialize helper classes for composition
        self.image_processor = ImageProcessor()
        self.vision_client = VisionAPIClient()

        # Initialize cache manager if config provided
        self.cache_manager = CacheManager(cache_config) if cache_config else None

        # Determine if picture description is enabled
        if enable_picture_description is None:
            # Check legacy env var first for backwards compatibility
            env_disable = os.getenv("DISABLE_PICTURE_DESCRIPTION", "false").lower() == "true"
            if env_disable:
                self.enable_picture_description = False
            else:
                # Use backend setting (disabled if backend="disabled")
                self.enable_picture_description = (
                    self.image_settings.description_backend.lower() != "disabled"
                )
        else:
            self.enable_picture_description = enable_picture_description

    def get_cache_path(self, file_path: str) -> Optional[Path]:
        """Get the cache directory path for a document.

        Returns the path where cached content is stored, or None if caching
        is not enabled. Useful for adding additional files to the cache.

        Args:
            file_path: Path to the source document

        Returns:
            Path to cache directory, or None if caching disabled
        """
        if not self.cache_manager:
            return None

        cache_key = self.cache_manager.generate_key(
            file_path,
            self.image_settings.description_backend,
            docling_version="2.15.1",
        )
        return self.cache_manager.config.get_cache_path(cache_key)

    def _convert_with_retry(self, converter: Any, file_path: str) -> Any:
        """
        Convert document with retry on rate limit errors.

        Implements exponential backoff for OpenAI API rate limit (429) errors.
        This is critical for batch ingestion with image description enabled.

        Args:
            converter: Docling DocumentConverter instance
            file_path: Path to the document file

        Returns:
            Conversion result from Docling

        Raises:
            Exception: If all retries are exhausted or non-rate-limit error occurs
        """
        max_retries = self.image_settings.description_max_retries
        base_delay = self.image_settings.description_retry_delay

        for attempt in range(max_retries):
            try:
                return converter.convert(file_path)
            except Exception as e:
                error_str = str(e).lower()
                # Check for rate limit errors (429 or explicit message)
                is_rate_limit = (
                    "rate limit" in error_str
                    or "ratelimit" in error_str
                    or "429" in error_str
                    or "too many requests" in error_str
                )
                if is_rate_limit:
                    if attempt < max_retries - 1:
                        # Exponential backoff with base_delay (default 10s): 10s, 20s, 40s...
                        delay = base_delay * (2**attempt)
                        logger.warning(
                            f"Rate limit hit for {os.path.basename(file_path)}, "
                            f"waiting {delay:.0f}s (attempt {attempt + 1}/{max_retries})"
                        )
                        time.sleep(delay)
                    else:
                        logger.error(
                            f"Rate limit exhausted after {max_retries} attempts "
                            f"for {os.path.basename(file_path)}"
                        )
                        raise
                else:
                    # Non-rate-limit error, don't retry
                    raise

        # This line should never be reached due to the raise statements above
        # But we need to satisfy the type checker
        raise RuntimeError("Retry logic error: loop exited unexpectedly")

    def _get_image_dimensions(self, item: Any) -> tuple[float, float] | None:
        """Delegate to ImageProcessor for image dimension extraction."""
        return self.image_processor.get_image_dimensions(item)

    def _get_page_dimensions(self, docling_doc: Any) -> dict[int, tuple[float, float]]:
        """Delegate to ImageProcessor for page dimension extraction."""
        return self.image_processor.get_page_dimensions(docling_doc)

    def _should_describe_image(self, item: Any, page_dims: dict[int, tuple[float, float]]) -> bool:
        """
        Determine if image should be described by Vision API.

        Args:
            item: PictureItem from Docling
            page_dims: Dict mapping page_no to (width, height)

        Returns:
            True if image should be described
        """
        return self.image_processor.should_describe_image(item, page_dims)

    def _filter_small_images(self, docling_doc: Any) -> int:
        """Delegate to ImageProcessor for small image filtering."""
        return self.image_processor.filter_small_images(docling_doc)

    def _get_large_images(self, docling_doc: Any) -> list[tuple[Any, float, float]]:
        """Delegate to ImageProcessor for large image extraction."""
        return self.image_processor.get_large_images(docling_doc)

    def _describe_images_post_conversion(self, docling_doc: Any) -> int:
        """
        Describe large images AFTER conversion (pre-filtered to reduce API calls).

        This is the optimized two-phase approach:
        1. Docling converts PDF without image descriptions (fast)
        2. We filter images by size
        3. We call Gemini/OpenAI API only for large images

        This reduces API calls by ~44% for typical slide decks.

        Args:
            docling_doc: DoclingDocument instance after conversion

        Returns:
            Number of images described
        """
        backend = self.image_settings.description_backend.lower()

        # Get large images to describe
        large_images = self._get_large_images(docling_doc)
        total_images = sum(
            1
            for item, _ in docling_doc.iterate_items()
            if hasattr(item, "__class__") and item.__class__.__name__ == "PictureItem"
        )
        skipped = total_images - len(large_images)

        if skipped > 0:
            logger.info(
                f"Pre-filtered {skipped}/{total_images} small images, "
                f"describing {len(large_images)} large images"
            )

        if not large_images:
            return 0

        # Run async description (handle nested event loops)
        import nest_asyncio

        nest_asyncio.apply()
        described = asyncio.run(self._describe_images_async(large_images, backend))
        return described

    async def _describe_images_async(
        self, images: list[tuple[Any, float, float]], backend: str
    ) -> int:
        """
        Describe images sequentially with automatic fallback.

        Strategy:
        - Start with configured backend (gemini = cheaper)
        - If rate-limited (3 consecutive failures), fallback to openai
        - OpenAI has 500 RPM vs Gemini's 15 RPM free tier

        Args:
            images: List of (PictureItem, width, height) tuples
            backend: "gemini" or "openai" (initial backend)

        Returns:
            Number of images successfully described
        """
        from docling_core.types.doc.document import DescriptionAnnotation

        timeout = self.image_settings.description_timeout
        delay_ms = self.image_settings.description_delay_ms
        delay_seconds = delay_ms / 1000.0
        described_count = 0
        current_backend = backend
        consecutive_failures = 0
        fallback_triggered = False

        # Create Rich progress bar for image description
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(bar_width=30, complete_style="green", finished_style="bright_green"),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TextColumn("•"),
            TextColumn("[cyan]{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
            transient=False,
        ) as progress:
            task = progress.add_task(f"🖼️  Describing images via {backend}...", total=len(images))

            for i, (item, width, height) in enumerate(images):
                try:
                    # Apply inter-image delay (except for first image)
                    if i > 0 and delay_seconds > 0:
                        await asyncio.sleep(delay_seconds)

                    description = await self._call_vision_api(item, current_backend, timeout)
                    if description:
                        # Add description as annotation (Docling's standard format)
                        annotation = DescriptionAnnotation(
                            text=description,
                            provenance=current_backend,
                        )
                        item.annotations.append(annotation)
                        described_count += 1
                        consecutive_failures = 0  # Reset on success
                        progress.update(
                            task,
                            description=f"🖼️  [{current_backend.upper()}] Image {i + 1} ({width:.0f}x{height:.0f}px)",
                            advance=1,
                        )

                except RateLimitExhaustedError as e:
                    # Immediate fallback to OpenAI when Gemini rate limit exhausted
                    if current_backend == "gemini" and not fallback_triggered:
                        console.print(
                            "   [yellow]⚠ Gemini rate limit exhausted! Switching to OpenAI...[/yellow]"
                        )
                        current_backend = "openai"
                        fallback_triggered = True
                        # Retry current image with OpenAI
                        try:
                            description = await self._call_vision_api(
                                item, current_backend, timeout
                            )
                            if description:
                                annotation = DescriptionAnnotation(
                                    text=description,
                                    provenance=current_backend,
                                )
                                item.annotations.append(annotation)
                                described_count += 1
                                progress.update(
                                    task,
                                    description=f"🖼️  [OPENAI] Image {i + 1} ({width:.0f}x{height:.0f}px)",
                                    advance=1,
                                )
                        except Exception as e2:
                            console.print(f"   [red]✗ OpenAI also failed: {e2}[/red]")
                    else:
                        console.print(f"   [red]✗ Rate limit exhausted: {e}[/red]")

                except Exception as e:
                    consecutive_failures += 1
                    console.print(f"   [red]✗ Image {i + 1} failed: {e}[/red]")

        # Log summary with backend info
        if fallback_triggered:
            console.print(
                f"   [green]✓[/green] Described {described_count}/{len(images)} images (gemini → openai fallback)"
            )
        else:
            console.print(
                f"   [green]✓[/green] Described {described_count}/{len(images)} images via {backend}"
            )
        return described_count

    async def _call_vision_api(self, item: Any, backend: str, timeout: int) -> Optional[str]:
        """Delegate to VisionAPIClient for vision API calls."""
        return await self.vision_client.call_vision_api(item, backend, timeout)

    async def _call_gemini_vision(
        self, image_base64: str, prompt: str, timeout: int
    ) -> Optional[str]:
        """Delegate to VisionAPIClient for Gemini API calls."""
        return await self.vision_client.call_gemini_vision(image_base64, prompt, timeout)

    async def _call_openai_vision(
        self, image_base64: str, prompt: str, timeout: int
    ) -> Optional[str]:
        """Delegate to VisionAPIClient for OpenAI API calls."""
        return await self.vision_client.call_openai_vision(image_base64, prompt, timeout)

    def _configure_picture_description(self, pipeline_options: Any) -> None:
        """
        Configure picture description based on backend setting.

        Args:
            pipeline_options: PdfPipelineOptions instance to configure
        """
        backend = self.image_settings.description_backend.lower()

        if backend == "disabled" or not self.enable_picture_description:
            pipeline_options.do_picture_description = False
            logger.info("Picture description disabled")
            return

        pipeline_options.do_picture_description = True
        pipeline_options.generate_picture_images = True
        pipeline_options.images_scale = 2.0

        if backend == "gemini":
            self._configure_gemini_api(pipeline_options)
        elif backend == "granite":
            self._configure_granite_vlm(pipeline_options)
        elif backend == "openai":
            self._configure_openai_api(pipeline_options)
        else:
            raise ValueError(
                f"Unknown IMAGE_DESCRIPTION_BACKEND: '{backend}'. "
                "Use 'gemini', 'granite', 'openai', or 'disabled'."
            )

    def _configure_gemini_api(self, pipeline_options: Any) -> None:
        """
        Configure Google Gemini API for picture description (high rate limits).

        Gemini 2.0 Flash offers 5x higher rate limits than OpenAI (1M TPM vs 200k TPM)
        and 33% lower cost ($0.10 vs $0.15 per 1M input tokens).

        Uses OpenAI-compatible API endpoint which Docling's PictureDescriptionApiOptions supports.

        Args:
            pipeline_options: PdfPipelineOptions instance to configure

        Raises:
            ValueError: If GEMINI_API_KEY is not set
        """
        from docling.datamodel.pipeline_options import PictureDescriptionApiOptions

        gemini_api_key = self.image_settings.gemini_api_key
        if not gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY required for 'gemini' backend. "
                "Get one at https://aistudio.google.com/app/apikey"
            )

        model = self.image_settings.gemini_model
        logger.info(
            f"Using {model} for picture description "
            f"(concurrency={self.image_settings.description_concurrency}, "
            f"timeout={self.image_settings.description_timeout}s)"
        )

        pipeline_options.enable_remote_services = True
        pipeline_options.picture_description_options = PictureDescriptionApiOptions(
            url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            headers={"Authorization": f"Bearer {gemini_api_key}"},
            params={"model": model, "max_tokens": 500},
            prompt=self.vision_client.IMAGE_DESCRIPTION_PROMPT,
            concurrency=self.image_settings.description_concurrency,
            timeout=self.image_settings.description_timeout,
        )

    def _configure_granite_vlm(self, pipeline_options: Any) -> None:
        """
        Configure Granite Vision VLM for local inference.

        Uses Docling's built-in granite_picture_description which automatically
        detects hardware (MPS on Mac, CUDA on Linux/Windows with GPU).

        First run will download ~2.8GB model from HuggingFace to ~/.cache/huggingface/hub/

        Args:
            pipeline_options: PdfPipelineOptions instance to configure
        """
        from docling.datamodel.pipeline_options import granite_picture_description

        logger.info(
            "Using Granite Vision 3.3-2B for picture description. "
            "First run will download ~2.8GB model from HuggingFace."
        )

        # Use Docling's pre-configured granite_picture_description
        # This auto-detects hardware (MPS on Mac, CUDA on GPU systems)
        pipeline_options.picture_description_options = granite_picture_description

    def _configure_openai_api(self, pipeline_options: Any) -> None:
        """
        Configure OpenAI API for picture description (with rate limiting).

        Uses GPT-5.4-mini with the image-description prompt.
        Includes rate limiting configuration to handle 200k TPM limits.

        Args:
            pipeline_options: PdfPipelineOptions instance to configure

        Raises:
            ValueError: If OPENAI_API_KEY is not set
        """
        from docling.datamodel.pipeline_options import PictureDescriptionApiOptions

        openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY required for 'openai' backend. "
                "Set IMAGE_DESCRIPTION_BACKEND=granite to use local VLM instead."
            )

        logger.info(
            f"Using gpt-5.4-mini for picture description "
            f"(concurrency={self.image_settings.description_concurrency}, "
            f"timeout={self.image_settings.description_timeout}s)"
        )

        pipeline_options.enable_remote_services = True
        pipeline_options.picture_description_options = PictureDescriptionApiOptions(
            url="https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {openai_api_key}"},
            params={"model": "gpt-5.4-mini", "max_completion_tokens": 500},
            prompt=self.vision_client.IMAGE_DESCRIPTION_PROMPT,
            # Rate limiting: process one image at a time to avoid 429 errors
            concurrency=self.image_settings.description_concurrency,
            timeout=self.image_settings.description_timeout,
        )

    def read(
        self,
        file_path: str,
        on_baseline_ready: Optional[callable] = None,
    ) -> tuple[str, Optional[Any]]:
        """
        Read document content from file - supports multiple formats via Docling.

        Args:
            file_path: Path to the document file
            on_baseline_ready: Optional callback called with (baseline_content, doc, duration)
                              after document conversion but BEFORE image descriptions.
                              Allows saving baseline cache before long API calls.

        Returns:
            Tuple of (markdown_content, docling_document)
            docling_document is None for text files and audio files

        Raises:
            RuntimeError: If file cannot be read or processed
        """
        start_time = time.time()
        file_ext = os.path.splitext(file_path)[1].lower()
        file_name = os.path.basename(file_path)
        file_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0
        images_described = 0

        # Print beautiful Rich header
        _print_processing_header(file_name, file_size, file_ext)

        # Audio formats - transcribe with Whisper ASR
        audio_formats = [".mp3", ".wav", ".m4a", ".flac"]
        if file_ext in audio_formats:
            _print_stage_banner("reading")
            console.print("   [dim]🎵 Transcribing audio using Whisper ASR...[/dim]")
            content = self._transcribe_audio(file_path)
            duration = time.time() - start_time
            _print_processing_footer(file_name, len(content), duration)
            return (content, None)  # No DoclingDocument for audio

        # Docling-supported formats (convert to markdown)
        docling_formats = [
            ".pdf",
            ".docx",
            ".doc",
            ".pptx",
            ".ppt",
            ".xlsx",
            ".xls",
            ".html",
            ".htm",
        ]

        if file_ext in docling_formats:
            try:
                from docling.datamodel.base_models import InputFormat
                from docling.datamodel.pipeline_options import PdfPipelineOptions
                from docling.document_converter import DocumentConverter, PdfFormatOption

                # Configure PDF pipeline options
                backend = self.image_settings.description_backend.lower()

                if file_ext == ".pdf":
                    _print_stage_banner("converting")
                    pipeline_options = PdfPipelineOptions()

                    # Two-phase approach for API backends (gemini/openai):
                    # 1. Convert WITHOUT descriptions (fast, no API calls)
                    # 2. Filter by size, then describe only large images
                    # This reduces API calls by ~44% for typical slide decks.
                    if backend in ("gemini", "openai") and self.enable_picture_description:
                        # Phase 1: Convert without descriptions, but extract images
                        pipeline_options.do_picture_description = False
                        pipeline_options.generate_picture_images = True
                        pipeline_options.images_scale = 2.0
                        console.print(
                            "   [dim]🔄 Phase 1: Converting document (no API calls)...[/dim]"
                        )
                    else:
                        # Granite (local) or disabled: use Docling's built-in pipeline
                        self._configure_picture_description(pipeline_options)
                        console.print(f"   [dim]🔄 Converting with {backend} backend...[/dim]")

                    converter = DocumentConverter(
                        format_options={
                            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
                        }
                    )
                else:
                    _print_stage_banner("converting")
                    console.print(f"   [dim]🔄 Converting {file_ext.upper()} document...[/dim]")
                    converter = DocumentConverter()

                # Convert document
                convert_start = time.time()
                result = converter.convert(file_path)
                convert_duration = time.time() - convert_start
                console.print(
                    f"   [green]✓[/green] Converted in {_format_duration(convert_duration)}"
                )

                # Export baseline markdown (without descriptions yet)
                # This is fast and ensures we have content to cache immediately
                _print_stage_banner("analyzing")
                console.print("   [dim]📝 Exporting baseline markdown...[/dim]")
                markdown_baseline = result.document.export_to_markdown()

                # Call baseline callback if provided (for incremental cache saving)
                # This saves baseline content + images BEFORE long API calls
                if on_baseline_ready:
                    try:
                        on_baseline_ready(markdown_baseline, result.document, convert_duration)
                    except Exception as e:
                        logger.warning(f"Baseline callback failed: {e}")
                        # Continue anyway - callback failure shouldn't stop processing

                # Phase 2 for API backends: describe only large images
                # Note: This happens AFTER baseline cache save, so if it times out,
                # we still have the basic content cached
                images_described = 0
                if (
                    file_ext == ".pdf"
                    and backend in ("gemini", "openai")
                    and self.enable_picture_description
                ):
                    _print_stage_banner("describing", backend)
                    images_described = self._describe_images_post_conversion(result.document)
                elif file_ext == ".pdf":
                    # For granite backend: filter small images post-description
                    filtered_count = self._filter_small_images(result.document)
                    if filtered_count > 0:
                        console.print(f"   [dim]🖼️  Filtered {filtered_count} small images[/dim]")

                # Export final markdown AFTER image descriptions
                # This ensures descriptions are included in the final output
                console.print("   [dim]📝 Exporting final markdown (with descriptions)...[/dim]")
                markdown_content = result.document.export_to_markdown()

                # Calculate total duration
                duration = time.time() - start_time

                # Print beautiful Rich footer
                _print_processing_footer(
                    file_name, len(markdown_content), duration, images_described
                )

                # Return both markdown and DoclingDocument for HybridChunker
                return (markdown_content, result.document)

            except Exception as e:
                logger.error(f"Failed to convert {file_path} with Docling: {e}")
                console.print(f"   [red]✗ Conversion failed: {e}[/red]")
                # Fall back to raw text if Docling fails
                logger.warning(f"Falling back to raw text extraction for {file_path}")
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        content = f.read()
                        duration = time.time() - start_time
                        _print_processing_footer(file_name, len(content), duration)
                        return (content, None)
                except (IOError, OSError, UnicodeDecodeError) as e:
                    logger.error(f"Failed to read file {file_path}: {e}")
                    console.print(f"   [red]✗ Failed to read file: {e}[/red]")
                    raise RuntimeError(f"Could not read file {os.path.basename(file_path)}: {e}")

        # Text-based formats (read directly)
        else:
            try:
                _print_stage_banner("reading")
                console.print("   [dim]📄 Reading text file...[/dim]")
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                    duration = time.time() - start_time
                    _print_processing_footer(file_name, len(content), duration)
                    return (content, None)
            except UnicodeDecodeError:
                # Try with different encoding
                with open(file_path, "r", encoding="latin-1") as f:
                    content = f.read()
                    duration = time.time() - start_time
                    _print_processing_footer(file_name, len(content), duration)
                    return (content, None)

    def _transcribe_audio(self, file_path: str) -> str:
        """
        Transcribe audio file using Whisper ASR via Docling.

        Args:
            file_path: Path to the audio file

        Returns:
            Transcribed text in markdown format with timestamps

        Note:
            Returns error message string if transcription fails
        """
        try:
            from pathlib import Path

            from docling.datamodel import asr_model_specs
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import AsrPipelineOptions
            from docling.document_converter import AudioFormatOption, DocumentConverter
            from docling.pipeline.asr_pipeline import AsrPipeline

            # Use Path object - Docling expects this
            audio_path = Path(file_path).resolve()
            logger.info(f"Transcribing audio file using Whisper Turbo: {audio_path.name}")
            logger.info(f"Audio file absolute path: {audio_path}")

            # Verify file exists
            if not audio_path.exists():
                raise FileNotFoundError(f"Audio file not found: {audio_path}")

            # Configure ASR pipeline with Whisper Turbo model
            pipeline_options = AsrPipelineOptions()
            pipeline_options.asr_options = asr_model_specs.WHISPER_TURBO

            converter = DocumentConverter(
                format_options={
                    InputFormat.AUDIO: AudioFormatOption(
                        pipeline_cls=AsrPipeline,
                        pipeline_options=pipeline_options,
                    )
                }
            )

            # Transcribe the audio file - pass Path object
            result = converter.convert(audio_path)

            # Export to markdown with timestamps
            markdown_content = result.document.export_to_markdown()
            logger.info(f"Successfully transcribed {os.path.basename(file_path)}")
            return markdown_content

        except Exception as e:
            logger.error(f"Failed to transcribe {file_path} with Whisper ASR: {e}")
            return f"[Error: Could not transcribe audio file {os.path.basename(file_path)}]"

    def read_with_cache(
        self,
        file_path: str,
        use_cache: bool = True,
        save_cache: bool = True,
        dry_run: bool = False,
    ) -> tuple[str, Optional[Any]]:
        """
        Read document with optional caching.

        This method wraps the standard read() method with caching capabilities.
        First call processes and caches the document. Subsequent calls with the
        same file load instantly from cache.

        Args:
            file_path: Path to the document file
            use_cache: Use cache if available (default: True)
            save_cache: Save to cache after processing (default: True)
            dry_run: Don't save anything, just log what would happen (default: False)

        Returns:
            Tuple of (markdown_content, docling_document)

        Examples:
            # First call: processes and caches
            content, doc = reader.read_with_cache("file.pdf")

            # Second call: loads from cache instantly
            content, doc = reader.read_with_cache("file.pdf")  # 10x faster!

            # Dry run: test without saving
            content, doc = reader.read_with_cache("file.pdf", dry_run=True)
        """
        import asyncio

        # Check if cache manager available
        if not self.cache_manager or not use_cache:
            # Fallback to regular read
            return self.read(file_path)

        # Generate cache key
        cache_key = self.cache_manager.generate_key(
            file_path,
            self.image_settings.description_backend,
            docling_version="2.15.1",  # TODO: Get actual version
        )

        # Try to load from cache
        if use_cache:
            cached = self.cache_manager.load(file_path, cache_key)
            if cached:
                console.print()
                console.print(
                    "[bold green]⚡ CACHE HIT![/bold green] "
                    + "[green]Loading from cache instantly[/green] "
                    + f"([cyan]{len(cached[0]):,}[/cyan] chars)"
                )
                console.print()
                return cached

        # Cache miss - process with incremental caching
        console.print("[dim]Cache miss - processing document...[/dim]")
        baseline_saved = False
        images_data_cache = {"total": 0, "described": 0, "cached": 0}

        # Define callback to save baseline cache BEFORE descriptions
        def save_baseline_callback(baseline_content: str, doc: Any, conv_duration: float):
            nonlocal baseline_saved, images_data_cache
            if not save_cache or dry_run or not self.cache_manager:
                return

            try:
                cache_path = self.cache_manager.config.get_cache_path(cache_key)

                # Export images (before descriptions start)
                if doc and hasattr(doc, "iterate_items"):
                    from packages.ingestion.readers.cache.image_exporter import ImageExporter

                    images_dir = cache_path / "images"
                    exporter = ImageExporter(
                        format=self.cache_manager.config.image_format,
                        quality=self.cache_manager.config.image_quality,
                        max_dimension=self.cache_manager.config.max_dimension,
                        lossless=self.cache_manager.config.image_lossless,
                    )

                    # Export images asynchronously
                    manifest = asyncio.run(exporter.export_all_images(doc, images_dir))

                    images_data_cache = {
                        "total": len(manifest.images),
                        "described": 0,  # Will be updated later
                        "cached": len(manifest.images),
                        "manifest_path": str(images_dir / "manifest.json"),
                    }

                # Save baseline cache (fast!)
                duration_ms = int(conv_duration * 1000)
                self.cache_manager.save(
                    file_path=file_path,
                    cache_key=cache_key,
                    content=baseline_content,
                    doc=doc,
                    images_data=images_data_cache,
                    backend=self.image_settings.description_backend,
                    duration_ms=duration_ms,
                )
                baseline_saved = True
                console.print()
                console.print(
                    f"[bold green]💾 BASELINE CACHED[/bold green] "
                    f"[green]Saved before descriptions ({len(baseline_content):,} chars)[/green]"
                )

            except Exception as e:
                logger.warning(f"Failed to save baseline cache: {e}")
                # Continue anyway - baseline cache failure shouldn't stop processing

        if dry_run:
            console.print()
            console.print(
                "[bold yellow]⚠ DRY RUN[/bold yellow] [yellow]Would process with caching:[/yellow]"
            )
            console.print(f"   [dim]Key: {cache_key[:40]}...[/dim]")
            console.print()

        # Read with callback to save baseline before descriptions
        content, doc = self.read(file_path, on_baseline_ready=save_baseline_callback)

        if dry_run:
            console.print(f"   [dim]Final content: {len(content):,} chars[/dim]")
            if doc and hasattr(doc, "pictures"):
                console.print(f"   [dim]Images: {len(doc.pictures)}[/dim]")
            console.print()
            return content, doc

        # Update cache with final content (including descriptions)
        if save_cache and baseline_saved:
            try:
                # Count described images from doc annotations
                described_count = 0
                if doc and hasattr(doc, "iterate_items"):
                    for item, _ in doc.iterate_items():
                        if hasattr(item, "annotations") and item.annotations:
                            for ann in item.annotations:
                                if hasattr(ann, "text") and ann.text:
                                    described_count += 1
                                    break

                # Update content in cache
                self.cache_manager.update_content(
                    cache_key=cache_key,
                    content=content,
                    images_described=described_count,
                )
                console.print(
                    f"[bold green]✓ CACHE FINALIZED[/bold green] "
                    f"[green]Updated with {described_count} image descriptions[/green]"
                )
            except Exception as e:
                logger.warning(f"Failed to update cache with descriptions: {e}")
                # Cache has baseline at least - non-critical error

        return content, doc
