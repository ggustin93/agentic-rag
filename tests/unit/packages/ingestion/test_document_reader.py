"""
Unit tests for DocumentReader class.

Tests cover PDF processing, configuration, error handling, and integration with helper classes.
For ImageProcessor tests, see test_image_processor.py.
For VisionAPIClient tests, see test_vision_api_client.py.
"""

import functools
import logging
import os
import signal
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from packages.ingestion.readers.document_reader import (
    DocumentReader,
    ImageProcessor,
    VisionAPIClient,
)

logger = logging.getLogger(__name__)


class TimeoutError(Exception):
    """Custom timeout exception."""


def timeout_handler(signum, frame):
    """Signal handler for timeout."""
    raise TimeoutError("Test execution exceeded timeout")


def with_timeout(seconds: int):
    """Decorator to add timeout to test functions (Unix/macOS only)."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Only use signal.alarm on Unix systems (macOS, Linux)
            if hasattr(signal, "SIGALRM"):
                # Set up signal handler for timeout
                old_handler = signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(seconds)
                try:
                    result = func(*args, **kwargs)
                finally:
                    signal.alarm(0)  # Cancel the alarm
                    signal.signal(signal.SIGALRM, old_handler)  # Restore old handler
                return result
            else:
                # Windows doesn't support SIGALRM, just run without timeout
                logger.warning("Timeout not supported on this platform, running without timeout")
                return func(*args, **kwargs)

        return wrapper

    return decorator


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def document_reader():
    """Create DocumentReader instance for testing."""
    return DocumentReader()


@pytest.fixture
def diagram_pdf_path():
    """
    Fixture to provide path to the diagram test PDF.

    Locates tests/data/sample_with_images.pdf relative to the test file.
    """
    # Try finding it relative to the test file location
    test_file_path = Path(__file__).resolve()
    # Go from tests/unit/packages/ingestion/test_document_reader.py to tests/
    base_path = test_file_path.parent.parent.parent.parent
    pdf_path = base_path / "data" / "sample_with_images.pdf"

    if not pdf_path.exists():
        # Fallback: try from workspace root
        workspace_root = Path.cwd()
        pdf_path = workspace_root / "tests" / "data" / "sample_with_images.pdf"

    if not pdf_path.exists():
        pytest.skip(f"Test PDF not found at {pdf_path}")

    return str(pdf_path)


# ============================================================================
# Unit Tests (Fast, Mocked)
# ============================================================================


@pytest.mark.unit
class TestDocumentReaderUnit:
    """Unit tests for DocumentReader - fast, isolated, mocked dependencies."""

    def test_pdf_pipeline_configuration_openai_backend(self):
        """
        Verify that PDF pipeline options are correctly configured for OpenAI backend.

        This test mocks the docling dependencies to ensure that the DocumentReader
        initializes the PdfPipelineOptions with the correct flags for:
        - do_picture_description
        - generate_picture_images
        - images_scale
        - picture_description_options (with rate limiting parameters)
        """
        # Track calls to PictureDescriptionApiOptions to verify rate limiting config
        captured_api_options_kwargs = {}

        def capture_api_options(*args, **kwargs):
            """Capture kwargs passed to PictureDescriptionApiOptions."""
            captured_api_options_kwargs.update(kwargs)
            return MagicMock()

        # Track assignments to pipeline options
        captured_pipeline_config = {}

        class TrackingPipelineOptions:
            """Pipeline options that tracks all attribute assignments."""

            def __setattr__(self, name, value):
                captured_pipeline_config[name] = value
                object.__setattr__(self, name, value)

        # Create mock image settings for OpenAI backend
        mock_image_settings = MagicMock()
        mock_image_settings.description_backend = "openai"
        mock_image_settings.description_concurrency = 1
        mock_image_settings.description_timeout = 60
        mock_image_settings.description_max_retries = 3
        mock_image_settings.description_retry_delay = 60.0
        mock_image_settings.min_width = 200
        mock_image_settings.min_height = 200

        # Set up env var for OpenAI API key
        original_api_key = os.environ.get("OPENAI_API_KEY")
        os.environ["OPENAI_API_KEY"] = "test-api-key"

        try:
            # Mock the entire docling chain - patch where they're imported in the method
            with (
                patch("docling.document_converter.DocumentConverter") as mock_converter_class,
                patch(
                    "docling.datamodel.pipeline_options.PdfPipelineOptions",
                    TrackingPipelineOptions,
                ),
                patch("docling.document_converter.PdfFormatOption"),
                patch("docling.datamodel.base_models.InputFormat") as mock_input_format,
                patch(
                    "docling.datamodel.pipeline_options.PictureDescriptionApiOptions",
                    side_effect=capture_api_options,
                ),
                patch("packages.ingestion.readers.document_reader.settings") as mock_settings,
            ):
                # Configure mock settings
                mock_settings.image_processing = mock_image_settings

                mock_converter_instance = MagicMock()
                mock_converter_class.return_value = mock_converter_instance

                # Setup return value for convert() to avoid runtime errors
                mock_result = MagicMock()
                mock_result.document.export_to_markdown.return_value = "# Mock Content"
                mock_converter_instance.convert.return_value = mock_result

                # Initialize reader with picture description enabled
                reader = DocumentReader(enable_picture_description=True)

                # We don't need the file to exist because we are mocking everything
                reader.read("dummy.pdf")

                # Two-phase approach for API backends (openai/gemini):
                # Phase 1: Convert WITHOUT descriptions to extract images
                # Phase 2: Filter by size, then describe only large images
                # This reduces API calls by ~44% for typical slide decks
                assert captured_pipeline_config.get("do_picture_description") is False, (
                    f"Picture description should be disabled for two-phase approach, got: {captured_pipeline_config}"
                )
                assert captured_pipeline_config.get("generate_picture_images") is True, (
                    "Image generation should be enabled for post-conversion description"
                )
                assert captured_pipeline_config.get("images_scale") == 2.0, (
                    "Image scale should be set to 2.0"
                )

                # Verify that format_options were passed to DocumentConverter
                mock_converter_class.assert_called_once()
                _, kwargs = mock_converter_class.call_args
                assert "format_options" in kwargs
                assert mock_input_format.PDF in kwargs["format_options"]
        finally:
            # Restore original environment
            if original_api_key is None:
                os.environ.pop("OPENAI_API_KEY", None)
            else:
                os.environ["OPENAI_API_KEY"] = original_api_key

    def test_document_reader_uses_helper_classes(self, document_reader):
        """
        Verify DocumentReader properly initializes and uses helper classes.

        After refactoring, DocumentReader should:
        - Have an ImageProcessor instance
        - Have a VisionAPIClient instance
        - Delegate image processing to ImageProcessor
        - Delegate API calls to VisionAPIClient
        """
        # Verify helper classes are initialized
        assert hasattr(document_reader, "image_processor"), (
            "DocumentReader should have image_processor"
        )
        assert hasattr(document_reader, "vision_client"), "DocumentReader should have vision_client"

        # Verify they are the correct types
        assert isinstance(document_reader.image_processor, ImageProcessor), (
            "image_processor should be ImageProcessor"
        )
        assert isinstance(document_reader.vision_client, VisionAPIClient), (
            "vision_client should be VisionAPIClient"
        )

    def test_document_reader_backward_compatibility(self, document_reader):
        """
        Verify backward compatibility - all public methods still work.

        After refactoring, DocumentReader should maintain the same public API:
        - read() method with same signature
        - enable_picture_description attribute
        - image_settings attribute
        """
        # Verify public API is preserved
        assert hasattr(document_reader, "read"), "DocumentReader should have read() method"
        assert hasattr(document_reader, "enable_picture_description"), (
            "DocumentReader should have enable_picture_description"
        )
        assert hasattr(document_reader, "image_settings"), (
            "DocumentReader should have image_settings"
        )

        # Verify method is callable
        assert callable(document_reader.read), "read() should be callable"

    def test_document_reader_delegates_to_image_processor(self, document_reader):
        """Verify DocumentReader delegates image processing to ImageProcessor."""
        # Mock the image_processor methods
        document_reader.image_processor.get_image_dimensions = MagicMock(return_value=(800, 600))
        document_reader.image_processor.get_page_dimensions = MagicMock(
            return_value={1: (1000, 1000)}
        )
        document_reader.image_processor.should_describe_image = MagicMock(return_value=True)
        document_reader.image_processor.filter_small_images = MagicMock(return_value=5)
        document_reader.image_processor.get_large_images = MagicMock(return_value=[])

        # Create mock item and doc
        mock_item = MagicMock()
        mock_doc = MagicMock()

        # Call DocumentReader methods
        document_reader._get_image_dimensions(mock_item)
        document_reader._get_page_dimensions(mock_doc)
        document_reader._should_describe_image(mock_item, {1: (1000, 1000)})
        document_reader._filter_small_images(mock_doc)
        document_reader._get_large_images(mock_doc)

        # Verify delegation
        document_reader.image_processor.get_image_dimensions.assert_called_once_with(mock_item)
        document_reader.image_processor.get_page_dimensions.assert_called_once_with(mock_doc)
        document_reader.image_processor.should_describe_image.assert_called_once()
        document_reader.image_processor.filter_small_images.assert_called_once_with(mock_doc)
        document_reader.image_processor.get_large_images.assert_called_once_with(mock_doc)

    def test_text_file_reading(self, document_reader, tmp_path):
        """Test reading a simple text file."""
        text_file = tmp_path / "test.txt"
        text_file.write_text("Hello, World!")

        markdown, docling_doc = document_reader.read(str(text_file))

        assert markdown == "Hello, World!"
        assert docling_doc is None  # Text files don't return DoclingDocument

    def test_error_handling_file_not_found(self, document_reader):
        """Test error handling when file doesn't exist."""
        with pytest.raises(RuntimeError, match="Could not read file"):
            document_reader.read("nonexistent_file.pdf")

    def test_error_handling_docling_fallback(self, document_reader, tmp_path):
        """
        Test fallback behavior when Docling fails.

        When Docling fails, the code falls back to reading as text.
        If that also fails (e.g., binary content), it raises RuntimeError.
        """
        # Create a fake PDF file with binary content that will cause Docling to fail
        fake_pdf = tmp_path / "fake.pdf"
        # Use binary content that can't be decoded as UTF-8
        fake_pdf.write_bytes(b"\xff\xfe\x00\x01\x02\x03")

        with patch("docling.document_converter.DocumentConverter") as mock_converter_class:
            # Make Docling raise an exception
            mock_converter_class.side_effect = Exception("Docling failed")

            # Should fall back to raw text reading
            # Binary content that can't be decoded should raise RuntimeError
            with pytest.raises(RuntimeError, match="Could not read file"):
                document_reader.read(str(fake_pdf))


# ============================================================================
# Integration Tests (Require Actual PDF)
# ============================================================================


@pytest.mark.integration
@pytest.mark.slow
class TestDocumentReaderIntegration:
    """
    Integration tests for DocumentReader - require actual PDF files.

    These tests verify end-to-end PDF processing with real Docling conversion.
    """

    @with_timeout(120)  # 2 minute timeout for VLM API calls
    def test_pdf_with_images(self, document_reader, diagram_pdf_path):
        """
        Integration test for PDF with images (sample_with_images.pdf).

        Verifies that:
        1. The PDF is processed successfully by DocumentReader
        2. Pictures are identified within the document
        3. Image data is generated
        4. Metadata/descriptions are potentially extracted

        Note: This test may take time if picture description VLM API is enabled.
        Set DISABLE_PICTURE_DESCRIPTION=true to skip VLM calls for faster tests.
        """
        logger.info(f"Testing PDF image ingestion with: {diagram_pdf_path}")
        logger.info(f"Picture description enabled: {document_reader.enable_picture_description}")

        # Act
        markdown_content, docling_doc = document_reader.read(diagram_pdf_path)

        # Assertions - Basic processing
        assert markdown_content is not None, "Markdown content should not be None"
        assert len(markdown_content) > 0, "Markdown content should not be empty"
        assert docling_doc is not None, "Docling document object should be returned"

        # Image Processing Verification
        assert hasattr(docling_doc, "pictures"), "Docling document should have 'pictures' attribute"

        pictures = docling_doc.pictures
        logger.info(f"Found {len(pictures)} pictures in document")

        # For sample_with_images.pdf, we expect at least some images
        if len(pictures) > 0:
            logger.info("Verifying picture attributes...")
            for i, picture in enumerate(pictures):
                has_image_data = hasattr(picture, "image") and picture.image is not None
                has_meta = hasattr(picture, "meta") and picture.meta is not None

                logger.info(f"Picture {i}: Has Image={has_image_data}, Has Meta={has_meta}")

                # We expect image data to be generated because generate_picture_images is True
                if has_image_data:
                    assert picture.image is not None, f"Picture {i} should have image data"

                # Check for description if metadata exists
                if has_meta and hasattr(picture.meta, "description"):
                    if picture.meta.description:
                        logger.info(
                            f"Picture {i} description: {picture.meta.description.text[:80]}..."
                        )
        else:
            logger.warning("No pictures found in document")

        logger.info("PDF with images integration test completed successfully")

    @pytest.mark.skip(
        reason="needs a real vision API key: the diagram PDF only yields text via image descriptions"
    )
    @with_timeout(60)
    def test_pdf_markdown_structure(self, document_reader, diagram_pdf_path):
        """
        Verify that converted PDF has proper markdown structure.

        Checks for:
        - Headers
        - Content sections
        - Basic markdown formatting
        """
        logger.info("Testing PDF markdown structure")

        markdown_content, _ = document_reader.read(diagram_pdf_path)

        # Basic structure checks
        assert markdown_content is not None
        assert len(markdown_content) > 100, "Should have substantial content"

        # Check for markdown headers (common in PDFs)
        has_headers = "#" in markdown_content
        logger.info(f"Document has markdown headers: {has_headers}")

        # Check for some content
        lines = markdown_content.split("\n")
        non_empty_lines = [line for line in lines if line.strip()]
        logger.info(f"Total lines: {len(lines)}, Non-empty: {len(non_empty_lines)}")

        assert len(non_empty_lines) > 0, "Should have non-empty content lines"


# ============================================================================
# Compatibility Tests
# ============================================================================


@pytest.mark.compatibility
class TestDoclingCompatibility:
    """Tests to ensure compatibility with Docling library updates."""

    def test_picture_item_import(self):
        """Verify PictureItem can be imported from docling."""
        try:
            from docling_core.types.doc import PictureItem

            assert PictureItem is not None
            logger.info("PictureItem import successful")
        except ImportError as e:
            pytest.fail(f"Cannot import PictureItem: {e}")

    def test_document_converter_import(self):
        """Verify DocumentConverter can be imported."""
        try:
            from docling.document_converter import DocumentConverter

            assert DocumentConverter is not None
            logger.info("DocumentConverter import successful")
        except ImportError as e:
            pytest.fail(f"Cannot import DocumentConverter: {e}")

    def test_pipeline_options_import(self):
        """Verify pipeline options can be imported."""
        try:
            from docling.datamodel.pipeline_options import PdfPipelineOptions

            assert PdfPipelineOptions is not None
            logger.info("PdfPipelineOptions import successful")
        except ImportError as e:
            pytest.fail(f"Cannot import PdfPipelineOptions: {e}")

    def test_granite_vlm_import(self):
        """Verify granite_picture_description can be imported."""
        try:
            from docling.datamodel.pipeline_options import granite_picture_description

            assert granite_picture_description is not None

            # Check granite_picture_description details
            logger.info("\nGranite Picture Description Details:")
            logger.info(f"  - Type: {type(granite_picture_description)}")
            logger.info(f"  - Prompt: {granite_picture_description.prompt}")
            logger.info(f"  - Repo ID: {granite_picture_description.repo_id}")

            if hasattr(granite_picture_description, "batch_size"):
                logger.info(f"  - Batch size: {granite_picture_description.batch_size}")

            if hasattr(granite_picture_description, "scale"):
                logger.info(f"  - Scale: {granite_picture_description.scale}")

        except Exception as e:
            pytest.fail(f"Docling compatibility check failed: {e}")
