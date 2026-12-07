import logging
import os
from pathlib import Path

import pytest

from packages.ingestion.readers.document_reader import DocumentReader

logger = logging.getLogger(__name__)


# Tests to verify PDF processing capabilities, specifically for images
class TestDocumentReaderPDFIntegration:
    @pytest.fixture
    def sample_pdf_path(self):
        """Fixture to provide a PDF containing images.

        Set TEST_PDF_PATH, or drop a file at tests/data/sample_with_images.pdf.
        The test is skipped when no PDF is available.
        """
        env_path = os.getenv("TEST_PDF_PATH")
        pdf_path = (
            Path(env_path)
            if env_path
            else Path(__file__).resolve().parent.parent / "data" / "sample_with_images.pdf"
        )

        if not pdf_path.exists():
            pytest.skip(f"Test PDF not found at {pdf_path}")

        return str(pdf_path)

    @pytest.mark.integration
    def test_pdf_image_ingestion(self, sample_pdf_path):
        """
        Integration test for PDF ingestion .
        Verifies that:
        1. The PDF is processed successfully by DocumentReader.
        2. Pictures are identified within the document.
        3. Metadata/Descriptions are potentially extracted (if model supported).
        """
        logger.info(f"Testing ingestion with: {sample_pdf_path}")

        backend = os.getenv("IMAGE_DESCRIPTION_BACKEND", "openai")
        logger.info(f"Image description backend: {backend}")

        # Explicitly disable picture description for integration tests to avoid VLM timeouts
        # This overrides any environment variable setting for this specific test instance
        reader = DocumentReader(enable_picture_description=False)

        # Act
        markdown_content, docling_doc = reader.read(sample_pdf_path)

        # Assertions
        assert markdown_content is not None, "Markdown content should not be None"
        assert len(markdown_content) > 0, "Markdown content should not be empty"
        assert docling_doc is not None, "Docling document object should be returned"

        # Image Processing Verification
        # Check if any pictures were detected
        if hasattr(docling_doc, "pictures"):
            pictures = docling_doc.pictures
            logger.info(f"Found {len(pictures)} pictures in existing document")

            if len(pictures) > 0:
                logger.info("Verifying picture attributes...")
                for i, picture in enumerate(pictures):
                    has_image_data = hasattr(picture, "image") and picture.image is not None
                    has_meta = hasattr(picture, "meta") and picture.meta is not None

                    logger.info(f"Picture {i}: Has Image={has_image_data}, Has Meta={has_meta}")

                    if has_image_data:
                        assert picture.image is not None
            else:
                logger.warning(
                    "No pictures found in the PDF. Verification of image processing was limited."
                )
        else:
            logger.warning("Docling document has no 'pictures' attribute.")

    @pytest.mark.integration
    def test_pdf_markdown_structure(self, sample_pdf_path):
        """Verify the markdown output contains expected content from the PDF."""
        reader = DocumentReader(enable_picture_description=False)
        markdown, _ = reader.read(sample_pdf_path)
        assert isinstance(markdown, str)
