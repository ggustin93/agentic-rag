import logging

import pytest

logger = logging.getLogger(__name__)


class TestEnvironmentHealth:
    """Test suite to verify environment health and dependency capabilities."""

    def test_docling_version_and_capabilities(self):
        """Test Docling version and available features."""
        try:
            import docling

            logger.info(
                f"Docling version: {docling.__version__ if hasattr(docling, '__version__') else 'unknown'}"
            )
        except ImportError:
            pytest.fail("Docling module not found")

        # Check available pipeline options
        try:
            from docling.datamodel.pipeline_options import (
                PdfPipelineOptions,
                granite_picture_description,
            )
        except ImportError as e:
            pytest.fail(f"Failed to import Docling pipeline options: {e}")

        # Create a pipeline options instance and check its attributes
        pipeline_options = PdfPipelineOptions()

        # Check available attributes
        attrs_to_check = [
            "do_picture_description",
            "generate_picture_images",
            "images_scale",
            "picture_description_options",
        ]

        for attr in attrs_to_check:
            assert hasattr(pipeline_options, attr), f"PdfPipelineOptions missing attribute: {attr}"

        # Test setting the options
        pipeline_options.do_picture_description = True
        pipeline_options.generate_picture_images = True
        pipeline_options.images_scale = 2.0
        pipeline_options.picture_description_options = granite_picture_description

        assert pipeline_options.do_picture_description is True
        assert pipeline_options.generate_picture_images is True
        assert pipeline_options.images_scale == 2.0
        # Check that it is one of the valid options types.
        # Note: The actual type name might vary depending on docling version (e.g. PictureDescriptionVlmOptions)
        type_name = type(pipeline_options.picture_description_options).__name__
        assert "PictureDescription" in type_name and "Options" in type_name

    def test_granite_description_details(self):
        """Test granite picture description details."""
        try:
            from docling.datamodel.pipeline_options import granite_picture_description
        except ImportError:
            pytest.fail(
                "graite_picture_description not found in docling.datamodel.pipeline_options"
            )

        logger.info(f"Granite Prompt: {granite_picture_description.prompt}")
        logger.info(f"Granite Repo ID: {granite_picture_description.repo_id}")

        assert hasattr(granite_picture_description, "prompt")
        assert hasattr(granite_picture_description, "repo_id")

        # Check if it has other useful attributes
        if hasattr(granite_picture_description, "batch_size"):
            logger.info(f"Granite Batch size: {granite_picture_description.batch_size}")

        if hasattr(granite_picture_description, "scale"):
            logger.info(f"Granite Scale: {granite_picture_description.scale}")
