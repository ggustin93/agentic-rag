"""
Unit tests for ImageProcessor class.

Tests cover image dimension extraction, filtering logic, and page coverage calculations.
"""

import logging
from unittest.mock import MagicMock

import pytest

from packages.ingestion.readers.image_processor import ImageProcessor

logger = logging.getLogger(__name__)


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def image_processor():
    """Create ImageProcessor instance for testing."""
    return ImageProcessor()


@pytest.fixture
def mock_picture_item():
    """Create a mock PictureItem for testing image processing."""
    item = MagicMock()
    item.image = MagicMock()
    item.image.size = MagicMock()
    item.image.size.width = 800
    item.image.size.height = 600
    item.prov = [MagicMock()]
    item.prov[0].page_no = 1
    item.prov[0].bbox = MagicMock()
    item.prov[0].bbox.l = 0
    item.prov[0].bbox.t = 0
    item.prov[0].bbox.r = 800
    item.prov[0].bbox.b = 600
    return item


@pytest.fixture
def mock_docling_doc():
    """Create a mock DoclingDocument for testing."""
    doc = MagicMock()
    doc.pages = {1: MagicMock()}
    doc.pages[1].size = MagicMock()
    doc.pages[1].size.width = 1000
    doc.pages[1].size.height = 1000
    return doc


# ============================================================================
# ImageProcessor Tests
# ============================================================================


@pytest.mark.unit
class TestImageProcessor:
    """Unit tests for ImageProcessor class."""

    def test_get_image_dimensions_from_image_size(self, image_processor):
        """Test extracting dimensions from image.size attribute."""
        # Create mock PictureItem with image.size
        item = MagicMock()
        item.image = MagicMock()
        item.image.size = MagicMock()
        item.image.size.width = 800
        item.image.size.height = 600
        item.prov = []  # No provenance needed

        dimensions = image_processor.get_image_dimensions(item)

        assert dimensions == (800, 600)

    def test_get_image_dimensions_from_bbox(self, image_processor):
        """Test extracting dimensions from provenance bbox."""
        # Create mock PictureItem with bbox in provenance
        item = MagicMock()
        item.image = None  # No image size
        item.prov = [MagicMock()]
        item.prov[0].bbox = MagicMock()
        item.prov[0].bbox.l = 100
        item.prov[0].bbox.t = 100
        item.prov[0].bbox.r = 500
        item.prov[0].bbox.b = 400

        dimensions = image_processor.get_image_dimensions(item)

        assert dimensions == (400, 300)  # r-l=400, b-t=300

    def test_get_image_dimensions_returns_none_when_unavailable(self, image_processor):
        """Test that None is returned when dimensions are unavailable."""
        item = MagicMock()
        item.image = None
        item.prov = []

        dimensions = image_processor.get_image_dimensions(item)

        assert dimensions is None

    def test_get_page_dimensions(self, image_processor, mock_docling_doc):
        """Test extracting page dimensions from DoclingDocument."""
        page_dims = image_processor.get_page_dimensions(mock_docling_doc)

        assert page_dims == {1: (1000, 1000)}

    def test_get_page_dimensions_empty_document(self, image_processor):
        """Test extracting page dimensions from empty document."""
        doc = MagicMock()
        doc.pages = {}

        page_dims = image_processor.get_page_dimensions(doc)

        assert page_dims == {}

    def test_should_describe_image_large_enough(self, image_processor, mock_picture_item):
        """Test that sufficiently large images should be described."""
        # Mock image is 800x600 = 480000 area
        page_dims = {1: (1000, 1000)}  # Page is 1000x1000 = 1000000 area

        result = image_processor.should_describe_image(mock_picture_item, page_dims)

        assert result is True

    def test_should_describe_image_too_small(self, image_processor, mock_picture_item):
        """Test that very small images should not be described."""
        # Make image very small
        mock_picture_item.image.size.width = 50
        mock_picture_item.image.size.height = 50  # 2500 area
        page_dims = {1: (1000, 1000)}

        result = image_processor.should_describe_image(mock_picture_item, page_dims)

        assert result is False

    def test_should_describe_image_full_page(self, image_processor, mock_picture_item):
        """Full-page images are described: only small images are filtered by area."""
        # Image covers 90% of the page; page coverage is no longer a filter
        mock_picture_item.image.size.width = 950
        mock_picture_item.image.size.height = 950  # 902500 area
        # Page is 1000x1000 = 1000000 area
        # Coverage = 902500/1000000 = 90.25% > 85%
        page_dims = {1: (1000, 1000)}

        result = image_processor.should_describe_image(mock_picture_item, page_dims)

        assert result is True

    def test_should_describe_image_unknown_dimensions(self, image_processor):
        """Test that images with unknown dimensions should be described."""
        item = MagicMock()
        item.image = None
        item.prov = []
        page_dims = {}

        result = image_processor.should_describe_image(item, page_dims)

        assert result is True  # Describe if we can't determine size

    def test_filter_small_images_skips_non_picture_items(self, image_processor):
        """Test that filter_small_images skips non-PictureItem objects."""
        # Create a document with only non-picture items
        doc = MagicMock()
        doc.iterate_items.return_value = [
            (MagicMock(), 1),  # Not a PictureItem
            (MagicMock(), 1),  # Not a PictureItem
        ]

        filtered_count = image_processor.filter_small_images(doc)

        assert filtered_count == 0  # No items filtered

    def test_get_large_images_skips_non_picture_items(self, image_processor):
        """Test that get_large_images skips non-PictureItem objects."""
        # Create a document with only non-picture items
        doc = MagicMock()
        doc.iterate_items.return_value = [
            (MagicMock(), 1),  # Not a PictureItem
        ]
        doc.pages = {1: MagicMock()}
        doc.pages[1].size = MagicMock()
        doc.pages[1].size.width = 1000
        doc.pages[1].size.height = 1000

        large_images = image_processor.get_large_images(doc)

        assert large_images == []  # No large images found

    def test_image_settings_initialized(self, image_processor):
        """Test that image settings are loaded from configuration."""
        assert hasattr(image_processor, "image_settings")
        assert image_processor.image_settings is not None

    def test_should_describe_image_with_prov_check(self, image_processor, mock_picture_item):
        """Test should_describe_image handles prov attribute correctly."""
        # Test with no prov
        mock_picture_item.prov = []
        page_dims = {1: (1000, 1000)}
        result = image_processor.should_describe_image(mock_picture_item, page_dims)
        assert result is True  # Should describe if no prov

    def test_get_image_dimensions_bbox_fallback(self, image_processor):
        """Test bbox fallback when image.size is None."""
        item = MagicMock()
        item.image = MagicMock()
        item.image.size = None  # No size
        item.prov = [MagicMock()]
        item.prov[0].bbox = MagicMock()
        item.prov[0].bbox.l = 0
        item.prov[0].bbox.t = 0
        item.prov[0].bbox.r = 500
        item.prov[0].bbox.b = 400

        dimensions = image_processor.get_image_dimensions(item)

        assert dimensions == (500, 400)

    def test_get_page_dimensions_no_size_attribute(self, image_processor):
        """Test get_page_dimensions handles pages without size."""
        doc = MagicMock()
        doc.pages = {1: MagicMock()}
        # Page has no size attribute
        del doc.pages[1].size

        page_dims = image_processor.get_page_dimensions(doc)

        assert page_dims == {}

    def test_should_describe_image_page_not_in_dims(self, image_processor, mock_picture_item):
        """Test should_describe_image when page not in page_dims."""
        mock_picture_item.prov[0].page_no = 99  # Page that doesn't exist
        page_dims = {1: (1000, 1000)}  # Only page 1 exists

        result = image_processor.should_describe_image(mock_picture_item, page_dims)

        assert result is True  # Describe if page not found

    def test_get_page_dimensions_no_pages_attribute(self, image_processor):
        """Test get_page_dimensions handles doc without pages."""
        doc = MagicMock()
        del doc.pages  # No pages attribute

        page_dims = image_processor.get_page_dimensions(doc)

        assert page_dims == {}
