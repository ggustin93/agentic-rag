"""
Image processing module for document ingestion.

Handles image filtering, dimension extraction, and description logic.
Separates concerns from document reading to improve maintainability.
"""

import logging
from typing import Any

from packages.config import settings

logger = logging.getLogger(__name__)


class ImageProcessor:
    """
    Handles image processing for document ingestion.

    Responsibilities:
    - Filter small/large images based on size and page coverage
    - Extract image dimensions from Docling PictureItems
    - Determine which images should be described by vision APIs
    - Manage image filtering statistics
    """

    def __init__(self):
        """Initialize ImageProcessor with settings from configuration."""
        self.image_settings = settings.image_processing
        # Note: Page coverage filter removed - only size-based filtering now

    def get_image_dimensions(self, item: Any) -> tuple[float, float] | None:
        """
        Extract width and height from a PictureItem.

        Args:
            item: PictureItem instance from Docling document

        Returns:
            (width, height) tuple or None if dimensions unavailable
        """
        width, height = None, None

        # Try to get size from image reference first (more accurate)
        if hasattr(item, "image") and item.image is not None:
            if hasattr(item.image, "size") and item.image.size:
                width = item.image.size.width
                height = item.image.size.height

        # Fall back to bounding box from provenance
        if width is None or height is None:
            prov = item.prov[0] if item.prov else None
            if prov and hasattr(prov, "bbox") and prov.bbox:
                # bbox has properties: l (left), t (top), r (right), b (bottom)
                width = abs(prov.bbox.r - prov.bbox.l)
                height = abs(prov.bbox.b - prov.bbox.t)

        if width is None or height is None:
            return None
        return (width, height)

    def get_page_dimensions(self, docling_doc: Any) -> dict[int, tuple[float, float]]:
        """
        Extract page dimensions from DoclingDocument.

        Args:
            docling_doc: DoclingDocument instance after conversion

        Returns:
            Dict mapping page_no to (width, height) tuple
        """
        page_dims: dict[int, tuple[float, float]] = {}
        if hasattr(docling_doc, "pages") and docling_doc.pages:
            for page_no, page in docling_doc.pages.items():
                if hasattr(page, "size") and page.size:
                    page_dims[page_no] = (page.size.width, page.size.height)
        return page_dims

    def should_describe_image(self, item: Any, page_dims: dict[int, tuple[float, float]]) -> bool:
        """
        Determine if image should be described by Vision API.

        Filters out:
        - Small images (area < min_area) - icons, logos

        Args:
            item: PictureItem from Docling
            page_dims: Dict mapping page_no to (width, height) - kept for API compatibility

        Returns:
            True if image should be described
        """
        # Get dimensions
        dims = self.get_image_dimensions(item)
        if dims is None:
            return True  # Describe if we can't determine size

        width, height = dims
        area = width * height

        # Filter small images only (icons, logos, etc.)
        if area < self.image_settings.min_area:
            return False

        # All other images are described (including full-page slides)
        return True

    def filter_small_images(self, docling_doc: Any) -> int:
        """
        Filter out small images from Docling document.

        Small images (icons, logos, banners, sidebars) are typically not informative
        for RAG and waste API calls for description.

        Args:
            docling_doc: DoclingDocument instance after conversion

        Returns:
            Number of images filtered out
        """
        from docling_core.types.doc import PictureItem

        min_area = self.image_settings.min_area
        filtered_count = 0

        # Use documented iterate_items() method to access pictures
        if not hasattr(docling_doc, "iterate_items"):
            return 0

        for item, _level in docling_doc.iterate_items():
            if not isinstance(item, PictureItem):
                continue

            dimensions = self.get_image_dimensions(item)
            if dimensions is None:
                continue

            width, height = dimensions

            # Area-based filter: catches thin banners and sidebars
            area = width * height
            if area < min_area:
                # Clear the description text for small images
                if hasattr(item, "text") and item.text:
                    logger.debug(
                        f"Filtering small image ({width:.0f}x{height:.0f}px, "
                        f"area {area:.0f} < {min_area})"
                    )
                    item.text = ""
                    filtered_count += 1

        if filtered_count > 0:
            logger.info(f"Filtered {filtered_count} small images (area < {min_area}px²)")

        return filtered_count

    def get_large_images(self, docling_doc: Any) -> list[tuple[Any, float, float]]:
        """
        Get list of large images that should be described.

        Returns list of (PictureItem, width, height) tuples for images that pass
        both size and page coverage filters.

        Args:
            docling_doc: DoclingDocument instance after conversion

        Returns:
            List of (PictureItem, width, height) tuples
        """
        from docling_core.types.doc import PictureItem

        large_images = []
        skipped_images = []

        if not hasattr(docling_doc, "iterate_items"):
            return []

        min_area = self.image_settings.min_area

        for item, _level in docling_doc.iterate_items():
            if not isinstance(item, PictureItem):
                continue

            dimensions = self.get_image_dimensions(item)
            if dimensions is None:
                continue

            width, height = dimensions
            area = width * height

            # Check why image would be filtered
            if area < min_area:
                skipped_images.append((width, height, area, "too small"))
                continue

            # Image passed size filter (no coverage filter - all sufficiently large images are described)
            large_images.append((item, width, height))

        # Log detailed statistics
        logger.info(
            f"📊 Image Analysis: {len(large_images)} to describe, {len(skipped_images)} skipped"
        )
        if skipped_images:
            logger.info("   Skipped breakdown:")
            for width, height, area, reason in skipped_images[:5]:  # Show first 5
                logger.info(f"   - {width:.0f}x{height:.0f}px (area: {area:.0f}) - {reason}")
            if len(skipped_images) > 5:
                logger.info(f"   ... and {len(skipped_images) - 5} more")

        return large_images
