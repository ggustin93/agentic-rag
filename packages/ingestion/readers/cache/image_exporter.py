"""Image exporter for cache system.

Exports images from Docling documents to WebP format with metadata.
Supports parallel export and resizing.
"""

import asyncio
import logging
from pathlib import Path
from typing import Any, List, Optional

from PIL import Image

from packages.ingestion.readers.cache.models import (
    ImageDimensions,
    ImageInfo,
    ImageManifest,
    ImageProcessed,
)

logger = logging.getLogger(__name__)


class ImageExporter:
    """Exports images from Docling documents to WebP format."""

    def __init__(
        self,
        format: str = "webp",
        quality: int = 100,
        max_dimension: Optional[int] = 2048,
        min_dimension: int = 150,
        lossless: bool = False,
    ):
        """Initialize image exporter.

        Args:
            format: Output format (webp, png, jpeg)
            quality: Quality for lossy formats (1-100) - default 100 for maximum quality
            max_dimension: Max width/height (None for no limit)
            min_dimension: Min width/height - images smaller than this are skipped
            lossless: Use lossless compression for WebP (best quality, larger files)
        """
        self.format = format.lower()
        self.quality = quality
        self.max_dimension = max_dimension
        self.min_dimension = min_dimension
        self.lossless = lossless

        # Validate format
        if self.format not in ("webp", "png", "jpeg", "jpg"):
            raise ValueError(f"Unsupported format: {format}")

        mode = "lossless" if lossless else f"Q{quality}"
        logger.info(
            f"ImageExporter: {format} @ {mode}, max={max_dimension}px, min={min_dimension}px"
        )

    async def export_all_images(
        self,
        docling_doc: Any,
        output_dir: Path,
    ) -> ImageManifest:
        """Export all images from document.

        Args:
            docling_doc: DoclingDocument with images
            output_dir: Directory to save images

        Returns:
            ImageManifest with all exported images
        """
        from docling_core.types.doc.document import PictureItem

        output_dir.mkdir(parents=True, exist_ok=True)
        images_info: List[ImageInfo] = []
        image_id = 0

        if not hasattr(docling_doc, "iterate_items"):
            return ImageManifest(format=self.format, quality=self.quality, images=[])

        # Collect all images first (filtering out too small ones)
        images_to_export = []
        skipped_small = 0
        for item, _level in docling_doc.iterate_items():
            if not isinstance(item, PictureItem):
                continue

            # Get dimensions
            dimensions = self._get_image_dimensions(item)
            if dimensions is None:
                continue

            # Filter: skip images where either dimension < min_dimension
            if dimensions.width < self.min_dimension or dimensions.height < self.min_dimension:
                skipped_small += 1
                logger.debug(
                    f"Skipping small image: {dimensions.width}x{dimensions.height}px (< {self.min_dimension}px)"
                )
                continue

            image_id += 1
            page_num = self._get_page_number(item)

            images_to_export.append((image_id, item, dimensions, page_num))

        if skipped_small > 0:
            logger.info(f"Skipped {skipped_small} images smaller than {self.min_dimension}px")

        # Export images in parallel
        tasks = [
            self._export_single_image(img_id, item, dims, page, output_dir)
            for img_id, item, dims, page in images_to_export
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results
        for result in results:
            if isinstance(result, Exception):
                logger.warning(f"Image export failed: {result}")
                continue
            if isinstance(result, ImageInfo):
                images_info.append(result)

        # Save manifest
        manifest = ImageManifest(
            format=self.format,
            quality=self.quality,
            images=images_info,
        )

        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

        logger.info(f"Exported {len(images_info)} images to {output_dir}")

        return manifest

    async def _export_single_image(
        self,
        image_id: int,
        item: Any,
        dimensions: ImageDimensions,
        page_num: int,
        output_dir: Path,
    ) -> Optional[ImageInfo]:
        """Export a single image.

        Args:
            image_id: Sequential ID for filename
            item: PictureItem from Docling
            dimensions: Image dimensions
            page_num: Page number
            output_dir: Output directory

        Returns:
            ImageInfo if successful
        """
        try:
            # Get PIL image
            pil_image = self._get_pil_image(item)
            if pil_image is None:
                return None

            # Resize if needed
            pil_image = self._resize_if_needed(pil_image)

            # Generate filename
            filename = (
                f"{image_id:03d}_p{page_num}_{dimensions.width}x{dimensions.height}.{self.format}"
            )
            output_path = output_dir / filename

            # Save with quality setting
            save_kwargs = {}
            if self.format in ("webp", "jpeg", "jpg"):
                if self.format == "webp" and self.lossless:
                    # Lossless WebP for maximum quality
                    save_kwargs["lossless"] = True
                    save_kwargs["quality"] = 100
                else:
                    save_kwargs["quality"] = self.quality
                    save_kwargs["method"] = 6  # Best compression for WebP

            # Handle different modes
            if pil_image.mode in ("RGBA", "P") and self.format in ("jpeg", "jpg"):
                pil_image = pil_image.convert("RGB")

            pil_image.save(output_path, **save_kwargs)

            # Check if image was described
            was_described = self._was_described(item)
            filter_reason = None

            if not was_described:
                # Determine why it wasn't described
                area = dimensions.area
                min_area = 150000  # From image_settings

                if area < min_area:
                    filter_reason = f"too small ({area:.0f} < {min_area})"
                else:
                    filter_reason = "pending description"  # Will be described during processing

            return ImageInfo(
                id=str(image_id),
                filename=filename,
                page=page_num,
                dimensions=dimensions,
                processed=ImageProcessed(
                    described=was_described,
                    filter_reason=filter_reason if not was_described else None,
                ),
            )

        except Exception as e:
            logger.warning(f"Failed to export image {image_id}: {e}")
            return None

    def _get_pil_image(self, item: Any) -> Optional[Image.Image]:
        """Extract PIL image from Docling PictureItem."""
        if not hasattr(item, "image") or item.image is None:
            return None

        # Try to get PIL image directly
        if hasattr(item.image, "pil_image") and item.image.pil_image:
            return item.image.pil_image

        # Try to load from URI
        if hasattr(item.image, "uri") and item.image.uri:
            import base64
            from io import BytesIO

            uri = item.image.uri
            if uri.startswith("data:image"):
                try:
                    header, data = uri.split(",", 1)
                    image_bytes = base64.b64decode(data)
                    return Image.open(BytesIO(image_bytes))
                except Exception:
                    pass

        return None

    def _get_image_dimensions(self, item: Any) -> Optional[ImageDimensions]:
        """Extract dimensions from PictureItem."""
        width, height = None, None

        # Try image.size
        if hasattr(item, "image") and item.image:
            if hasattr(item.image, "size") and item.image.size:
                width = item.image.size.width
                height = item.image.size.height

        # Fallback to bbox
        if width is None or height is None:
            prov = item.prov[0] if item.prov else None
            if prov and hasattr(prov, "bbox") and prov.bbox:
                width = abs(prov.bbox.r - prov.bbox.l)
                height = abs(prov.bbox.b - prov.bbox.t)

        if width and height:
            return ImageDimensions(width=int(width), height=int(height))

        return None

    def _get_page_number(self, item: Any) -> int:
        """Extract page number from PictureItem."""
        if item.prov and item.prov[0]:
            page_no = getattr(item.prov[0], "page_no", None)
            if page_no:
                return page_no
        return 1

    def _resize_if_needed(self, image: Image.Image) -> Image.Image:
        """Resize image if max_dimension exceeded."""
        if not self.max_dimension:
            return image

        width, height = image.size
        max_dim = max(width, height)

        if max_dim <= self.max_dimension:
            return image

        # Calculate new size maintaining aspect ratio
        scale = self.max_dimension / max_dim
        new_width = int(width * scale)
        new_height = int(height * scale)

        # Use LANCZOS for best quality
        resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        logger.debug(f"Resized image: {width}x{height} -> {new_width}x{new_height}")

        return resized

    def _was_described(self, item: Any) -> bool:
        """Check if image was described by Vision API."""
        # Check for description annotations
        if hasattr(item, "annotations"):
            for annotation in item.annotations:
                if hasattr(annotation, "text") and annotation.text:
                    return True
        return False
