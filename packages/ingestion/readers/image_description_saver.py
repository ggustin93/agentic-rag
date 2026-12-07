"""Helper to persist image descriptions and combined content markdown."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional


@dataclass
class ImageDescriptionRecord:
    image_id: str
    index: int
    width: Optional[float]
    height: Optional[float]
    backend: Optional[str]
    caption: Optional[str]
    description: Optional[str]


@dataclass
class ImageDescriptionSaveResult:
    output_dir: Path
    doc_json: Path
    images_dir: Path
    content_md: Path
    images_descriptions_json: Path
    run_json: Path
    total_images: int
    described_images: int
    run_id: str
    doc_slug: str


class ImageDescriptionSaver:
    """Persist per-image descriptions + combined markdown + Docling JSON artifacts.

    Can operate in two modes:
    1. Legacy mode: output_dir + timestamped runs (creates docs/{slug}/run_{timestamp}/)
    2. Cache mode: cache_dir passed to save() (writes directly to cache directory)
    """

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir

    def save(
        self,
        doc: Any,
        *,
        source_path: Optional[str] = None,
        source_relpath: Optional[str] = None,
        backend: Optional[str] = None,
        run_metadata: Optional[dict[str, Any]] = None,
        base_markdown: Optional[str] = None,
        include_annotations: bool = False,
        timestamped: bool = True,
        cache_dir: Optional[Path] = None,
    ) -> ImageDescriptionSaveResult:
        """Save image descriptions and build content.md.

        Args:
            doc: DoclingDocument (required, cannot be None)
            base_markdown: Optional baseline markdown. If None, export from doc.
            include_annotations: If True, uses export_to_markdown(include_annotations=True)
            timestamped: If True, appends run_YYYYMMDD_HHMMSS to output dir (legacy mode)
            cache_dir: If provided, write directly to this directory (cache mode)

        Raises:
            ValueError: If doc is None
        """
        if doc is None:
            raise ValueError("doc cannot be None")

        doc_slug = self._slugify_source(source_relpath or source_path)

        # Cache mode: write directly to cache_dir
        if cache_dir is not None:
            run_dir = Path(cache_dir)
            run_id = "cache"
        else:
            # Legacy mode: create timestamped run directory
            if self.output_dir is None:
                raise ValueError("output_dir required when cache_dir not provided")
            run_id = self._make_run_id(timestamped=timestamped)
            run_dir = self._get_run_dir(doc_slug=doc_slug, run_id=run_id)

        images_dir = run_dir / "images"
        self._ensure_dir(run_dir)
        self._ensure_dir(images_dir)

        doc_json = self._save_doc_json(doc, run_dir, images_dir)
        markdown = self._resolve_markdown(doc, base_markdown, include_annotations)

        records = self._build_records(doc)

        content_md = self._save_combined_markdown(markdown, records, run_dir)
        images_descriptions_json = self._save_manifest(
            records,
            run_dir,
            content_md,
            doc_json,
            images_dir,
            source_path=source_path,
            source_relpath=source_relpath,
            backend=backend,
            run_id=run_id,
            doc_slug=doc_slug,
        )
        run_json = self._save_run_json(
            run_dir,
            source_path=source_path,
            source_relpath=source_relpath,
            backend=backend,
            run_id=run_id,
            doc_slug=doc_slug,
            total_images=len(records),
            described_images=sum(1 for r in records if r.description),
            run_metadata=run_metadata,
        )

        return ImageDescriptionSaveResult(
            output_dir=run_dir,
            doc_json=doc_json,
            images_dir=images_dir,
            content_md=content_md,
            images_descriptions_json=images_descriptions_json,
            run_json=run_json,
            total_images=len(records),
            described_images=sum(1 for r in records if r.description),
            run_id=run_id,
            doc_slug=doc_slug,
        )

    def _get_run_dir(self, *, doc_slug: str, run_id: str) -> Path:
        if self.output_dir is None:
            raise ValueError("output_dir not set")
        return self.output_dir / doc_slug / run_id

    @staticmethod
    def _make_run_id(*, timestamped: bool) -> str:
        short_id = uuid.uuid4().hex[:6]
        if not timestamped:
            return f"run_{short_id}"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"run_{stamp}_{short_id}"

    @staticmethod
    def _slugify_source(source: Optional[str]) -> str:
        if not source:
            return "unknown"
        name = Path(source).stem
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()
        return slug or "unknown"

    @staticmethod
    def _ensure_dir(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _save_doc_json(doc: Any, output_dir: Path, images_dir: Path) -> Path:
        from docling_core.types.doc.base import ImageRefMode

        output_path = output_dir / "doc.json"
        doc.save_as_json(
            filename=str(output_path),
            artifacts_dir=images_dir,
            image_mode=ImageRefMode.REFERENCED,
            indent=2,
        )
        return output_path

    @staticmethod
    def _resolve_markdown(doc: Any, base_markdown: Optional[str], include_annotations: bool) -> str:
        if base_markdown is not None:
            return base_markdown
        if include_annotations:
            try:
                return doc.export_to_markdown(include_annotations=True)
            except Exception:
                return doc.export_to_markdown()
        return doc.export_to_markdown()

    def _build_records(self, doc: Any) -> list[ImageDescriptionRecord]:
        records: list[ImageDescriptionRecord] = []
        if not hasattr(doc, "pictures") or not doc.pictures:
            return records

        for idx, picture in enumerate(doc.pictures, start=1):
            width, height = self._get_picture_dimensions(picture)
            description, backend = self._get_picture_description(picture)
            caption = None
            if hasattr(picture, "caption_text"):
                try:
                    caption = picture.caption_text(doc=doc)
                except Exception:
                    caption = None
            records.append(
                ImageDescriptionRecord(
                    image_id=getattr(picture, "self_ref", f"image_{idx}"),
                    index=idx,
                    width=width,
                    height=height,
                    backend=backend,
                    caption=caption,
                    description=description,
                )
            )
        return records

    @staticmethod
    def _get_picture_dimensions(picture: Any) -> tuple[Optional[float], Optional[float]]:
        if hasattr(picture, "image") and picture.image is not None:
            if hasattr(picture.image, "size") and picture.image.size:
                return (picture.image.size.width, picture.image.size.height)
        if hasattr(picture, "prov") and picture.prov:
            prov = picture.prov[0]
            if hasattr(prov, "bbox") and prov.bbox:
                return (abs(prov.bbox.r - prov.bbox.l), abs(prov.bbox.b - prov.bbox.t))
        return (None, None)

    @staticmethod
    def _get_picture_description(picture: Any) -> tuple[Optional[str], Optional[str]]:
        if hasattr(picture, "meta") and picture.meta is not None:
            if hasattr(picture.meta, "description") and picture.meta.description is not None:
                return picture.meta.description.text, picture.meta.description.created_by
        if hasattr(picture, "annotations") and picture.annotations:
            for ann in picture.annotations:
                if hasattr(ann, "text") and ann.text:
                    provenance = getattr(ann, "provenance", None)
                    return ann.text, provenance
        return None, None

    @staticmethod
    def _save_combined_markdown(
        base_markdown: str,
        records: Iterable[ImageDescriptionRecord],
        output_dir: Path,
    ) -> Path:
        """Save the markdown content with enhanced image markers.

        Post-processes the markdown to:
        1. Mark images with descriptions: <!-- image --> → <!-- image: described -->
        2. Put descriptions in italics for visual distinction

        Note: Descriptions are already embedded in base_markdown by Docling's
        export_to_markdown(include_annotations=True).
        """
        # Build list of descriptions to match with image markers
        records_list = list(records)
        described_indices = {r.index for r in records_list if r.description}

        # Post-process: enhance image markers and format descriptions
        processed = ImageDescriptionSaver._enhance_image_markers(base_markdown, described_indices)

        content_md = output_dir / "content.md"
        content_md.write_text(processed, encoding="utf-8")
        return content_md

    @staticmethod
    def _enhance_image_markers(markdown: str, described_indices: set[int]) -> str:
        """Enhance <!-- image --> markers based on whether they have descriptions.

        In Docling's export, the description appears BEFORE the <!-- image --> marker.
        We wrap the description in:
        - Start: <!-- image: described -->
        - End: <!-- /image: described -->

        The original <!-- image --> marker is removed (replaced by our tags).
        """
        lines = markdown.split("\n")
        result_lines: list[str] = []
        image_counter = 0

        i = 0
        while i < len(lines):
            line = lines[i]

            if "<!-- image -->" in line:
                image_counter += 1

                if image_counter in described_indices:
                    # Find description text BEFORE this marker
                    # Look back for description start (numbered list starting with "1. **")
                    desc_start_idx = None
                    for j in range(len(result_lines) - 1, -1, -1):
                        check_line = result_lines[j]
                        # Description starts with "1. **Type de visuel" or similar
                        if check_line.strip().startswith("1. **"):
                            desc_start_idx = j
                            break
                        # Stop searching if we hit a heading or another image marker
                        if check_line.startswith("##") or "<!-- image" in check_line:
                            break

                    if desc_start_idx is not None:
                        # Extract description lines
                        desc_lines = result_lines[desc_start_idx:]
                        # Remove them from result
                        result_lines = result_lines[:desc_start_idx]

                        # Add start tag, description, and end tag
                        # The original <!-- image --> is NOT kept (replaced by our tags)
                        result_lines.append("<!-- image: described -->")
                        result_lines.extend(desc_lines)
                        result_lines.append("<!-- /image: described -->")
                    else:
                        # No description block found before marker, but image is in described set
                        # This means description might be missing - keep marker as-is but mark it
                        result_lines.append("<!-- image: described (no description found) -->")
                else:
                    # Not described, keep original marker
                    result_lines.append(line)
            else:
                result_lines.append(line)
            i += 1

        return "\n".join(result_lines)

    @staticmethod
    def _save_manifest(
        records: list[ImageDescriptionRecord],
        output_dir: Path,
        content_md: Path,
        doc_json: Path,
        images_dir: Path,
        *,
        source_path: Optional[str],
        source_relpath: Optional[str],
        backend: Optional[str],
        run_id: str,
        doc_slug: str,
    ) -> Path:
        manifest = {
            "document": {
                "source_path": source_path,
                "source_relpath": source_relpath,
                "doc_slug": doc_slug,
                "run_id": run_id,
                "backend": backend,
            },
            "output_dir": str(output_dir),
            "doc_json": str(doc_json),
            "images_dir": str(images_dir),
            "content_md": str(content_md),
            "run_json": str(output_dir / "run.json"),
            "images_total": len(records),
            "images_described": sum(1 for r in records if r.description),
            "images": [asdict(r) for r in records],
        }
        manifest_path = output_dir / "images_descriptions.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        return manifest_path

    @staticmethod
    def _save_run_json(
        output_dir: Path,
        *,
        source_path: Optional[str],
        source_relpath: Optional[str],
        backend: Optional[str],
        run_id: str,
        doc_slug: str,
        total_images: int,
        described_images: int,
        run_metadata: Optional[dict[str, Any]],
    ) -> Path:
        run_info = {
            "run_id": run_id,
            "doc_slug": doc_slug,
            "backend": backend,
            "source_path": source_path,
            "source_relpath": source_relpath,
            "images_total": total_images,
            "images_described": described_images,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if run_metadata:
            run_info.update(run_metadata)
        run_path = output_dir / "run.json"
        run_path.write_text(json.dumps(run_info, indent=2, ensure_ascii=False))
        return run_path
