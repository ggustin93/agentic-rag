"""
Unit tests for ImageDescriptionSaver class.

Tests cover directory structure creation, file outputs, record building,
edge cases, and error handling.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from packages.ingestion.readers.image_description_saver import (
    ImageDescriptionRecord,
    ImageDescriptionSaver,
    ImageDescriptionSaveResult,
)

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def temp_output_dir(tmp_path: Path) -> Path:
    """Create a temporary output directory for testing."""
    output_dir = tmp_path / "image_descriptions"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


@pytest.fixture
def saver(temp_output_dir: Path) -> ImageDescriptionSaver:
    """Create ImageDescriptionSaver instance for testing."""
    return ImageDescriptionSaver(output_dir=temp_output_dir)


@pytest.fixture
def mock_picture_with_description():
    """Create a mock picture item with description in meta."""
    picture = MagicMock()
    picture.self_ref = "#/pictures/0"
    picture.image = MagicMock()
    picture.image.size = MagicMock()
    picture.image.size.width = 800
    picture.image.size.height = 600
    picture.meta = MagicMock()
    picture.meta.description = MagicMock()
    picture.meta.description.text = "A detailed image description"
    picture.meta.description.created_by = "openai_vision"
    picture.caption_text = MagicMock(return_value="Figure 1: Test caption")
    picture.prov = []
    picture.annotations = []
    return picture


@pytest.fixture
def mock_picture_without_description():
    """Create a mock picture item without description."""
    picture = MagicMock()
    picture.self_ref = "#/pictures/1"
    picture.image = MagicMock()
    picture.image.size = MagicMock()
    picture.image.size.width = 400
    picture.image.size.height = 300
    picture.meta = None
    picture.caption_text = MagicMock(return_value=None)
    picture.prov = []
    picture.annotations = []
    return picture


@pytest.fixture
def mock_picture_with_annotation():
    """Create a mock picture item with description in annotations."""
    picture = MagicMock()
    picture.self_ref = "#/pictures/2"
    picture.image = MagicMock()
    picture.image.size = MagicMock()
    picture.image.size.width = 500
    picture.image.size.height = 400
    picture.meta = None

    annotation = MagicMock()
    annotation.text = "Description from annotation"
    annotation.provenance = "annotation_backend"
    picture.annotations = [annotation]
    picture.caption_text = MagicMock(return_value="Caption from annotation")
    picture.prov = []
    return picture


@pytest.fixture
def mock_docling_doc(mock_picture_with_description, mock_picture_without_description):
    """Create a mock DoclingDocument with pictures."""
    doc = MagicMock()
    doc.pictures = [mock_picture_with_description, mock_picture_without_description]
    doc.export_to_markdown = MagicMock(return_value="# Test Document\n\nContent here.")

    def mock_save_as_json(filename, **kwargs):
        """Mock save_as_json that creates the file."""
        Path(filename).write_text('{"mock": true}')

    doc.save_as_json = MagicMock(side_effect=mock_save_as_json)
    return doc


@pytest.fixture
def mock_empty_doc():
    """Create a mock DoclingDocument with no pictures."""
    doc = MagicMock()
    doc.pictures = []
    doc.export_to_markdown = MagicMock(return_value="# Empty Document")

    def mock_save_as_json(filename, **kwargs):
        """Mock save_as_json that creates the file."""
        Path(filename).write_text('{"mock": true}')

    doc.save_as_json = MagicMock(side_effect=mock_save_as_json)
    return doc


# ============================================================================
# Core Functionality Tests
# ============================================================================


@pytest.mark.unit
class TestImageDescriptionSaverCore:
    """Core functionality tests for ImageDescriptionSaver."""

    def test_save_creates_directory_structure(self, saver, mock_docling_doc, temp_output_dir):
        """Test that save creates the expected directory structure."""
        result = saver.save(
            mock_docling_doc,
            source_path="/path/to/document.pdf",
            timestamped=False,
        )

        assert result.output_dir.exists()
        assert result.images_dir.exists()

    def test_save_creates_all_output_files(self, saver, mock_docling_doc):
        """Test that save creates all expected output files."""
        result = saver.save(
            mock_docling_doc,
            source_path="/path/to/document.pdf",
            timestamped=False,
        )

        assert result.doc_json.exists()
        assert result.content_md.exists()
        assert result.images_descriptions_json.exists()
        assert result.run_json.exists()

    def test_save_with_no_images(self, saver, mock_empty_doc):
        """Test that save handles documents with no images."""
        result = saver.save(
            mock_empty_doc,
            source_path="/path/to/empty.pdf",
            timestamped=False,
        )

        assert result.total_images == 0
        assert result.described_images == 0
        assert result.content_md.exists()

    def test_save_with_images_no_descriptions(self, saver, mock_picture_without_description):
        """Test saving document with images but no descriptions."""
        doc = MagicMock()
        doc.pictures = [mock_picture_without_description]
        doc.export_to_markdown = MagicMock(return_value="# Doc")
        doc.save_as_json = MagicMock()

        result = saver.save(doc, source_path="/path/to/doc.pdf", timestamped=False)

        assert result.total_images == 1
        assert result.described_images == 0

    def test_save_raises_on_none_doc(self, saver):
        """Test that save raises ValueError when doc is None."""
        with pytest.raises(ValueError, match="doc cannot be None"):
            saver.save(None, source_path="/path/to/doc.pdf")

    def test_save_returns_correct_counts(self, saver, mock_docling_doc):
        """Test that save returns correct image counts."""
        result = saver.save(
            mock_docling_doc,
            source_path="/path/to/document.pdf",
            timestamped=False,
        )

        assert result.total_images == 2
        assert result.described_images == 1  # Only one has description


# ============================================================================
# Record Building Tests
# ============================================================================


@pytest.mark.unit
class TestRecordBuilding:
    """Tests for building ImageDescriptionRecord objects."""

    def test_build_records_from_pictures(self, saver, mock_docling_doc):
        """Test building records from document pictures."""
        records = saver._build_records(mock_docling_doc)

        assert len(records) == 2
        assert records[0].index == 1
        assert records[1].index == 2

    def test_build_records_empty_document(self, saver, mock_empty_doc):
        """Test building records from empty document."""
        records = saver._build_records(mock_empty_doc)

        assert len(records) == 0

    def test_build_records_no_pictures_attribute(self, saver):
        """Test building records when doc has no pictures attribute."""
        doc = MagicMock(spec=[])  # No attributes
        records = saver._build_records(doc)

        assert len(records) == 0

    def test_get_picture_dimensions_from_image_size(self, saver, mock_picture_with_description):
        """Test extracting dimensions from image.size attribute."""
        width, height = saver._get_picture_dimensions(mock_picture_with_description)

        assert width == 800
        assert height == 600

    def test_get_picture_dimensions_from_bbox(self, saver):
        """Test extracting dimensions from provenance bbox."""
        picture = MagicMock()
        picture.image = None
        picture.prov = [MagicMock()]
        picture.prov[0].bbox = MagicMock()
        picture.prov[0].bbox.l = 100
        picture.prov[0].bbox.t = 50
        picture.prov[0].bbox.r = 500
        picture.prov[0].bbox.b = 350

        width, height = saver._get_picture_dimensions(picture)

        assert width == 400  # abs(500 - 100)
        assert height == 300  # abs(350 - 50)

    def test_get_picture_dimensions_none_when_unavailable(self, saver):
        """Test dimensions return None when unavailable."""
        picture = MagicMock()
        picture.image = None
        picture.prov = []

        width, height = saver._get_picture_dimensions(picture)

        assert width is None
        assert height is None

    def test_get_picture_description_from_meta(self, saver, mock_picture_with_description):
        """Test extracting description from meta attribute."""
        desc, backend = saver._get_picture_description(mock_picture_with_description)

        assert desc == "A detailed image description"
        assert backend == "openai_vision"

    def test_get_picture_description_from_annotations(self, saver, mock_picture_with_annotation):
        """Test extracting description from annotations."""
        desc, backend = saver._get_picture_description(mock_picture_with_annotation)

        assert desc == "Description from annotation"
        assert backend == "annotation_backend"

    def test_get_picture_description_none_when_unavailable(
        self, saver, mock_picture_without_description
    ):
        """Test description returns None when unavailable."""
        desc, backend = saver._get_picture_description(mock_picture_without_description)

        assert desc is None
        assert backend is None


# ============================================================================
# File Output Tests
# ============================================================================


@pytest.mark.unit
class TestFileOutputs:
    """Tests for file output formats and content."""

    def test_save_combined_markdown_enhances_described_images(self, saver, temp_output_dir):
        """Test that combined markdown marks described images."""
        records = [
            ImageDescriptionRecord(
                image_id="#/pictures/0",
                index=1,
                width=800,
                height=600,
                backend="openai_vision",
                caption="Caption 1",
                description="Description 1",
            ),
            ImageDescriptionRecord(
                image_id="#/pictures/1",
                index=2,
                width=400,
                height=300,
                backend=None,
                caption=None,
                description=None,  # No description
            ),
        ]

        base_md = "Text before\n\n<!-- image -->\n\nMiddle text\n\n<!-- image -->\n\nEnd"
        content_md = saver._save_combined_markdown(
            base_md,
            records,
            temp_output_dir,
        )

        assert content_md.exists()
        content = content_md.read_text()
        # First image is in described_indices but has no description block in markdown
        # so it gets a special marker indicating no description was found
        assert "<!-- image: described (no description found) -->" in content
        # Second image (no description) should remain unchanged
        assert content.count("<!-- image -->") == 1
        assert content.count("<!-- image: described (no description found) -->") == 1

    def test_enhance_image_markers(self, saver):
        """Test _enhance_image_markers method with start/end tags.

        In Docling format, description appears BEFORE the <!-- image --> marker.
        """
        # Simulate Docling format: description before marker
        markdown = """Some text

1. **Type de visuel**: Description de l'image 1

Détails supplémentaires.

<!-- image -->

Other text

<!-- image -->

1. **Type de visuel**: Description de l'image 3

Plus de détails.

<!-- image -->"""
        described_indices = {1, 3}  # First and third images have descriptions

        result = saver._enhance_image_markers(markdown, described_indices)

        # First and third should have start tags
        assert result.count("<!-- image: described -->") == 2
        # First and third should have end tags
        assert result.count("<!-- /image: described -->") == 2
        # Second should remain unchanged
        assert result.count("<!-- image -->") == 1
        # Description text should be between tags
        assert "Description de l'image 1" in result
        assert "Description de l'image 3" in result

    def test_save_manifest_schema(self, saver, temp_output_dir):
        """Test that manifest JSON has correct schema."""
        records = [
            ImageDescriptionRecord(
                image_id="#/pictures/0",
                index=1,
                width=800,
                height=600,
                backend="openai_vision",
                caption="Caption 1",
                description="Description 1",
            ),
        ]
        content_md = temp_output_dir / "content.md"
        content_md.write_text("# Test")
        doc_json = temp_output_dir / "doc.json"
        doc_json.write_text("{}")
        images_dir = temp_output_dir / "images"
        images_dir.mkdir(exist_ok=True)

        manifest_path = saver._save_manifest(
            records,
            temp_output_dir,
            content_md,
            doc_json,
            images_dir,
            source_path="/path/to/doc.pdf",
            source_relpath="docs/doc.pdf",
            backend="openai_vision",
            run_id="run_test_123",
            doc_slug="doc",
        )

        assert manifest_path.exists()
        data = json.loads(manifest_path.read_text())
        assert "document" in data
        assert data["document"]["source_path"] == "/path/to/doc.pdf"
        assert data["document"]["source_relpath"] == "docs/doc.pdf"
        assert data["document"]["doc_slug"] == "doc"
        assert data["document"]["run_id"] == "run_test_123"
        assert data["document"]["backend"] == "openai_vision"
        assert data["images_total"] == 1
        assert data["images_described"] == 1
        assert len(data["images"]) == 1

    def test_save_run_json_schema(self, saver, temp_output_dir):
        """Test that run.json has correct schema."""
        run_path = saver._save_run_json(
            temp_output_dir,
            source_path="/path/to/doc.pdf",
            source_relpath="docs/doc.pdf",
            backend="openai_vision",
            run_id="run_test_123",
            doc_slug="doc",
            total_images=5,
            described_images=3,
            run_metadata={"custom_key": "custom_value"},
        )

        assert run_path.exists()
        data = json.loads(run_path.read_text())
        assert data["run_id"] == "run_test_123"
        assert data["doc_slug"] == "doc"
        assert data["backend"] == "openai_vision"
        assert data["source_path"] == "/path/to/doc.pdf"
        assert data["source_relpath"] == "docs/doc.pdf"
        assert data["images_total"] == 5
        assert data["images_described"] == 3
        assert "created_at" in data
        assert data["custom_key"] == "custom_value"


# ============================================================================
# Edge Cases Tests
# ============================================================================


@pytest.mark.unit
class TestEdgeCases:
    """Tests for edge cases and special inputs."""

    def test_slugify_source_special_characters(self, saver):
        """Test slugify handles special characters."""
        assert saver._slugify_source("/path/to/My Document (v1.2).pdf") == "my-document-v1-2"
        assert saver._slugify_source("test@file#name!.pdf") == "test-file-name"
        assert saver._slugify_source("spaced  file  name.pdf") == "spaced-file-name"

    def test_slugify_source_empty_string(self, saver):
        """Test slugify handles empty string."""
        assert saver._slugify_source("") == "unknown"
        assert saver._slugify_source(None) == "unknown"

    def test_slugify_source_unicode(self, saver):
        """Test slugify handles unicode characters."""
        # French characters
        assert saver._slugify_source("résumé.pdf") == "r-sum"
        # Numbers and letters only
        assert saver._slugify_source("document123.pdf") == "document123"

    def test_make_run_id_timestamped(self, saver):
        """Test that timestamped run_id has correct format."""
        run_id = saver._make_run_id(timestamped=True)

        assert run_id.startswith("run_")
        # Format: run_YYYYMMDD_HHMMSS_XXXXXX
        parts = run_id.split("_")
        assert len(parts) == 4
        assert len(parts[1]) == 8  # YYYYMMDD
        assert len(parts[2]) == 6  # HHMMSS
        assert len(parts[3]) == 6  # hex suffix

    def test_make_run_id_not_timestamped(self, saver):
        """Test that non-timestamped run_id has correct format."""
        run_id = saver._make_run_id(timestamped=False)

        assert run_id.startswith("run_")
        # Format: run_XXXXXX
        parts = run_id.split("_")
        assert len(parts) == 2
        assert len(parts[1]) == 6  # hex suffix

    def test_caption_text_exception_handled(self, saver):
        """Test that caption_text exceptions are handled gracefully."""
        picture = MagicMock()
        picture.self_ref = "#/pictures/0"
        picture.image = MagicMock()
        picture.image.size = MagicMock()
        picture.image.size.width = 100
        picture.image.size.height = 100
        picture.meta = None
        picture.annotations = []
        picture.prov = []
        picture.caption_text = MagicMock(side_effect=Exception("Caption error"))

        doc = MagicMock()
        doc.pictures = [picture]

        records = saver._build_records(doc)

        assert len(records) == 1
        assert records[0].caption is None  # Exception handled

    def test_resolve_markdown_with_base_markdown(self, saver):
        """Test that base_markdown is used when provided."""
        doc = MagicMock()
        result = saver._resolve_markdown(doc, "# Custom Markdown", False)

        assert result == "# Custom Markdown"
        doc.export_to_markdown.assert_not_called()

    def test_resolve_markdown_with_annotations(self, saver):
        """Test markdown export with annotations enabled."""
        doc = MagicMock()
        doc.export_to_markdown = MagicMock(return_value="# With Annotations")

        result = saver._resolve_markdown(doc, None, True)

        assert result == "# With Annotations"
        doc.export_to_markdown.assert_called_once_with(include_annotations=True)

    def test_resolve_markdown_annotations_fallback(self, saver):
        """Test markdown export falls back when annotations fail."""
        doc = MagicMock()
        doc.export_to_markdown = MagicMock(
            side_effect=[Exception("Annotations not supported"), "# Fallback"]
        )

        result = saver._resolve_markdown(doc, None, True)

        assert result == "# Fallback"
        assert doc.export_to_markdown.call_count == 2


# ============================================================================
# Dataclass Tests
# ============================================================================


@pytest.mark.unit
class TestDataclasses:
    """Tests for dataclass definitions."""

    def test_image_description_record_fields(self):
        """Test ImageDescriptionRecord has all expected fields."""
        record = ImageDescriptionRecord(
            image_id="test_id",
            index=1,
            width=800.0,
            height=600.0,
            backend="openai",
            caption="Test caption",
            description="Test description",
        )

        assert record.image_id == "test_id"
        assert record.index == 1
        assert record.width == 800.0
        assert record.height == 600.0
        assert record.backend == "openai"
        assert record.caption == "Test caption"
        assert record.description == "Test description"

    def test_image_description_record_optional_fields(self):
        """Test ImageDescriptionRecord with optional fields as None."""
        record = ImageDescriptionRecord(
            image_id="test_id",
            index=1,
            width=None,
            height=None,
            backend=None,
            caption=None,
            description=None,
        )

        assert record.width is None
        assert record.height is None
        assert record.backend is None
        assert record.caption is None
        assert record.description is None

    def test_image_description_save_result_fields(self, temp_output_dir):
        """Test ImageDescriptionSaveResult has all expected fields."""
        result = ImageDescriptionSaveResult(
            output_dir=temp_output_dir,
            doc_json=temp_output_dir / "doc.json",
            images_dir=temp_output_dir / "images",
            content_md=temp_output_dir / "content.md",
            images_descriptions_json=temp_output_dir / "images_descriptions.json",
            run_json=temp_output_dir / "run.json",
            total_images=5,
            described_images=3,
            run_id="run_test",
            doc_slug="test-doc",
        )

        assert result.output_dir == temp_output_dir
        assert result.total_images == 5
        assert result.described_images == 3
        assert result.run_id == "run_test"
        assert result.doc_slug == "test-doc"


# ============================================================================
# Integration-Like Tests (still unit, but more comprehensive)
# ============================================================================


@pytest.mark.unit
class TestFullWorkflow:
    """Tests that verify the full save workflow."""

    def test_save_full_workflow_with_descriptions(self, saver, mock_docling_doc):
        """Test complete save workflow with image descriptions."""
        result = saver.save(
            mock_docling_doc,
            source_path="/path/to/document.pdf",
            source_relpath="docs/document.pdf",
            backend="openai_vision",
            run_metadata={"version": "1.0"},
            timestamped=False,
        )

        # Verify directory structure
        assert result.output_dir.exists()
        assert result.images_dir.exists()

        # Verify files created
        assert result.doc_json.exists()
        assert result.content_md.exists()
        assert result.images_descriptions_json.exists()
        assert result.run_json.exists()

        # Verify counts
        assert result.total_images == 2
        assert result.described_images == 1  # Only first mock has description

        # Verify run.json contains metadata
        run_data = json.loads(result.run_json.read_text())
        assert run_data["version"] == "1.0"
        assert run_data["backend"] == "openai_vision"

    def test_save_with_custom_base_markdown(self, saver, mock_docling_doc):
        """Test save with custom base markdown."""
        custom_md = "# Custom Base\n\nThis is custom content."

        result = saver.save(
            mock_docling_doc,
            source_path="/path/to/doc.pdf",
            base_markdown=custom_md,
            timestamped=False,
        )

        content = result.content_md.read_text()
        assert "# Custom Base" in content
        assert "This is custom content." in content
        mock_docling_doc.export_to_markdown.assert_not_called()


# ============================================================================
# Cache Mode Tests
# ============================================================================


@pytest.mark.unit
class TestImageDescriptionSaverCacheMode:
    """Tests for cache_dir mode (unified cache/export)."""

    def test_save_with_cache_dir_writes_directly(self, tmp_path, mock_docling_doc):
        """Test that cache_dir mode writes directly to provided directory."""
        cache_dir = tmp_path / "cache" / "doc_slug--abc123"
        cache_dir.mkdir(parents=True, exist_ok=True)

        saver = ImageDescriptionSaver()  # No output_dir needed
        result = saver.save(
            mock_docling_doc,
            source_path="/path/to/document.pdf",
            cache_dir=cache_dir,
        )

        assert result.output_dir == cache_dir
        assert result.run_id == "cache"
        assert result.content_md.exists()
        assert result.images_descriptions_json.exists()

    def test_save_with_cache_dir_creates_images_subdir(self, tmp_path, mock_docling_doc):
        """Test that cache_dir mode creates images subdirectory."""
        cache_dir = tmp_path / "cache" / "test_doc--xyz789"

        saver = ImageDescriptionSaver()
        result = saver.save(
            mock_docling_doc,
            source_path="/path/to/document.pdf",
            cache_dir=cache_dir,
        )

        assert result.images_dir.exists()
        assert result.images_dir == cache_dir / "images"

    def test_save_with_cache_dir_ignores_output_dir(self, tmp_path, mock_docling_doc):
        """Test that cache_dir takes precedence over output_dir."""
        output_dir = tmp_path / "output"
        cache_dir = tmp_path / "cache" / "priority_test"
        output_dir.mkdir(parents=True, exist_ok=True)

        saver = ImageDescriptionSaver(output_dir=output_dir)
        result = saver.save(
            mock_docling_doc,
            source_path="/path/to/document.pdf",
            cache_dir=cache_dir,
        )

        # Should use cache_dir, not output_dir
        assert result.output_dir == cache_dir
        assert not (output_dir / "document").exists()

    def test_save_without_cache_dir_requires_output_dir(self, mock_docling_doc):
        """Test that legacy mode requires output_dir."""
        saver = ImageDescriptionSaver()  # No output_dir

        with pytest.raises(ValueError, match="output_dir required"):
            saver.save(mock_docling_doc, source_path="/path/to/doc.pdf")

    def test_save_with_cache_dir_preserves_existing_files(self, tmp_path, mock_docling_doc):
        """Test that saving to cache_dir doesn't remove existing cache files."""
        cache_dir = tmp_path / "cache" / "existing_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Pre-existing file (e.g., from previous cache write)
        existing_file = cache_dir / "metadata.json"
        existing_file.write_text('{"existing": true}')

        saver = ImageDescriptionSaver()
        saver.save(
            mock_docling_doc,
            source_path="/path/to/document.pdf",
            cache_dir=cache_dir,
        )

        # Existing file should still be there
        assert existing_file.exists()
        assert json.loads(existing_file.read_text())["existing"] is True
