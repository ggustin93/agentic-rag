"""Cache models and configuration.

Pydantic models for cache metadata and configuration.
"""

from datetime import datetime
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class ImageDimensions(BaseModel):
    """Image dimension information."""

    width: int
    height: int

    @property
    def area(self) -> int:
        return self.width * self.height


class ImageProcessed(BaseModel):
    """Processing information for a single image."""

    described: bool
    description: Optional[str] = None
    backend: Optional[str] = None
    duration_ms: Optional[int] = None
    filter_reason: Optional[str] = None


class ImageInfo(BaseModel):
    """Complete information about a cached image."""

    id: str
    filename: str
    page: int
    dimensions: ImageDimensions
    processed: ImageProcessed


class ImageManifest(BaseModel):
    """Manifest of all exported images."""

    format: str
    quality: int
    images: List[ImageInfo]

    def get_described_count(self) -> int:
        """Count images that were described."""
        return sum(1 for img in self.images if img.processed.described)

    def get_filtered_count(self) -> int:
        """Count images that were filtered out."""
        return sum(1 for img in self.images if not img.processed.described)


class CacheInfo(BaseModel):
    """Basic cache entry information."""

    key: str
    original_path: str
    original_size: int
    created_at: datetime
    expires_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class ProcessingInfo(BaseModel):
    """Processing metadata."""

    docling_version: str
    backend: str
    code_version: str
    duration_ms: int
    hardware: Optional[str] = None
    processed_at: datetime = Field(default_factory=datetime.utcnow)


class ResultsInfo(BaseModel):
    """Processing results summary."""

    content_length: int
    total_images: int
    images_described: int
    images_cached: int


class Checksums(BaseModel):
    """Checksums for cache integrity validation."""

    content_md: str
    manifest_json: str


class CacheMetadata(BaseModel):
    """Complete cache metadata."""

    cache_info: CacheInfo
    processing: ProcessingInfo
    results: ResultsInfo
    checksums: Checksums

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return self.model_dump_json(indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "CacheMetadata":
        """Deserialize from JSON string."""
        return cls.model_validate_json(json_str)


class ImageExporterConfig(BaseModel):
    """Configuration for image exporter."""

    format: str = "webp"
    quality: int = 95  # Best quality
    max_dimension: Optional[int] = 2048
    min_dimension: int = 150  # Skip smaller images

    @field_validator("format")
    @classmethod
    def validate_format(cls, v: str) -> str:
        if v.lower() not in ("webp", "png", "jpeg", "jpg"):
            raise ValueError(f"Unsupported format: {v}")
        return v.lower()


class CacheConfig(BaseModel):
    """Configuration for document cache.

    Configuration decisions:
    - 1A: 5GB soft limit
    - 2B: 90 days TTL
    - 3A: WebP quality 100% (maximum)
    - 4B: Max 2048px resize
    - 5A: use_cache parameter
    - 6: dry-run feature
    """

    enabled: bool = True
    base_dir: Path = Field(default_factory=lambda: Path("data/processed/cache"))
    image_format: str = "webp"
    image_quality: int = 100  # Maximum quality for best image fidelity
    image_lossless: bool = False  # Set to True for lossless WebP (larger files)
    max_dimension: Optional[int] = 2048
    ttl_days: int = 90
    max_cache_size_gb: float = 5.0

    @field_validator("image_quality")
    @classmethod
    def validate_quality(cls, v: int) -> int:
        if not 1 <= v <= 100:
            raise ValueError("Quality must be between 1 and 100")
        return v

    @field_validator("ttl_days")
    @classmethod
    def validate_ttl(cls, v: int) -> int:
        if v < 1:
            raise ValueError("TTL must be at least 1 day")
        return v

    def get_cache_path(self, cache_key: str) -> Path:
        """Get full cache directory path for a key."""
        return self.base_dir / cache_key

    def ensure_directories(self) -> None:
        """Ensure cache directories exist."""
        self.base_dir.mkdir(parents=True, exist_ok=True)
