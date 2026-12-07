"""Cache manager for document processing.

Handles cache key generation, validation, loading, and saving.
Implements LRU cleanup and integrity checks.
"""

import hashlib
import json
import logging
import os
import shutil
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from pydantic import ValidationError

from packages.ingestion.readers.cache.models import (
    CacheConfig,
    CacheInfo,
    CacheMetadata,
    Checksums,
    ProcessingInfo,
    ResultsInfo,
)

logger = logging.getLogger(__name__)


class CacheManager:
    """Manages document processing cache with integrity checks and LRU cleanup."""

    def __init__(self, config: Optional[CacheConfig] = None):
        """Initialize cache manager with configuration.

        Args:
            config: Cache configuration. Uses defaults if not provided.
        """
        self.config = config or CacheConfig()
        self.config.ensure_directories()
        logger.info(f"CacheManager initialized at {self.config.base_dir}")

    def generate_key(self, file_path: str, backend: str, docling_version: str = "unknown") -> str:
        """Generate deterministic cache key with human-readable name.

        Format: {sanitized_filename}--{short_hash}
        Example: M4_La_Commission--a1b2c3d4

        Args:
            file_path: Path to source file
            backend: Processing backend used (gemini/openai/granite)
            docling_version: Docling library version

        Returns:
            Cache key string (filename--hash)
        """
        # Get filename and sanitize
        filename = Path(file_path).stem  # Remove extension
        safe_name = self._sanitize_filename(filename)

        # Compute partial file hash (8 chars is enough for display)
        file_hash = self._compute_partial_hash(file_path, max_bytes=10 * 1024 * 1024)[:8]

        # Hash configuration parameters (8 chars)
        config_str = f"{backend}:{docling_version}:{self._get_git_hash()}"
        config_hash = hashlib.sha256(config_str.encode()).hexdigest()[:8]

        return f"{safe_name}--{file_hash}{config_hash}"

    def _sanitize_filename(self, filename: str, max_length: int = 50) -> str:
        """Sanitize filename for safe directory names.

        - Removes/replaces special characters
        - Limits length
        - Ensures valid directory name
        """
        import re

        # Replace special chars with underscore
        safe = re.sub(r"[^\w\s-]", "_", filename)
        # Replace spaces with underscore
        safe = safe.replace(" ", "_")
        # Remove consecutive underscores
        safe = re.sub(r"_+", "_", safe)
        # Limit length
        if len(safe) > max_length:
            safe = safe[:max_length]
        # Remove leading/trailing underscores
        safe = safe.strip("_")
        # Ensure not empty
        if not safe:
            safe = "document"
        return safe

    def _compute_partial_hash(self, file_path: str, max_bytes: int = 10 * 1024 * 1024) -> str:
        """Compute SHA256 hash of file (partial for large files)."""
        hasher = hashlib.sha256()
        total_size = os.path.getsize(file_path)

        with open(file_path, "rb") as f:
            if total_size <= max_bytes:
                # Small file: hash entire content
                hasher.update(f.read())
            else:
                # Large file: hash first, middle, and last chunks
                chunk_size = max_bytes // 3

                # First chunk
                hasher.update(f.read(chunk_size))

                # Middle chunk
                f.seek(total_size // 2 - chunk_size // 2)
                hasher.update(f.read(chunk_size))

                # Last chunk
                f.seek(total_size - chunk_size)
                hasher.update(f.read(chunk_size))

                # Also include file size in hash
                hasher.update(str(total_size).encode())

        return hasher.hexdigest()[:32]  # 32 chars = 128 bits, sufficient

    def _get_git_hash(self) -> str:
        """Get current git commit hash for cache invalidation."""
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                cwd=Path(__file__).parent.parent.parent.parent.parent,
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except Exception:
            pass
        return "unknown"

    def is_valid(self, file_path: str, cache_key: str) -> bool:
        """Check if cache entry is valid and not expired.

        Validates:
        - Cache directory exists
        - Metadata file exists and is valid JSON
        - Content file exists
        - Not expired (TTL check)
        - Checksums match (integrity)

        Args:
            file_path: Original file path
            cache_key: Cache key to validate

        Returns:
            True if cache entry is valid
        """
        cache_path = self.config.get_cache_path(cache_key)

        if not cache_path.exists():
            return False

        meta_path = cache_path / "meta.json"
        if not meta_path.exists():
            return False

        try:
            # Load and validate metadata
            with open(meta_path, "r") as f:
                metadata = CacheMetadata.model_validate_json(f.read())

            # Check expiration
            if metadata.cache_info.expires_at:
                if datetime.utcnow() > metadata.cache_info.expires_at:
                    logger.debug(f"Cache expired: {cache_key}")
                    return False

            # Check file size matches (quick integrity check)
            current_size = os.path.getsize(file_path)
            if current_size != metadata.cache_info.original_size:
                logger.debug(f"File size changed: {cache_key}")
                return False

            # Check content file exists
            content_path = cache_path / "content.md"
            if not content_path.exists():
                return False

            # Verify checksums
            if not self._verify_checksums(cache_path, metadata.checksums):
                logger.warning(f"Checksum mismatch: {cache_key}")
                return False

            return True

        except (ValidationError, json.JSONDecodeError, IOError) as e:
            logger.debug(f"Cache validation failed: {e}")
            return False

    def _verify_checksums(self, cache_path: Path, checksums: Checksums) -> bool:
        """Verify file checksums match stored values."""
        try:
            # Check content.md
            content_path = cache_path / "content.md"
            if content_path.exists():
                content_hash = hashlib.sha256(content_path.read_bytes()).hexdigest()
                if content_hash != checksums.content_md:
                    return False

            # Check manifest.json
            manifest_path = cache_path / "images" / "manifest.json"
            if manifest_path.exists():
                manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
                if manifest_hash != checksums.manifest_json:
                    return False

            return True
        except Exception as e:
            logger.debug(f"Checksum verification failed: {e}")
            return False

    def load(self, file_path: str, cache_key: str) -> Optional[Tuple[str, Any]]:
        """Load cached document content.

        Args:
            file_path: Original file path (for validation)
            cache_key: Cache key

        Returns:
            Tuple of (markdown_content, None) or None if cache miss/invalid
        """
        if not self.is_valid(file_path, cache_key):
            return None

        cache_path = self.config.get_cache_path(cache_key)
        content_path = cache_path / "content.md"

        try:
            content = content_path.read_text(encoding="utf-8")
            logger.info(f"✓ Cache HIT: {cache_key[:16]}... ({len(content):,} chars)")
            return (content, None)  # No docling_doc from cache
        except Exception as e:
            logger.warning(f"Failed to load cache: {e}")
            return None

    def save(
        self,
        file_path: str,
        cache_key: str,
        content: str,
        doc: Any,
        images_data: Dict,
        backend: str,
        duration_ms: int,
    ) -> bool:
        """Save document processing results to cache.

        Args:
            file_path: Original file path
            cache_key: Cache key
            content: Markdown content
            doc: DoclingDocument (optional)
            images_data: Dictionary with image export information
            backend: Processing backend used
            duration_ms: Processing duration in milliseconds

        Returns:
            True if saved successfully
        """
        try:
            cache_path = self.config.get_cache_path(cache_key)
            cache_path.mkdir(parents=True, exist_ok=True)

            # Write content
            content_path = cache_path / "content.md"
            content_path.write_text(content, encoding="utf-8")
            content_hash = hashlib.sha256(content.encode()).hexdigest()

            # Write metadata
            metadata = self._create_metadata(
                file_path=file_path,
                cache_key=cache_key,
                content=content,
                images_data=images_data,
                backend=backend,
                duration_ms=duration_ms,
                content_hash=content_hash,
            )

            meta_path = cache_path / "meta.json"
            meta_path.write_text(metadata.to_json(), encoding="utf-8")

            logger.info(f"✓ Cache SAVED: {cache_key[:16]}... ({len(content):,} chars)")

            # Check if cleanup needed
            self._maybe_cleanup()

            return True

        except Exception as e:
            logger.error(f"Failed to save cache: {e}")
            return False

    def update_content(
        self,
        cache_key: str,
        content: str,
        images_described: int = 0,
    ) -> bool:
        """Update cache content after image descriptions complete.

        Used for incremental caching: baseline content is saved first,
        then updated with descriptions once they complete.

        Args:
            cache_key: Cache key
            content: Updated markdown content (with descriptions)
            images_described: Number of images that were described

        Returns:
            True if updated successfully
        """
        try:
            cache_path = self.config.get_cache_path(cache_key)
            if not cache_path.exists():
                logger.warning(f"Cannot update: cache not found for {cache_key}")
                return False

            # Update content file
            content_path = cache_path / "content.md"
            content_path.write_text(content, encoding="utf-8")
            content_hash = hashlib.sha256(content.encode()).hexdigest()

            # Update metadata
            meta_path = cache_path / "meta.json"
            if meta_path.exists():
                with open(meta_path, "r") as f:
                    metadata = CacheMetadata.model_validate_json(f.read())

                # Update results
                metadata.results.content_length = len(content)
                metadata.results.images_described = images_described
                metadata.results.images_cached = images_described
                metadata.checksums.content_md = content_hash
                metadata.cache_info.updated_at = datetime.utcnow()

                meta_path.write_text(metadata.to_json(), encoding="utf-8")

            logger.info(
                f"✓ Cache UPDATED: {cache_key[:16]}... "
                f"({len(content):,} chars, {images_described} images)"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to update cache: {e}")
            return False

    def _create_metadata(
        self,
        file_path: str,
        cache_key: str,
        content: str,
        images_data: Dict,
        backend: str,
        duration_ms: int,
        content_hash: str,
    ) -> CacheMetadata:
        """Create cache metadata object."""
        # Get manifest hash if available
        manifest_hash = ""
        if images_data.get("manifest_path"):
            try:
                manifest_hash = hashlib.sha256(
                    Path(images_data["manifest_path"]).read_bytes()
                ).hexdigest()
            except Exception:
                pass

        return CacheMetadata(
            cache_info=CacheInfo(
                key=cache_key,
                original_path=file_path,
                original_size=os.path.getsize(file_path),
                created_at=datetime.utcnow(),
                expires_at=datetime.utcnow() + timedelta(days=self.config.ttl_days),
            ),
            processing=ProcessingInfo(
                docling_version="2.15.1",  # TODO: Get from docling
                backend=backend,
                code_version=self._get_git_hash(),
                duration_ms=duration_ms,
                hardware="MPS",  # TODO: Detect
            ),
            results=ResultsInfo(
                content_length=len(content),
                total_images=images_data.get("total", 0),
                images_described=images_data.get("described", 0),
                images_cached=images_data.get("cached", 0),
            ),
            checksums=Checksums(
                content_md=content_hash,
                manifest_json=manifest_hash,
            ),
        )

    def _maybe_cleanup(self) -> None:
        """Check if cleanup needed and run if quota exceeded."""
        try:
            total_size_gb = self._get_cache_size_gb()
            if total_size_gb > self.config.max_cache_size_gb:
                logger.info(
                    f"Cache size {total_size_gb:.1f}GB > {self.config.max_cache_size_gb}GB, cleaning up..."
                )
                self.cleanup_old_cache()
        except Exception as e:
            logger.debug(f"Cleanup check failed: {e}")

    def _get_cache_size_gb(self) -> float:
        """Calculate total cache size in GB."""
        total_bytes = 0
        if not self.config.base_dir.exists():
            return 0.0

        for entry in self.config.base_dir.iterdir():
            if entry.is_dir():
                try:
                    total_bytes += sum(f.stat().st_size for f in entry.rglob("*") if f.is_file())
                except Exception:
                    pass

        return total_bytes / (1024**3)

    def cleanup_old_cache(self) -> int:
        """Clean up expired or old cache entries (LRU).

        Returns:
            Number of entries removed
        """
        removed = 0
        cutoff = datetime.utcnow() - timedelta(days=self.config.ttl_days)

        if not self.config.base_dir.exists():
            return 0

        for entry in self.config.base_dir.iterdir():
            if not entry.is_dir():
                continue

            try:
                meta_path = entry / "meta.json"
                if meta_path.exists():
                    with open(meta_path, "r") as f:
                        metadata = CacheMetadata.model_validate_json(f.read())

                    # Remove if expired
                    if (
                        metadata.cache_info.expires_at
                        and datetime.utcnow() > metadata.cache_info.expires_at
                    ):
                        shutil.rmtree(entry)
                        removed += 1
                        continue

                    # Remove if older than TTL (even if not marked expired)
                    if metadata.cache_info.created_at < cutoff:
                        shutil.rmtree(entry)
                        removed += 1

            except Exception as e:
                logger.debug(f"Failed to clean {entry}: {e}")
                # Remove corrupted entries
                try:
                    shutil.rmtree(entry)
                    removed += 1
                except Exception:
                    pass

        if removed > 0:
            logger.info(f"Cleaned up {removed} old cache entries")

        return removed

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics.

        Returns:
            Dictionary with cache statistics
        """
        stats = {
            "entries": 0,
            "total_size_gb": 0.0,
            "oldest_entry": None,
            "newest_entry": None,
        }

        if not self.config.base_dir.exists():
            return stats

        total_bytes = 0
        timestamps = []

        for entry in self.config.base_dir.iterdir():
            if not entry.is_dir():
                continue

            try:
                meta_path = entry / "meta.json"
                if meta_path.exists():
                    with open(meta_path, "r") as f:
                        metadata = CacheMetadata.model_validate_json(f.read())

                    stats["entries"] += 1
                    timestamps.append(metadata.cache_info.created_at)

                    entry_size = sum(f.stat().st_size for f in entry.rglob("*") if f.is_file())
                    total_bytes += entry_size

            except Exception:
                pass

        stats["total_size_gb"] = total_bytes / (1024**3)

        if timestamps:
            stats["oldest_entry"] = min(timestamps).isoformat()
            stats["newest_entry"] = max(timestamps).isoformat()

        return stats
