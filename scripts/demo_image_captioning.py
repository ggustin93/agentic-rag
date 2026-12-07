#!/usr/bin/env python3
"""
KISS Image Captioning Test - Clean & DRY
=========================================

Unified test for PDF image captioning with multiple backend options.
Replaces: test_granite_kiss.py + test_granite_simple.py (108 + 48 = 156 lines → ~60 lines)

Usage:
    # Test with Gemini (RECOMMENDED - 5x rate limits)
    IMAGE_DESCRIPTION_BACKEND=gemini python test_image_captioning.py

    # Test with OpenAI (default)
    python test_image_captioning.py

    # Test without images (fastest)
    IMAGE_DESCRIPTION_BACKEND=disabled python test_image_captioning.py

    # Test specific PDF
    python test_image_captioning.py --pdf /path/to/document.pdf
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from packages.ingestion.readers import DocumentReader, ImageDescriptionSaver
from packages.ingestion.readers.cache import CacheConfig


def test_image_captioning(
    pdf_path: str,
    use_cache: bool = True,
    export: bool = False,
    export_dir: str = "data/processed/docs",
    include_annotations: bool = True,
) -> bool:
    """
    Test image captioning on a PDF with automatic backend detection.

    Args:
        pdf_path: Path to PDF file
        use_cache: Enable document caching (10x faster on 2nd run)

    Returns:
        True if successful
    """
    backend = os.getenv("IMAGE_DESCRIPTION_BACKEND", "openai")
    pdf_file = Path(pdf_path)

    # Safety check - the 2.8GB Granite model can crash low-memory laptops
    if backend == "granite" and os.getenv("ALLOW_GRANITE") != "1":
        print("⚠️  WARNING: Granite backend loads a 2.8GB model and may crash low-memory machines!")
        print("   → Set ALLOW_GRANITE=1 to run it anyway")
        print("   → Set IMAGE_DESCRIPTION_BACKEND=gemini (RECOMMENDED)")
        print("   → Or use: IMAGE_DESCRIPTION_BACKEND=disabled for text-only")
        return False

    print("=" * 60)
    print(f"📄 Testing: {pdf_file.name}")
    print(f"🖼️  Backend: {backend}")
    print(f"⚡ Cache: {'enabled' if use_cache else 'disabled'}")
    print(f"💾 Export: {'enabled' if export else 'disabled'}")
    print("=" * 60)

    if not pdf_file.exists():
        print(f"❌ File not found: {pdf_path}")
        return False

    try:
        # Setup: Reader with optional cache
        config = CacheConfig() if use_cache else None
        reader = DocumentReader(cache_config=config)

        # Process PDF
        print("\n🔄 Processing...")
        start = time.time()

        if use_cache:
            content, doc = reader.read_with_cache(str(pdf_path), use_cache=True)
        else:
            content, doc = reader.read(str(pdf_path))

        elapsed = time.time() - start

        # Results
        print(f"\n✅ Done in {elapsed:.1f}s")
        print(f"📝 Content: {len(content):,} characters")

        if doc and hasattr(doc, "pictures"):
            print(f"🖼️  Images found: {len(doc.pictures)}")

        print("\n--- Preview (first 800 chars) ---")
        print(content[:800])
        print("---")

        if export and doc is not None:
            saver = ImageDescriptionSaver(output_dir=Path(export_dir))
            try:
                source_relpath = str(pdf_file.resolve().relative_to(Path.cwd().resolve()))
            except ValueError:
                source_relpath = str(pdf_file)

            save_result = saver.save(
                doc,
                source_path=str(pdf_file.resolve()),
                source_relpath=source_relpath,
                backend=backend,
                base_markdown=content,
                include_annotations=include_annotations,
                timestamped=True,
            )
            print(f"\n💾 Export saved to: {save_result.output_dir}")
            print(f"   - {save_result.images_descriptions_json}")
            print(f"   - {save_result.content_md}")
            print(f"   - {save_result.run_json}")

        return True

    except Exception as e:
        print(f"\n❌ Failed: {e}")

        # Helpful diagnostics
        error_str = str(e).lower()
        if "memory" in error_str or "ram" in error_str:
            print("\n💡 Memory issue detected!")
            print("   → Use IMAGE_DESCRIPTION_BACKEND=disabled for text-only")
            print("   → Or use Gemini: IMAGE_DESCRIPTION_BACKEND=gemini")
        elif "rate limit" in error_str or "429" in error_str:
            print("\n💡 Rate limit hit!")
            print("   → Switch to Gemini: 5x higher limits")
            print("   → Or disable images: IMAGE_DESCRIPTION_BACKEND=disabled")
        elif "api key" in error_str:
            print("\n💡 API key missing!")
            if backend == "gemini":
                print("   → Set GEMINI_API_KEY environment variable")
            else:
                print("   → Set OPENAI_API_KEY environment variable")

        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test PDF image captioning with various backends")
    parser.add_argument(
        "--pdf",
        required=True,
        help="Path to a PDF file containing images",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable document caching",
    )
    parser.add_argument(
        "--backend",
        choices=["openai", "gemini", "granite", "disabled"],
        help="Override IMAGE_DESCRIPTION_BACKEND",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Save image descriptions + content.md + doc.json",
    )
    parser.add_argument(
        "--export-dir",
        default="data/processed/docs",
        help="Output directory for exports",
    )
    parser.add_argument(
        "--no-annotations",
        action="store_true",
        help="Disable include_annotations in export markdown",
    )

    args = parser.parse_args()

    if args.backend:
        os.environ["IMAGE_DESCRIPTION_BACKEND"] = args.backend

    success = test_image_captioning(
        args.pdf,
        use_cache=not args.no_cache,
        export=args.export,
        export_dir=args.export_dir,
        include_annotations=not args.no_annotations,
    )
    sys.exit(0 if success else 1)
