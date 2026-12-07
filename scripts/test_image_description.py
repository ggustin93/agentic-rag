#!/usr/bin/env python
"""Test enhanced image description with gpt-5.4-mini.

Usage: python scripts/test_image_description.py path/to/file.pdf
"""

import sys

from packages.ingestion.readers.document_reader import DocumentReader

if len(sys.argv) != 2:
    sys.exit(f"Usage: {sys.argv[0]} <pdf_path>")

reader = DocumentReader(enable_picture_description=True)
markdown, doc = reader.read(sys.argv[1])

print("=== FULL MARKDOWN ===")
print(markdown)
print()
print(f"Total length: {len(markdown)} chars")
