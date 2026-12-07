#!/usr/bin/env python
"""Test de détection des descriptions d'images."""

from packages.ingestion.chunker import DocumentChunk

# Test avec le contenu réel de l'image
test_cases = [
    ("Texte normal sans image", False),
    ("1. **Type de visuel** : Diagramme", True),
    ("Contenu avec <!-- image --> marker", True),
    ("Valeur [incertain : peut-être 30]", True),
    ("Type de visuel : organigramme", True),
]

print("=== Test détection is_image_description ===\n")

for content, expected in test_cases:
    chunk = DocumentChunk(
        content=content, index=0, start_char=0, end_char=len(content), metadata={}
    )
    status = "✓" if chunk.is_image_description == expected else "✗"
    print(f"{status} is_image_description={chunk.is_image_description} (attendu: {expected})")
    print(f"   Contenu: {content[:60]}...")
    print()
