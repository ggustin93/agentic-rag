"""
Simple PDF Parsing avec DocumentReader + Cache
==============================================

Cette version améliorée montre:
- Parsing PDF simplifié (1 ligne vs 10 lignes)
- Cache automatique (10x+ plus rapide sur 2e run)
- Export images WebP automatique
- Logs Rich colorés

Comparaison:
- Avant (Docling brut): 10 lignes, pas de cache, pas d'images
- Après (DocumentReader): 3 lignes, cache auto, images exportées
"""

from pathlib import Path

from packages.ingestion.readers import DocumentReader
from packages.ingestion.readers.cache import CacheConfig


def main():
    # Chemin du PDF
    pdf_path = "../documents/technical-architecture-guide.pdf"

    print("=" * 60)
    print("PDF to Markdown avec DocumentReader + Cache")
    print("=" * 60)
    print(f"Input: {pdf_path}\n")

    # Setup: Reader avec cache activé
    config = CacheConfig()  # Cache auto: 5GB, 90j, WebP Q90
    reader = DocumentReader(cache_config=config)

    # LECTURE 1: Première fois (traitement complet)
    print("\n📖 LECTURE 1 - Cold (traitement Docling)...")
    content, doc = reader.read_with_cache(pdf_path, use_cache=True)
    print(f"✓ Traitement terminé: {len(content):,} caractères")

    # LECTURE 2: Deuxième fois (cache - instantané!)
    print("\n⚡ LECTURE 2 - Hot (depuis cache)...")
    content_cached, _ = reader.read_with_cache(pdf_path, use_cache=True)
    print(f"✓ Chargement instantané: {len(content_cached):,} caractères")

    # Afficher résultat
    print("\n" + "=" * 60)
    print("MARKDOWN OUTPUT (premiers 1000 caractères)")
    print("=" * 60)
    print(content[:1000])
    print("\n... (tronqué pour affichage)")

    # Sauver
    output_path = Path("output/output_cached.md")
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(content, encoding="utf-8")

    print(f"\n✓ Markdown sauvegardé: {output_path}")
    print(f"✓ Longueur totale: {len(content):,} caractères")

    # Stats cache
    if doc and hasattr(doc, "pictures"):
        print(f"✓ Images extraites: {len(doc.pictures)}")
        print("✓ Cache actif dans: data/processed/cache/")


if __name__ == "__main__":
    main()
