#!/usr/bin/env python
"""Check chunk health status in database."""

from packages.utils.supabase_client import SupabaseRestClient

db = SupabaseRestClient()

# Stats globales
total = db.client.table("chunks").select("id", count="exact").execute()
toc = db.client.table("chunks").select("id", count="exact").eq("is_toc", True).execute()
img = (
    db.client.table("chunks").select("id", count="exact").eq("is_image_description", True).execute()
)

print("=== ÉTAT DES CHUNKS EN BASE ===")
print(f"Total chunks: {total.count}")
print(f"is_toc=True: {toc.count}")
print(f"is_image_description=True: {img.count}")
print(f"Chunks normaux: {total.count - toc.count - img.count}")

# Vérifie si les descriptions d'images sont bien marquées
sample = db.client.table("chunks").select("id, content, is_image_description").limit(200).execute()

patterns = ["Type de visuel", "Voici l'analyse", "<!-- image: described -->"]
unmarked_img = []
for c in sample.data:
    content = c.get("content", "")
    for p in patterns:
        if p in content and not c.get("is_image_description"):
            unmarked_img.append(
                {"id": c["id"], "pattern": p, "preview": content[:100].replace("\n", " ")}
            )
            break

print("\n=== CHUNKS AVEC DESCRIPTIONS IMAGE NON MARQUÉS ===")
print(f"Trouvés: {len(unmarked_img)}/200 échantillon")
for f in unmarked_img[:5]:
    print(f"  [{f['pattern'][:20]}...] {f['preview'][:60]}...")

# Vérifie les chunks avec embedding null
no_embed = db.client.table("chunks").select("id", count="exact").is_("embedding", "null").execute()
print("\n=== CHUNKS SANS EMBEDDING ===")
print(f"Sans embedding: {no_embed.count}")

# Vérifie contextualized_content
no_context = (
    db.client.table("chunks")
    .select("id", count="exact")
    .is_("contextualized_content", "null")
    .execute()
)
print(f"Sans contextualized_content: {no_context.count}")

print("\n=== VERDICT ===")
if no_embed.count > 0:
    print("⚠️  Chunks sans embedding détectés - re-ingestion recommandée")
elif len(unmarked_img) > 10:
    print("⚠️  Descriptions d'images non marquées - re-ingestion recommandée")
else:
    print("✅ Chunks en bon état - pas de re-ingestion nécessaire")
