#!/usr/bin/env python
"""Annotate ground truth dataset with actual chunk IDs from database.

This script helps populate the expected_doc_ids field in ground truth queries
by running searches and letting you interactively select relevant chunks.

Usage:
    # Interactive annotation mode
    python scripts/annotate_ground_truth.py

    # Annotate specific queries by index
    python scripts/annotate_ground_truth.py --start 10 --end 20

    # Auto-annotate based on similarity threshold (use with caution)
    python scripts/annotate_ground_truth.py --auto --threshold 0.7

    # Show current annotation status
    python scripts/annotate_ground_truth.py --status
"""

import argparse
import asyncio
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from packages.core.evaluation import GroundTruthDataset  # noqa: E402
from packages.ingestion.embedder import EmbeddingGenerator  # noqa: E402
from packages.utils.supabase_client import SupabaseRestClient  # noqa: E402


async def search_for_query(
    db_client: SupabaseRestClient,
    embedder: EmbeddingGenerator,
    query: str,
    limit: int = 10,
) -> list[dict]:
    """Run hybrid search for a query and return results."""
    embedding = await embedder.embed_query(query)

    results = await db_client.hybrid_search(
        query_text=query,
        query_embedding=embedding,
        limit=limit,
        similarity_threshold=0.0,  # Get all results for annotation
    )

    return results


def display_results(results: list[dict], query: str) -> None:
    """Display search results for annotation."""
    print(f"\n{'=' * 80}")
    print(f"Query: {query}")
    print(f"{'=' * 80}")

    if not results:
        print("No results found.")
        return

    for i, r in enumerate(results):
        similarity = r.get("similarity", 0)
        content = r.get("content", "")[:200].replace("\n", " ")
        title = r.get("document_title", "Unknown")
        chunk_id = r.get("chunk_id", "")

        print(f"\n[{i}] ({similarity:.2%}) {title}")
        print(f"    ID: {chunk_id}")
        print(f"    Content: {content}...")


def get_user_selections(num_results: int) -> list[int] | None:
    """Get user selections for relevant results."""
    print("\nEnter indices of RELEVANT results (comma-separated, e.g., '0,2,3')")
    print("Or: 'a' for all, 'n' for none, 's' to skip, 'q' to quit")

    while True:
        choice = input("> ").strip().lower()

        if choice == "q":
            return None  # Signal to quit
        if choice == "s":
            return []  # Skip without changing
        if choice == "n":
            return []  # No relevant results
        if choice == "a":
            return list(range(num_results))

        try:
            indices = [int(x.strip()) for x in choice.split(",") if x.strip()]
            if all(0 <= i < num_results for i in indices):
                return indices
            print(f"Invalid indices. Must be 0-{num_results - 1}")
        except ValueError:
            print("Invalid input. Enter numbers separated by commas.")


async def annotate_interactive(
    db_client: SupabaseRestClient,
    embedder: EmbeddingGenerator,
    dataset: GroundTruthDataset,
    start_idx: int = 0,
    end_idx: int | None = None,
) -> int:
    """Interactively annotate queries."""
    end_idx = end_idx or len(dataset.queries)
    annotated_count = 0

    for i in range(start_idx, min(end_idx, len(dataset.queries))):
        query = dataset.queries[i]

        # Skip out-of-scope queries
        if query.intent.value == "out_of_scope":
            print(f"\n[{i}] Skipping out-of-scope query: {query.query[:50]}...")
            continue

        # Skip already annotated
        if query.expected_doc_ids:
            print(
                f"\n[{i}] Already annotated ({len(query.expected_doc_ids)} IDs): {query.query[:50]}..."
            )
            continue

        # Search and display results
        results = await search_for_query(db_client, embedder, query.query)
        display_results(results, query.query)

        # Get user selections
        selections = get_user_selections(len(results))

        if selections is None:
            print("\nQuitting. Saving progress...")
            break

        if selections:
            # Update expected_doc_ids with selected chunk IDs
            selected_ids = {results[i]["chunk_id"] for i in selections}
            query.expected_doc_ids = selected_ids
            annotated_count += 1
            print(f"✓ Annotated with {len(selected_ids)} chunk IDs")
        else:
            print("✗ Marked as no relevant results")

    return annotated_count


async def auto_annotate(
    db_client: SupabaseRestClient,
    embedder: EmbeddingGenerator,
    dataset: GroundTruthDataset,
    threshold: float = 0.7,
    top_k: int = 5,
    force: bool = False,
) -> int:
    """Auto-annotate queries based on similarity threshold."""
    print(f"\nAuto-annotating with threshold={threshold}, top_k={top_k}, force={force}")
    print("⚠️  This is less accurate than manual annotation!")

    annotated_count = 0

    for i, query in enumerate(dataset.queries):
        # Skip out-of-scope queries
        if query.intent.value == "out_of_scope":
            continue

        # Skip already annotated (unless force is True)
        if query.expected_doc_ids and not force:
            continue

        results = await search_for_query(db_client, embedder, query.query)

        # Select results above threshold
        selected_ids = {
            r["chunk_id"] for r in results[:top_k] if r.get("similarity", 0) >= threshold
        }

        if selected_ids:
            query.expected_doc_ids = selected_ids
            annotated_count += 1
            print(f"[{i}] Auto-annotated: {query.query[:40]}... ({len(selected_ids)} IDs)")

    return annotated_count


def show_status(dataset: GroundTruthDataset) -> None:
    """Show annotation status of dataset."""
    total = len(dataset.queries)
    annotated = sum(1 for q in dataset.queries if q.expected_doc_ids)
    out_of_scope = sum(1 for q in dataset.queries if q.intent.value == "out_of_scope")
    pending = total - annotated - out_of_scope

    print("\n=== Annotation Status ===")
    print(f"Total queries: {total}")
    print(f"Annotated: {annotated}")
    print(f"Out-of-scope (skip): {out_of_scope}")
    print(f"Pending: {pending}")
    print(f"Progress: {annotated / (total - out_of_scope) * 100:.1f}%")

    # Show by intent
    print("\nBy intent:")
    by_intent = {}
    for q in dataset.queries:
        intent = q.intent.value
        if intent not in by_intent:
            by_intent[intent] = {"total": 0, "annotated": 0}
        by_intent[intent]["total"] += 1
        if q.expected_doc_ids:
            by_intent[intent]["annotated"] += 1

    for intent, counts in sorted(by_intent.items()):
        print(f"  {intent}: {counts['annotated']}/{counts['total']}")


def setup_argparse() -> argparse.ArgumentParser:
    """Configure command line arguments."""
    parser = argparse.ArgumentParser(
        description="Annotate ground truth dataset with chunk IDs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="data/evaluation/ground_truth.json",
        help="Path to ground truth JSON file",
    )

    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Start index for annotation",
    )

    parser.add_argument(
        "--end",
        type=int,
        default=None,
        help="End index for annotation",
    )

    parser.add_argument(
        "--auto",
        action="store_true",
        help="Auto-annotate based on similarity threshold",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
        help="Similarity threshold for auto-annotation (default: 0.7)",
    )

    parser.add_argument(
        "--status",
        action="store_true",
        help="Show annotation status and exit",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-annotation of already annotated queries (useful when IDs are invalid)",
    )

    return parser


async def main():
    """Main entry point."""
    parser = setup_argparse()
    args = parser.parse_args()

    # Load dataset
    dataset_path = PROJECT_ROOT / args.dataset
    if not dataset_path.exists():
        print(f"Error: Dataset not found at {dataset_path}")
        sys.exit(1)

    dataset = GroundTruthDataset.from_json(dataset_path)
    print(f"Loaded dataset: {dataset.name} ({len(dataset)} queries)")

    # Status only mode
    if args.status:
        show_status(dataset)
        return

    # Initialize components
    print("\nInitializing RAG components...")
    db_client = SupabaseRestClient()
    await db_client.initialize()
    embedder = EmbeddingGenerator()

    try:
        show_status(dataset)

        if args.auto:
            annotated = await auto_annotate(
                db_client=db_client,
                embedder=embedder,
                dataset=dataset,
                threshold=args.threshold,
                force=args.force,
            )
        else:
            annotated = await annotate_interactive(
                db_client=db_client,
                embedder=embedder,
                dataset=dataset,
                start_idx=args.start,
                end_idx=args.end,
            )

        print(f"\n✓ Annotated {annotated} queries")

        # Save updated dataset
        if annotated > 0:
            dataset.to_json(dataset_path)
            print(f"✓ Saved to {dataset_path}")

        show_status(dataset)

    finally:
        await db_client.close()


if __name__ == "__main__":
    asyncio.run(main())
