"""Create (or inspect / reset) the persistent Chroma collection in ``data/chroma``.

Usage (from the project root):
    python -m scripts.setup_chroma            # create if missing, print stats
    python -m scripts.setup_chroma --reset    # delete and recreate (empty)

Ingestion (Phase 2) fills the collection. Verify the store with:
    pytest tests/test_chroma.py -v
"""

from __future__ import annotations

import argparse

from app.config import get_settings
from app.retrieval.vector_store import get_client, get_or_create_collection, reset_collection


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reset", action="store_true", help="delete and recreate the collection")
    args = parser.parse_args()

    client = get_client(settings=settings)
    if args.reset:
        collection = reset_collection(client, settings=settings)
        print(f"[reset] collection '{collection.name}' recreated (empty)")
    else:
        collection = get_or_create_collection(client, settings=settings)

    print(f"path        : {settings.chroma_dir}")
    print(f"collection  : {collection.name}")
    print(f"records     : {collection.count()}")
    print(f"distance    : {collection.configuration['hnsw']['space']}")
    print(f"metadata    : {collection.metadata}")


if __name__ == "__main__":
    main()
