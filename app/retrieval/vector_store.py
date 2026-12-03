"""ChromaDB vector store, embedded mode (decision D10).

Design choices:
* ``PersistentClient``: Chroma runs in-process and stores data on disk
  (``data/chroma``). No server is needed.
* ``embedding_function=None``: we always supply our own BGE vectors. Without
  this, Chroma would silently download and use its own default model, and the
  index would no longer match the query embeddings.
* Cosine distance, because BGE vectors are compared by cosine similarity.
* The embedding model's id and dimension are stored on the collection, so a
  mismatched model is caught immediately instead of returning wrong results.
"""

from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError

from app.config import Settings, get_settings


class EmbeddingModelMismatchError(RuntimeError):
    """The collection was built with a different embedding model."""


def get_client(path: Path | None = None, settings: Settings | None = None) -> ClientAPI:
    settings = settings or get_settings()
    path = Path(path or settings.chroma_dir)
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
    )


def _expected_metadata(settings: Settings) -> dict[str, str | int]:
    return {
        "embedding_model": settings.embedding_model_id,
        "embedding_dimension": settings.embedding_dimension,
    }


def get_or_create_collection(
    client: ClientAPI,
    name: str | None = None,
    settings: Settings | None = None,
) -> Collection:
    """Open the collection, creating it if needed; verify the embedding model."""
    settings = settings or get_settings()
    name = name or settings.chroma_collection
    expected = _expected_metadata(settings)

    try:
        collection = client.get_collection(name, embedding_function=None)
    except NotFoundError:
        return client.create_collection(
            name,
            configuration={"hnsw": {"space": "cosine"}},
            metadata=expected,
            embedding_function=None,
        )

    found = {key: (collection.metadata or {}).get(key) for key in expected}
    if found != expected:
        raise EmbeddingModelMismatchError(
            f"Collection '{name}' was built with {found}, but the app is "
            f"configured for {expected}. Re-run ingestion to rebuild it."
        )
    return collection


def reset_collection(
    client: ClientAPI,
    name: str | None = None,
    settings: Settings | None = None,
) -> Collection:
    """Delete (if present) and recreate the collection. Used before re-ingesting."""
    settings = settings or get_settings()
    name = name or settings.chroma_collection
    try:
        client.delete_collection(name)
    except NotFoundError:
        pass
    return get_or_create_collection(client, name, settings)
