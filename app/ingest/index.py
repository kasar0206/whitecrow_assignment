"""Write chunks to their stores.

* ``data/chunks.jsonl``: every chunk with its metadata. The single source of truth:
  easy to inspect by hand, and the keyword (BM25) index is built from it in memory
  at query time (about 190 chunks, which takes milliseconds).
* Chroma: chunk vectors (BGE) plus metadata, for dense search (decision D10).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from app.config import Settings
from app.ingest.models import Chunk
from app.retrieval.embedder import Embedder
from app.retrieval.vector_store import get_client, reset_collection

EMBED_BATCH_SIZE = 64


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run: python -m app.ingest")
    with path.open(encoding="utf-8") as handle:
        return [Chunk(**json.loads(line)) for line in handle if line.strip()]


def index_chunks(chunks: list[Chunk], embedder: Embedder, settings: Settings) -> int:
    """Rebuild the Chroma collection from scratch; return the number of records."""
    collection = reset_collection(get_client(settings=settings), settings=settings)
    for start in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[start : start + EMBED_BATCH_SIZE]
        texts = [chunk.text for chunk in batch]
        collection.add(
            ids=[chunk.chunk_id for chunk in batch],
            embeddings=embedder.embed_documents(texts),
            documents=texts,
            metadatas=[chunk.to_metadata() for chunk in batch],
        )
    return collection.count()
