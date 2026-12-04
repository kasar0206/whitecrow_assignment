"""Dense (semantic) search over the Chroma collection (decisions D9, D10)."""

from __future__ import annotations

from chromadb.api.models.Collection import Collection

from app.retrieval.embedder import Embedder


class DenseIndex:
    def __init__(self, collection: Collection, embedder: Embedder) -> None:
        self._collection = collection
        self._embedder = embedder

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Top-k ``(chunk_id, cosine similarity)``, best first."""
        count = self._collection.count()
        if count == 0:
            return []
        result = self._collection.query(
            query_embeddings=[self._embedder.embed_query(query)],
            n_results=min(k, count),
            include=["distances"],
        )
        # Chroma's cosine "distance" is 1 - cosine similarity.
        return [(chunk_id, 1.0 - distance)
                for chunk_id, distance in zip(result["ids"][0], result["distances"][0])]
