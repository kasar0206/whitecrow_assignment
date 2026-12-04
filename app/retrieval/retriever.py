"""Hybrid retriever: the single entry point the LangGraph workflow calls.

    query ─┬─ IDs in the query? ── exact-ID lookup (D13) ──────────────┐
           └─ BM25 top-20 ─┐                                           │
              dense top-20 ┴─ RRF (D11) → top-20 → cross-encoder (D12) ┴→ top-k

Exact-ID matches come first; the remaining slots are filled by hybrid search,
so a question that names an ID *and* asks something broader still gets context.

Every result carries its reranker score in [0, 1]; ``relevant_chunks`` applies
the relevance threshold (D15).
"""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings, get_settings
from app.ingest.index import load_chunks
from app.ingest.models import Chunk
from app.retrieval.bm25 import BM25Index
from app.retrieval.dense import DenseIndex
from app.retrieval.embedder import Embedder
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.id_lookup import IdIndex, extract_ids
from app.retrieval.rerank import Reranker
from app.retrieval.vector_store import get_client, get_or_create_collection


class IndexOutOfSyncError(RuntimeError):
    """Chroma and chunks.jsonl do not contain the same chunks."""


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float  # cross-encoder relevance in [0, 1]; 0.0 when reranking is off
    via: str  # "id_lookup" | "hybrid"
    bm25_rank: int | None = None  # 1-based rank in each retriever (None = not in its top-N)
    dense_rank: int | None = None
    rrf_score: float = 0.0


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        bm25: BM25Index,
        dense: DenseIndex,
        reranker: Reranker,
        settings: Settings,
    ) -> None:
        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self._bm25 = bm25
        self._dense = dense
        self._reranker = reranker
        self._ids = IdIndex(chunks)
        self._settings = settings

    @property
    def bm25(self) -> BM25Index:
        return self._bm25

    @property
    def dense(self) -> DenseIndex:
        return self._dense

    def get_chunk(self, chunk_id: str) -> Chunk:
        return self._chunks[chunk_id]

    def fused_candidates(self, query: str) -> list[RetrievedChunk]:
        """BM25 + dense, fused by RRF; best first, not reranked."""
        n = self._settings.retrieval_candidates_per_retriever
        bm25_ids = [chunk_id for chunk_id, _ in self._bm25.search(query, n)]
        dense_ids = [chunk_id for chunk_id, _ in self._dense.search(query, n)]
        bm25_rank = {chunk_id: rank for rank, chunk_id in enumerate(bm25_ids, start=1)}
        dense_rank = {chunk_id: rank for rank, chunk_id in enumerate(dense_ids, start=1)}
        fused = reciprocal_rank_fusion([bm25_ids, dense_ids], k=self._settings.rrf_k)
        return [
            RetrievedChunk(self._chunks[chunk_id], 0.0, "hybrid",
                           bm25_rank.get(chunk_id), dense_rank.get(chunk_id), rrf_score)
            for chunk_id, rrf_score in fused
        ]

    def _rerank(self, query: str, results: list[RetrievedChunk]) -> list[RetrievedChunk]:
        scores = self._reranker.score(query, [r.chunk.text for r in results])
        rescored = [
            RetrievedChunk(r.chunk, score, r.via, r.bm25_rank, r.dense_rank, r.rrf_score)
            for r, score in zip(results, scores)
        ]
        return sorted(rescored, key=lambda r: r.score, reverse=True)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        rerank: bool = True,
        use_id_lookup: bool = True,
    ) -> list[RetrievedChunk]:
        """Best ``top_k`` chunks for ``query``. ``rerank``/``use_id_lookup`` exist for evaluation."""
        top_k = top_k or self._settings.retrieval_top_k

        id_hits: list[RetrievedChunk] = []
        if use_id_lookup:
            id_hits = [RetrievedChunk(chunk, 0.0, "id_lookup")
                       for chunk in self._ids.lookup(extract_ids(query))]

        taken = {r.chunk.chunk_id for r in id_hits}
        hybrid = [r for r in self.fused_candidates(query) if r.chunk.chunk_id not in taken]
        hybrid = hybrid[: self._settings.retrieval_rerank_candidates]

        if rerank:
            id_hits = self._rerank(query, id_hits) if id_hits else []
            hybrid = self._rerank(query, hybrid) if hybrid else []
        return (id_hits + hybrid)[:top_k]


def passes_relevance(via: str, score: float, threshold: float) -> bool:
    """The relevance rule (D15): exact-ID matches always count; others need score ≥ threshold."""
    return via == "id_lookup" or score >= threshold


def relevant_chunks(results: list[RetrievedChunk], threshold: float) -> list[RetrievedChunk]:
    return [r for r in results if passes_relevance(r.via, r.score, threshold)]


def load_retriever(settings: Settings | None = None) -> HybridRetriever:
    """Load chunks, models and indexes; verify that Chroma matches chunks.jsonl."""
    settings = settings or get_settings()
    chunks = load_chunks(settings.chunks_path)
    embedder = Embedder(settings=settings)
    collection = get_or_create_collection(get_client(settings=settings), settings=settings)

    stored_ids = set(collection.get(include=[])["ids"])
    if stored_ids != {chunk.chunk_id for chunk in chunks}:
        raise IndexOutOfSyncError(
            f"Chroma has {len(stored_ids)} chunks but chunks.jsonl has {len(chunks)} "
            "(or their IDs differ). Run: python -m app.ingest"
        )
    return HybridRetriever(
        chunks=chunks,
        bm25=BM25Index(chunks),
        dense=DenseIndex(collection, embedder),
        reranker=Reranker(settings=settings),
        settings=settings,
    )
