"""Keyword search with BM25 (decision D11).

Built in memory from ``data/chunks.jsonl`` when the app starts (~190 chunks,
milliseconds), so there is no separate index file to keep in sync.

The tokenizer keeps NIST identifiers whole ("gv-1.3-004", "1.2.1"): exact IDs
are exactly what keyword search is good at and dense embeddings are not.
"""

from __future__ import annotations

import re
import unicodedata

from rank_bm25 import BM25Okapi

from app.ingest.models import Chunk

# GenAI action IDs first, then words/numbers with optional dotted parts ("1.2.1").
_TOKEN = re.compile(r"[a-z]{2}-\d+\.\d+-\d{3}|[a-z0-9]+(?:\.\d+)*")

# A small list: BM25's IDF already down-weights common words; these add only noise.
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how in is it its of on or "
    "should that the their this to was what when which who why will with".split()
)


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    return [token for token in _TOKEN.findall(text) if token not in _STOPWORDS]


class BM25Index:
    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("BM25Index needs at least one chunk")
        self._ids = [chunk.chunk_id for chunk in chunks]
        self._bm25 = BM25Okapi([tokenize(chunk.text) for chunk in chunks])

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Top-k ``(chunk_id, score)``, best first. Chunks sharing no term are excluded."""
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(self._ids[i], float(scores[i])) for i in ranked[:k] if scores[i] > 0]
