"""Reciprocal Rank Fusion (decision D11).

    score(d) = sum over rankings r of  1 / (k + rank_r(d))

RRF uses only ranks, so the two very different score scales (BM25 scores vs
cosine similarities) never need to be normalised against each other. A chunk
ranked well by both retrievers rises to the top. Because the result reflects rank,
not relevance, it cannot be thresholded; the reranker provides that score (D12).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked lists of IDs (best first) into one ``(id, score)`` list, best first."""
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] += 1.0 / (k + rank)
    # Ties are broken by ID so the order is deterministic.
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
