"""Cross-encoder reranker (decision D12).

A cross-encoder reads (query, passage) *together*, so it judges relevance far
better than comparing two independently computed embeddings. It is too slow to
run over the whole corpus, so it only re-scores the fused top candidates.

Scores are passed through a sigmoid, giving values in [0, 1]. That makes the
relevance threshold used by the grading step (decision D15) easy to reason about.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeVar

import torch
from sentence_transformers import CrossEncoder

from app.config import Settings, get_settings

T = TypeVar("T")


class RerankerModelNotFoundError(FileNotFoundError):
    """Raised when the reranker has not been downloaded yet."""


class Reranker:
    def __init__(
        self,
        model_dir: Path | None = None,
        device: str = "cpu",
        settings: Settings | None = None,
    ) -> None:
        settings = settings or get_settings()
        self.model_dir = Path(model_dir or settings.reranker_model_dir)

        if not (self.model_dir / "config.json").is_file():
            raise RerankerModelNotFoundError(
                f"Reranker model not found in '{self.model_dir}'. "
                "Run: python -m scripts.download_reranker"
            )

        self._model = CrossEncoder(
            str(self.model_dir), device=device, local_files_only=True
        )
        self._activation = torch.nn.Sigmoid()

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance score in [0, 1] for each passage, in input order."""
        if not passages:
            return []
        scores = self._model.predict(
            [(query, passage) for passage in passages],
            activation_fn=self._activation,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]

    def rerank(
        self,
        query: str,
        items: Sequence[T],
        text_of: Callable[[T], str] = str,
        top_k: int | None = None,
    ) -> list[tuple[T, float]]:
        """Return ``(item, score)`` pairs sorted by descending relevance."""
        scores = self.score(query, [text_of(item) for item in items])
        ranked = sorted(zip(items, scores), key=lambda pair: pair[1], reverse=True)
        return ranked if top_k is None else ranked[:top_k]
