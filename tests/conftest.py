"""Shared fixtures. Models are loaded once per test session (loading is the slow part)."""

from __future__ import annotations

import pytest

from app.config import Settings, get_settings
from app.retrieval.embedder import Embedder, EmbeddingModelNotFoundError
from app.retrieval.rerank import Reranker, RerankerModelNotFoundError


@pytest.fixture(scope="session")
def settings() -> Settings:
    return get_settings()


@pytest.fixture(scope="session")
def embedder() -> Embedder:
    try:
        return Embedder()
    except EmbeddingModelNotFoundError as exc:
        pytest.fail(str(exc), pytrace=False)


@pytest.fixture(scope="session")
def reranker() -> Reranker:
    try:
        return Reranker()
    except RerankerModelNotFoundError as exc:
        pytest.fail(str(exc), pytrace=False)
