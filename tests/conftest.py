"""Shared fixtures. Models and PDFs are loaded once per test session (the slow part)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.config import DOCUMENTS, Settings, get_settings
from app.ingest.chunk import build_chunks
from app.ingest.models import Chunk, ParsedDocument, Section
from app.ingest.parse import parse_document
from app.ingest.sections import locate_sections
from app.retrieval.embedder import Embedder, EmbeddingModelNotFoundError
from app.retrieval.rerank import Reranker, RerankerModelNotFoundError


@dataclass
class IngestedDoc:
    parsed: ParsedDocument
    sections: list[Section]
    chunks: list[Chunk]


@pytest.fixture(scope="session")
def ingested(embedder, settings, tmp_path_factory) -> dict[str, IngestedDoc]:
    """Both PDFs parsed and chunked (figures go to a temp dir; no Chroma writes)."""
    figures_dir = tmp_path_factory.mktemp("figures")
    result = {}
    for doc in DOCUMENTS:
        pdf_path = settings.raw_docs_dir / doc.filename
        if not pdf_path.is_file():
            pytest.fail(f"{pdf_path} missing. Run: python -m scripts.download_documents", pytrace=False)
        parsed = parse_document(doc, pdf_path, figures_dir)
        sections = locate_sections(parsed)
        result[doc.doc_id] = IngestedDoc(parsed, sections, build_chunks(parsed, sections, embedder.count_tokens, settings))
    return result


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
