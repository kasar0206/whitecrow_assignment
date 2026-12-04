"""The ingestion steps, chained: parse -> sections -> chunks."""

from __future__ import annotations

from app.config import DOCUMENTS, Settings
from app.ingest.chunk import CountTokens, build_chunks
from app.ingest.models import Chunk
from app.ingest.parse import parse_document
from app.ingest.sections import locate_sections


def build_all_chunks(settings: Settings, count_tokens: CountTokens) -> list[Chunk]:
    """Parse every knowledge-base PDF and return all chunks (figures are saved to disk)."""
    chunks: list[Chunk] = []
    for doc in DOCUMENTS:
        pdf_path = settings.raw_docs_dir / doc.filename
        if not pdf_path.is_file():
            raise FileNotFoundError(f"{pdf_path} not found. Run: python -m scripts.download_documents")
        parsed = parse_document(doc, pdf_path, settings.figures_dir)
        sections = locate_sections(parsed)
        chunks.extend(build_chunks(parsed, sections, count_tokens, settings))
    return chunks
