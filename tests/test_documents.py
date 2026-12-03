"""Checks that both knowledge-base PDFs were downloaded and are valid.

Run:  pytest tests/test_documents.py -v
Needs: python -m scripts.download_documents
"""

from __future__ import annotations

import pymupdf
import pytest

from app.config import DOCUMENTS


@pytest.mark.parametrize("doc", DOCUMENTS, ids=lambda d: d.doc_id)
def test_document_downloaded_and_valid(doc, settings):
    path = settings.raw_docs_dir / doc.filename
    assert path.is_file(), f"{path} missing. Run: python -m scripts.download_documents"
    assert path.read_bytes()[:5] == b"%PDF-"
    with pymupdf.open(path) as pdf:
        assert pdf.page_count == doc.expected_pages
        assert len(pdf[5].get_text().strip()) > 100, "page text should be extractable"
