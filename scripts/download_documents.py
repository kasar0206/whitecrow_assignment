"""Download the two NIST PDFs that form the knowledge base into ``data/raw``.

Usage (from the project root):
    python -m scripts.download_documents [--force]

Each file is written to a temporary name first and moved into place only after
it has been checked to be a real PDF with the expected page count, so a broken
or partial download never looks like a valid document.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pymupdf
import requests

from app.config import DOCUMENTS, SourceDocument, get_settings

USER_AGENT = "nist-ai-rmf-rag-assignment/0.1 (+python-requests)"
TIMEOUT_SECONDS = 60


def _validate_pdf(path: Path, doc: SourceDocument) -> int:
    with path.open("rb") as handle:
        if handle.read(5) != b"%PDF-":
            raise ValueError(f"{path.name} is not a PDF (the server may have returned an HTML page).")
    with pymupdf.open(path) as pdf:
        pages = pdf.page_count
    if pages != doc.expected_pages:
        raise ValueError(
            f"{path.name} has {pages} pages, expected {doc.expected_pages}. "
            "NIST may have published a new revision; check before updating config."
        )
    return pages


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_document(doc: SourceDocument, target_dir: Path, force: bool = False) -> Path:
    target = target_dir / doc.filename
    if target.is_file() and not force:
        pages = _validate_pdf(target, doc)
        print(f"[skip] {doc.filename} already present ({pages} pages). Use --force to re-download.")
        return target

    tmp = target.with_suffix(".part")
    print(f"[download] {doc.url}")
    with requests.get(
        doc.url, stream=True, timeout=TIMEOUT_SECONDS, headers={"User-Agent": USER_AGENT}
    ) as response:
        response.raise_for_status()
        with tmp.open("wb") as handle:
            for block in response.iter_content(chunk_size=1 << 16):
                handle.write(block)

    try:
        pages = _validate_pdf(tmp, doc)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(target)
    print(f"[done] {doc.filename}: {pages} pages, sha256={_sha256(target)[:16]}...")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()

    target_dir = get_settings().raw_docs_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    for doc in DOCUMENTS:
        download_document(doc, target_dir, force=args.force)


if __name__ == "__main__":
    main()
