"""Run the full ingestion: python -m app.ingest

Prerequisites (Phase 1):
    python -m scripts.download_documents
    python -m scripts.download_embedding_model
"""

from __future__ import annotations

import logging
from collections import Counter

from rich.console import Console
from rich.table import Table

from app.config import get_settings
from app.ingest.index import index_chunks, save_chunks
from app.ingest.pipeline import build_all_chunks
from app.retrieval.embedder import Embedder


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    console = Console()
    settings = get_settings()

    with console.status("Loading embedding model..."):
        embedder = Embedder(settings=settings)
    with console.status("Parsing PDFs and building chunks..."):
        chunks = build_all_chunks(settings, embedder.count_tokens)
    save_chunks(chunks, settings.chunks_path)
    with console.status(f"Embedding {len(chunks)} chunks into Chroma..."):
        stored = index_chunks(chunks, embedder, settings)

    token_counts = [embedder.count_tokens(c.text) for c in chunks]
    over_limit = sum(t > embedder.max_seq_length for t in token_counts)

    table = Table(title="Ingestion summary")
    table.add_column("Document")
    for chunk_type in ("text", "core_table", "action_table", "figure"):
        table.add_column(chunk_type, justify="right")
    table.add_column("total", justify="right")
    by_doc: dict[str, Counter] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.doc_name, Counter())[chunk.chunk_type] += 1
    for doc_name, counts in by_doc.items():
        table.add_row(doc_name, *(str(counts[t]) for t in ("text", "core_table", "action_table", "figure")),
                      str(sum(counts.values())))
    console.print(table)
    console.print(
        f"Tokens per chunk: min {min(token_counts)}, max {max(token_counts)} "
        f"(model limit {embedder.max_seq_length}; over limit: {over_limit})"
    )
    console.print(f"Chroma records: {stored}  ->  {settings.chroma_dir}")
    console.print(f"Chunks file   : {settings.chunks_path}")
    console.print(f"Figures       : {settings.figures_dir}")
    if over_limit:
        raise SystemExit(f"{over_limit} chunk(s) exceed the embedding model limit")


if __name__ == "__main__":
    main()
