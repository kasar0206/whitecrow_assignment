"""Checks the Chroma vector store setup (decision D10).

All tests use a temporary directory; the real ``data/chroma`` is never touched.

Run:  pytest tests/test_chroma.py -v
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

from app.config import PROJECT_ROOT, Settings
from app.retrieval.vector_store import (
    EmbeddingModelMismatchError,
    get_client,
    get_or_create_collection,
    reset_collection,
)

DIM = 384


def _unit(index: int, dim: int = DIM) -> list[float]:
    """A one-hot unit vector: easy to reason about nearest neighbours."""
    vector = [0.0] * dim
    vector[index] = 1.0
    return vector


@pytest.fixture
def client(tmp_path):
    return get_client(path=tmp_path / "chroma")


@pytest.fixture
def collection(client):
    return get_or_create_collection(client, name="test_collection")


def test_collection_uses_cosine_and_records_embedding_model(collection, settings):
    assert collection.configuration["hnsw"]["space"] == "cosine"
    assert collection.metadata["embedding_model"] == settings.embedding_model_id
    assert collection.metadata["embedding_dimension"] == settings.embedding_dimension


def test_add_and_query_nearest_neighbour(collection):
    collection.add(
        ids=["a", "b", "c"],
        embeddings=[_unit(0), _unit(1), _unit(2)],
        documents=["doc a", "doc b", "doc c"],
        metadatas=[{"doc_id": "ai_100_1", "page_pdf": 1}] * 3,
    )
    result = collection.query(query_embeddings=[_unit(1)], n_results=1)
    assert result["ids"] == [["b"]]
    assert result["documents"] == [["doc b"]]
    assert result["distances"][0][0] == pytest.approx(0.0, abs=1e-5)


def test_metadata_filter(collection):
    collection.add(
        ids=["rmf", "gai"],
        embeddings=[_unit(0), _unit(1)],
        documents=["rmf text", "genai text"],
        metadatas=[{"doc_id": "ai_100_1"}, {"doc_id": "ai_600_1"}],
    )
    # Query is closest to "rmf", but the filter must restrict results to the GenAI doc.
    result = collection.query(
        query_embeddings=[_unit(0)], n_results=2, where={"doc_id": "ai_600_1"}
    )
    assert result["ids"] == [["gai"]]


def test_get_by_metadata_for_exact_id_lookup(collection):
    """Decision D13 (exact-ID lookup) relies on fetching by metadata, no vectors."""
    collection.add(
        ids=["x1", "x2"],
        embeddings=[_unit(0), _unit(1)],
        documents=["GV-1.3-004 ...", "MP-2.3-001 ..."],
        metadatas=[{"primary_id": "GV-1.3-004"}, {"primary_id": "MP-2.3-001"}],
    )
    result = collection.get(where={"primary_id": "MP-2.3-001"})
    assert result["ids"] == ["x2"]


def test_rejects_text_without_vectors(collection):
    """No default embedding function: Chroma must never embed text itself."""
    with pytest.raises(ValueError, match="embedding function"):
        collection.add(ids=["t"], documents=["text without a vector"])
    with pytest.raises(ValueError, match="embedding function"):
        collection.query(query_texts=["a text query"], n_results=1)


def test_rejects_wrong_dimension(collection):
    collection.add(ids=["ok"], embeddings=[_unit(0)], documents=["ok"])
    with pytest.raises(Exception, match="dimension"):
        collection.add(ids=["bad"], embeddings=[[0.1, 0.2]], documents=["bad"])


def test_data_persists_across_processes(tmp_path):
    """A fresh Python process must see what this process wrote."""
    path = tmp_path / "persist"
    collection = get_or_create_collection(get_client(path=path), name="persist_test")
    collection.add(ids=["p1", "p2"], embeddings=[_unit(0), _unit(1)], documents=["one", "two"])

    code = textwrap.dedent(
        f"""
        from pathlib import Path
        from app.retrieval.vector_store import get_client, get_or_create_collection
        col = get_or_create_collection(get_client(path=Path({str(path)!r})), name="persist_test")
        print(col.count())
        """
    )
    output = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=PROJECT_ROOT,
    )
    assert output.stdout.strip().splitlines()[-1] == "2"


def test_mismatched_embedding_model_is_refused(client):
    get_or_create_collection(client, name="mismatch_test")
    other = Settings(embedding_model_id="some-org/other-model", embedding_dimension=768)
    with pytest.raises(EmbeddingModelMismatchError):
        get_or_create_collection(client, name="mismatch_test", settings=other)


def test_reset_collection_empties_it(client):
    collection = get_or_create_collection(client, name="reset_test")
    collection.add(ids=["r1"], embeddings=[_unit(0)], documents=["r"])
    assert reset_collection(client, name="reset_test").count() == 0


def test_reset_works_when_collection_does_not_exist(client):
    assert reset_collection(client, name="never_created").count() == 0


def test_end_to_end_with_real_embeddings(client, embedder):
    """BGE vectors in Chroma: a natural-language query finds the right passage."""
    passages = {
        "core": "The AI RMF Core is composed of four functions: GOVERN, MAP, MEASURE, and MANAGE.",
        "privacy": "Privacy-enhanced AI systems safeguard human autonomy, identity, and dignity.",
        "cbrn": "GAI could ease access to information about chemical, biological, radiological, or nuclear weapons.",
    }
    collection = get_or_create_collection(client, name="e2e_test")
    collection.add(
        ids=list(passages),
        embeddings=embedder.embed_documents(list(passages.values())),
        documents=list(passages.values()),
    )
    result = collection.query(
        query_embeddings=[embedder.embed_query("What are the functions of the AI RMF core?")],
        n_results=1,
    )
    assert result["ids"] == [["core"]]
