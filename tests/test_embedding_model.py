"""Checks that the locally downloaded BGE embedding model works as the app expects.

Run:  pytest tests/test_embedding_model.py -v
Needs: python -m scripts.download_embedding_model
"""

from __future__ import annotations

import numpy as np
import pytest

from app.retrieval.embedder import Embedder, EmbeddingModelNotFoundError

RMF_QUERY = "What are the four core functions of the NIST AI RMF?"
RMF_PASSAGE = (
    "The Core is composed of four functions: GOVERN, MAP, MEASURE, and MANAGE. "
    "Each of these high-level functions is broken down into categories and subcategories."
)
RELATED_PASSAGE = (
    "Governance is designed to be a cross-cutting function to inform and be "
    "infused throughout the other three functions."
)
UNRELATED_PASSAGE = (
    "Photosynthesis converts light energy into chemical energy stored in glucose "
    "inside the chloroplasts of plant cells."
)


def _cos(a: list[float], b: list[float]) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_model_files_are_in_project_directory(settings):
    model_dir = settings.embedding_model_dir
    assert (model_dir / "modules.json").is_file(), f"missing model in {model_dir}"
    assert (model_dir / "model.safetensors").is_file() or (
        model_dir / "pytorch_model.bin"
    ).is_file(), "missing model weights"
    assert (model_dir / "download_manifest.json").is_file()


def test_missing_model_gives_actionable_error(tmp_path):
    with pytest.raises(EmbeddingModelNotFoundError, match="download_embedding_model"):
        Embedder(model_dir=tmp_path)


def test_dimension_and_sequence_length(embedder, settings):
    assert embedder.dimension == settings.embedding_dimension == 384
    assert embedder.max_seq_length == 512


def test_document_embeddings_shape_and_normalisation(embedder):
    vectors = embedder.embed_documents([RMF_PASSAGE, UNRELATED_PASSAGE])
    assert len(vectors) == 2
    for vector in vectors:
        assert len(vector) == 384
        assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-4)


def test_empty_input_returns_empty_list(embedder):
    assert embedder.embed_documents([]) == []


def test_embeddings_are_deterministic(embedder):
    first = embedder.embed_documents([RMF_PASSAGE])[0]
    second = embedder.embed_documents([RMF_PASSAGE])[0]
    assert np.allclose(first, second, atol=1e-5)


def test_query_is_closer_to_relevant_passage(embedder):
    query = embedder.embed_query(RMF_QUERY)
    relevant, related, unrelated = embedder.embed_documents(
        [RMF_PASSAGE, RELATED_PASSAGE, UNRELATED_PASSAGE]
    )
    assert _cos(query, relevant) > _cos(query, related) > _cos(query, unrelated)
    assert _cos(query, relevant) - _cos(query, unrelated) > 0.15


def test_query_instruction_is_applied(embedder):
    """embed_query must differ from embedding the same text as a passage."""
    as_query = embedder.embed_query(RMF_QUERY)
    as_passage = embedder.embed_documents([RMF_QUERY])[0]
    assert _cos(as_query, as_passage) < 0.9999


def test_token_counting(embedder):
    assert embedder.count_tokens("GOVERN") >= 3  # [CLS] + token(s) + [SEP]
    long_text = "risk " * 1000
    assert embedder.count_tokens(long_text) > embedder.max_seq_length
