"""Retrieval components and the hybrid retriever (decisions D11–D13, D15).

Pure-logic tests use small hand-made chunks; integration tests use the real
index built by `python -m app.ingest`.

Run:  pytest tests/test_retrieval.py -v
"""

from __future__ import annotations

import json

import pytest

from app.config import Settings
from app.ingest.models import Chunk
from app.retrieval.bm25 import BM25Index, tokenize
from app.retrieval.id_lookup import IdIndex, extract_ids
from app.retrieval.retriever import (
    IndexOutOfSyncError,
    RetrievedChunk,
    load_retriever,
    relevant_chunks,
)
from eval.run_retrieval_eval import Question, first_relevant_rank, is_relevant


def make_chunk(chunk_id: str, text: str, ids: str = "", **fields) -> Chunk:
    defaults = dict(doc_id="ai_600_1", doc_name="Doc", chunk_type="text", section_id="1",
                    section_title="1 S", section_path="1 S", page_pdf=1, page_label="1",
                    page_end_pdf=1, page_end_label="1")
    defaults.update(fields)
    return Chunk(chunk_id=chunk_id, text=text, ids=ids, **defaults)


# --------------------------------------------------------------------------- tokenizer and BM25


def test_tokenize_keeps_nist_ids_and_drops_stopwords():
    tokens = tokenize("What does GV-1.3-004 say about MAP 1.5 and section 1.2.1?")
    assert "gv-1.3-004" in tokens
    assert "1.5" in tokens and "1.2.1" in tokens
    assert "what" not in tokens and "and" not in tokens


def test_tokenize_folds_ligatures():
    assert tokenize("conﬁguration") == ["configuration"]


def test_bm25_finds_exact_id_and_ignores_unrelated_chunks():
    chunks = [
        make_chunk("c1", "GV-1.3-004: Obtain input from stakeholder communities."),
        make_chunk("c2", "Environmental impacts of training large models."),
        make_chunk("c3", "Confabulation is the production of false content."),
    ]
    results = BM25Index(chunks).search("GV-1.3-004", k=3)
    assert [chunk_id for chunk_id, _ in results] == ["c1"]


def test_bm25_query_without_known_terms_returns_nothing():
    index = BM25Index([make_chunk("c1", "risk management"), make_chunk("c2", "content provenance")])
    assert index.search("the and of", k=5) == []


# --------------------------------------------------------------------------- ID lookup (D13)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("What does GV-1.3-004 recommend?", ["GV-1.3-004"]),
        ("explain gv-1.3-004 and map 1.5", ["GV-1.3-004", "MAP 1.5"]),
        ("Tell me about GOVERN 1", ["GOVERN 1"]),
        ("Compare Measure 2.10 with MANAGE 4.3", ["MEASURE 2.10", "MANAGE 4.3"]),
        ("How do we map the risks of AI?", []),
        ("MAP 1.5 and MAP 1.5 again", ["MAP 1.5"]),
    ],
)
def test_extract_ids(query, expected):
    assert extract_ids(query) == expected


def test_id_index_lookup():
    chunks = [
        make_chunk("rmf", "...", ids="GOVERN 1, GOVERN 1.1, GOVERN 1.2", doc_id="ai_100_1"),
        make_chunk("gai", "...", ids="GOVERN 1.1, GV-1.1-001"),
    ]
    index = IdIndex(chunks)
    assert [c.chunk_id for c in index.lookup(["GOVERN 1.1"])] == ["rmf", "gai"]
    assert [c.chunk_id for c in index.lookup(["GV-1.1-001", "GOVERN 1"])] == ["gai", "rmf"]
    assert index.lookup(["GV-9.9-999"]) == []


# --------------------------------------------------------------------------- relevance check (D15)


def test_relevant_chunks_rule():
    results = [
        RetrievedChunk(make_chunk("a", "x"), 0.02, "id_lookup"),  # exact ID: always relevant
        RetrievedChunk(make_chunk("b", "x"), 0.90, "hybrid"),
        RetrievedChunk(make_chunk("c", "x"), 0.05, "hybrid"),
    ]
    assert [r.chunk.chunk_id for r in relevant_chunks(results, 0.1)] == ["a", "b"]


# --------------------------------------------------------------------------- evaluation helpers


def test_eval_rules_match_as_documented():
    chunk = make_chunk("c", "Governance is a cross-cutting function.", ids="GOVERN 1, GOVERN 1.1",
                       doc_id="ai_100_1", section_id="5.1", figure_no=0)
    question = Question("q", "concept", "?", ({"doc": "ai_100_1", "section": "5.1"},))
    assert is_relevant(question, chunk)
    assert not is_relevant(Question("q", "id", "?", ({"ids": "GOVERN 1.2"},)), chunk)
    assert is_relevant(Question("q", "concept", "?", ({"doc": "ai_100_1", "contains": "CROSS-CUTTING"},)), chunk)
    assert first_relevant_rank(question, [make_chunk("x", "y"), chunk]) == 2
    with pytest.raises(ValueError):
        is_relevant(Question("q", "concept", "?", ({"page": 3},)), chunk)


# --------------------------------------------------------------------------- integration: real index


@pytest.fixture(scope="session")
def retriever(settings):
    try:
        return load_retriever(settings)
    except (FileNotFoundError, IndexOutOfSyncError) as exc:
        pytest.fail(f"{exc} (run: python -m app.ingest)", pytrace=False)


def test_exact_id_lookup_comes_first(retriever):
    results = retriever.retrieve("What does suggested action GV-1.3-004 recommend?")
    assert results[0].via == "id_lookup"
    assert "GV-1.3-004" in results[0].chunk.ids
    assert len(results) == 5  # remaining slots filled by hybrid search
    assert all(r.via == "hybrid" for r in results[1:])


def test_unknown_id_falls_back_to_hybrid_search(retriever):
    results = retriever.retrieve("What does GV-9.9-999 recommend?")
    assert results and all(r.via == "hybrid" for r in results)


def test_results_are_unique_sorted_and_limited(retriever, settings):
    results = retriever.retrieve("How does the AI RMF describe risk tolerance?")
    assert len(results) == settings.retrieval_top_k
    assert len({r.chunk.chunk_id for r in results}) == len(results)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_cross_cutting_question_finds_governance_passage(retriever, settings):
    results = retriever.retrieve("Which of the four AI RMF functions is cross-cutting?")
    top = results[0]
    assert top.chunk.doc_id == "ai_100_1" and "cross-cutting" in top.chunk.text.lower()
    assert top.score >= settings.relevance_threshold


def test_out_of_scope_question_has_no_relevant_chunks(retriever, settings):
    results = retriever.retrieve("How do I bake sourdough bread at home?")
    assert results  # retrieval always returns something...
    assert relevant_chunks(results, settings.relevance_threshold) == []  # ...but nothing passes the check


def test_out_of_sync_index_is_detected(tmp_path, embedder):
    """chunks.jsonl and Chroma disagree (here: Chroma is empty) -> clear error."""
    settings = Settings(data_dir=tmp_path)
    chunk = make_chunk("only", "text")
    settings.chunks_path.write_text(json.dumps(chunk.__dict__) + "\n", encoding="utf-8")
    with pytest.raises(IndexOutOfSyncError, match="app.ingest"):
        load_retriever(settings)
