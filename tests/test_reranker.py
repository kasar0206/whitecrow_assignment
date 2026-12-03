"""Checks that the locally downloaded cross-encoder reranker works as expected.

Passages are written in the format chunks will actually be indexed in: with a
``[document > section]`` header in front (decision D4). The last test records
why that header matters.

Run:  pytest tests/test_reranker.py -v
Needs: python -m scripts.download_reranker
"""

from __future__ import annotations

import pytest

from app.retrieval.rerank import Reranker, RerankerModelNotFoundError

QUERY = "Which AI RMF function is cross-cutting?"

_ANSWER_TEXT = (
    "Governance is designed to be a cross-cutting function to inform and be "
    "infused throughout the other three functions."
)
_RELATED_TEXT = "The AI RMF Core is composed of four functions: GOVERN, MAP, MEASURE, and MANAGE."

RELEVANT = f"[NIST AI RMF 1.0 > 5. AI RMF Core > Fig. 5] {_ANSWER_TEXT}"
RELATED = f"[NIST AI RMF 1.0 > 5. AI RMF Core] {_RELATED_TEXT}"
OFF_TOPIC_NIST = (
    "[NIST AI 600-1 > 2.5 Environmental Impacts] Training, maintaining, and operating "
    "GAI systems are resource-intensive activities with large energy footprints."
)
UNRELATED = "The recipe calls for two cups of flour, one egg and a pinch of salt."


def test_model_files_are_in_project_directory(settings):
    model_dir = settings.reranker_model_dir
    assert (model_dir / "config.json").is_file(), f"missing model in {model_dir}"
    assert (model_dir / "model.safetensors").is_file() or (
        model_dir / "pytorch_model.bin"
    ).is_file(), "missing model weights"
    assert (model_dir / "download_manifest.json").is_file()


def test_missing_model_gives_actionable_error(tmp_path):
    with pytest.raises(RerankerModelNotFoundError, match="download_reranker"):
        Reranker(model_dir=tmp_path)


def test_scores_are_probabilities(reranker):
    scores = reranker.score(QUERY, [RELEVANT, RELATED, UNRELATED])
    assert len(scores) == 3
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_answering_passage_scores_highest(reranker):
    relevant, related, off_topic, unrelated = reranker.score(
        QUERY, [RELEVANT, RELATED, OFF_TOPIC_NIST, UNRELATED]
    )
    assert relevant > related > max(off_topic, unrelated)


def test_irrelevant_passages_fall_below_any_sensible_threshold(reranker):
    """The relevance check (D15) relies on a wide gap between relevant and irrelevant."""
    relevant, off_topic, unrelated = reranker.score(
        QUERY, [RELEVANT, OFF_TOPIC_NIST, UNRELATED]
    )
    assert relevant > 0.5
    assert off_topic < 0.05
    assert unrelated < 0.05


def test_rerank_orders_items_and_respects_top_k(reranker):
    items = [
        {"id": "c1", "text": UNRELATED},
        {"id": "c2", "text": RELEVANT},
        {"id": "c3", "text": RELATED},
    ]
    ranked = reranker.rerank(QUERY, items, text_of=lambda item: item["text"], top_k=2)
    assert [item["id"] for item, _ in ranked] == ["c2", "c3"]
    assert ranked[0][1] >= ranked[1][1]


def test_empty_candidates(reranker):
    assert reranker.score(QUERY, []) == []
    assert reranker.rerank(QUERY, []) == []


def test_contextual_header_improves_relevance(reranker):
    """Evidence for decision D4: without the header, the answering passage
    (which never says "AI RMF") ranks BELOW a merely related one.
    The header fixes this."""
    bare_answer, bare_related = reranker.score(QUERY, [_ANSWER_TEXT, _RELATED_TEXT])
    with_header_answer, with_header_related = reranker.score(QUERY, [RELEVANT, RELATED])
    assert bare_answer < bare_related  # the problem
    assert with_header_answer > with_header_related  # the fix
