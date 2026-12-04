"""Reciprocal Rank Fusion (decision D11).

Run:  pytest tests/test_fusion.py -v
"""

from __future__ import annotations

import pytest

from app.retrieval.fusion import reciprocal_rank_fusion


def test_scores_follow_the_formula():
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 62)


def test_agreement_beats_a_single_first_place():
    """'b' is 2nd in both lists; 'a' is 1st in one list only."""
    fused = reciprocal_rank_fusion([["a", "b"], ["c", "b"]], k=60)
    assert fused[0][0] == "b"


def test_items_from_only_one_list_are_kept():
    fused = [item for item, _ in reciprocal_rank_fusion([["a"], ["b"]])]
    assert sorted(fused) == ["a", "b"]


def test_ties_are_broken_deterministically():
    first = reciprocal_rank_fusion([["x", "y"], ["y", "x"]])
    second = reciprocal_rank_fusion([["y", "x"], ["x", "y"]])
    assert first == second
    assert [item for item, _ in first] == ["x", "y"]


def test_empty_inputs():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_k_must_be_positive():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)
