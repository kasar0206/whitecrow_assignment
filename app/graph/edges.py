"""Conditional edges: the graph's decision points (decisions D14, D16)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from app.graph.state import GraphState

AfterRouting = Literal["retrieve", "respond_direct", "decline"]
AfterGrading = Literal["generate", "rewrite_query", "insufficient_context"]
AfterValidation = Literal["answered", "insufficient_context"]


def route_after_contextualize(state: GraphState) -> AfterRouting:
    """When retrieval should take place: only for questions about the documents."""
    return {"rag": "retrieve", "smalltalk": "respond_direct", "out_of_scope": "decline"}[state["route"]]


def make_route_after_grading(max_rewrites: int) -> Callable[[GraphState], AfterGrading]:
    """Relevant context -> answer; otherwise rewrite and retry, at most ``max_rewrites`` times."""

    def route_after_grading(state: GraphState) -> AfterGrading:
        if state["relevant"]:
            return "generate"
        if state["retry_count"] < max_rewrites:
            return "rewrite_query"
        return "insufficient_context"

    return route_after_grading


def route_after_validation(state: GraphState) -> AfterValidation:
    """Only an answer backed by at least one valid citation is returned (grounding rule)."""
    return "answered" if state["sources"] else "insufficient_context"
