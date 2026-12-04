"""Graph nodes. Each takes the state and returns only the fields it changes.

LLM calls per question: 2 on the normal path (route + generate), +1 per query
rewrite (at most ``max_query_rewrites``). Small talk and out-of-scope questions
use canned replies: 1 LLM call, no retrieval.
"""

from __future__ import annotations

from typing import Protocol

from langchain_core.messages import AIMessage, HumanMessage

from app.citations import check_citations, format_citation, label_context
from app.config import Settings
from app.graph.llm import LLMService
from app.graph.prompts import (
    DECLINE_REPLY,
    KNOWLEDGE_BASE,
    SMALLTALK_REPLY,
    build_generation_messages,
    build_rewrite_messages,
    build_router_messages,
    figure_images,
)
from app.graph.state import GraphState, RetrievedRef, Source, TraceEntry
from app.ingest.models import Chunk
from app.retrieval.retriever import RetrievedChunk, passes_relevance


class Retriever(Protocol):
    def retrieve(self, query: str) -> list[RetrievedChunk]: ...

    def get_chunk(self, chunk_id: str) -> Chunk: ...


def _trace(state: GraphState, node: str, detail: str) -> list[TraceEntry]:
    return [*state.get("trace", []), {"node": node, "detail": detail}]


class GraphNodes:
    def __init__(self, retriever: Retriever, llm: LLMService, settings: Settings) -> None:
        self._retriever = retriever
        self._llm = llm
        self._settings = settings

    # ------------------------------------------------------------------ helpers

    def _labelled(self, refs: list[RetrievedRef]) -> list[tuple[str, Chunk]]:
        return label_context([self._retriever.get_chunk(ref["chunk_id"]) for ref in refs])

    @staticmethod
    def _reply(state: GraphState, node: str, text: str, detail: str) -> dict:
        return {
            "answer": text,
            "sources": [],
            "messages": [AIMessage(text)],
            "trace": _trace(state, node, detail),
        }

    # ------------------------------------------------------------------ nodes

    def contextualize_and_route(self, state: GraphState) -> dict:
        """Resolve follow-ups into a standalone question and decide whether to retrieve (D16, D18)."""
        messages = state["messages"]
        if not messages or not isinstance(messages[-1], HumanMessage):
            raise ValueError("Each turn must start with a user message")
        question = str(messages[-1].content).strip()
        decision = self._llm.route(build_router_messages(
            messages[:-1], question,
            self._settings.history_turns, self._settings.history_message_max_chars,
        ))
        standalone = decision.standalone_question.strip() or question
        # First node of the turn: reset every per-turn field (the checkpointer keeps the last turn's values).
        return {
            "question": question,
            "standalone_question": standalone,
            "route": decision.route,
            "query_attempts": [standalone],
            "retry_count": 0,
            "retrieved": [],
            "relevant": [],
            "draft_answer": "",
            "cited_labels": [],
            "answer": "",
            "sources": [],
            "trace": [{"node": "contextualize_and_route",
                       "detail": f"route={decision.route}; standalone question={standalone!r}"}],
        }

    def retrieve(self, state: GraphState) -> dict:
        query = state["query_attempts"][-1]
        results = self._retriever.retrieve(query)
        refs: list[RetrievedRef] = [
            {"chunk_id": r.chunk.chunk_id, "score": round(r.score, 4), "via": r.via} for r in results
        ]
        summary = ", ".join(f"{r['chunk_id']}={r['score']:.3f}{' (id)' if r['via'] == 'id_lookup' else ''}"
                            for r in refs)
        return {"retrieved": refs, "trace": _trace(state, "retrieve", f"query={query!r} -> {summary}")}

    def grade_context(self, state: GraphState) -> dict:
        """Relevance check (D15): keep chunks whose reranker score passes the threshold."""
        threshold = self._settings.relevance_threshold
        relevant = [r for r in state["retrieved"] if passes_relevance(r["via"], r["score"], threshold)]
        detail = f"{len(relevant)}/{len(state['retrieved'])} chunks passed threshold {threshold}"
        return {"relevant": relevant, "trace": _trace(state, "grade_context", detail)}

    def rewrite_query(self, state: GraphState) -> dict:
        """Ask the LLM for a different search query, then retrieve again (bounded loop)."""
        attempts = state["query_attempts"]
        result = self._llm.rewrite(build_rewrite_messages(state["standalone_question"], attempts))
        query = result.query.strip() or state["standalone_question"]
        return {
            "query_attempts": [*attempts, query],
            "retry_count": state["retry_count"] + 1,
            "trace": _trace(state, "rewrite_query", f"attempt {state['retry_count'] + 1}: {query!r}"),
        }

    def generate(self, state: GraphState) -> dict:
        labelled = self._labelled(state["relevant"])
        images = (figure_images(labelled, self._settings.llm_max_images)
                  if self._settings.llm_vision_enabled else [])
        result = self._llm.generate(build_generation_messages(state["standalone_question"], labelled, images))
        detail = f"{len(labelled)} passages, {len(images)} figure images; cited {result.cited_ids}"
        return {
            "draft_answer": result.answer,
            "cited_labels": result.cited_ids,
            "trace": _trace(state, "generate", detail),
        }

    def validate_citations(self, state: GraphState) -> dict:
        """Drop citations that were not in the context; build sources from metadata (D17).

        An answer left with no valid citation is not grounded: it is not added to the
        conversation, and the next edge sends the turn to ``insufficient_context`` (D16).
        """
        labelled = dict(self._labelled(state["relevant"]))
        check = check_citations(state["draft_answer"], state["cited_labels"], set(labelled))
        sources: list[Source] = [
            {"label": label, "chunk_id": labelled[label].chunk_id,
             "citation": format_citation(labelled[label]), "image_path": labelled[label].image_path}
            for label in check.valid_labels
        ]
        detail = f"valid={check.valid_labels}; dropped={check.dropped_labels}"
        if not sources:
            return {"trace": _trace(state, "validate_citations", detail + " -> no valid citation, not grounded")}
        return {
            "answer": check.answer,
            "sources": sources,
            "messages": [AIMessage(check.answer)],
            "trace": _trace(state, "validate_citations", detail),
        }

    def insufficient_context(self, state: GraphState) -> dict:
        """Honest fallback (D16): no relevant passages were found even after rewriting the
        query, or the passages found did not support an answer (no valid citation)."""
        closest = [self._retriever.get_chunk(r["chunk_id"]) for r in state["retrieved"][:3]]
        text = (f"I could not find information to answer this in the {KNOWLEDGE_BASE}, "
                "so I will not answer from general knowledge.")
        if closest:
            text += "\n\nThe closest passages I found (they do not answer the question):\n" + "\n".join(
                f"- {format_citation(chunk)}" for chunk in closest)
        text += "\n\nYou could rephrase the question or ask about a related topic in these documents."
        if state["relevant"]:
            detail = "the relevant passages did not support an answer (no valid citation)"
        else:
            detail = f"no relevant chunks after {state['retry_count']} rewrite(s): {state['query_attempts']}"
        return self._reply(state, "insufficient_context", text, detail)

    def respond_direct(self, state: GraphState) -> dict:
        return self._reply(state, "respond_direct", SMALLTALK_REPLY, "small talk: canned reply, no retrieval")

    def decline(self, state: GraphState) -> dict:
        return self._reply(state, "decline", DECLINE_REPLY, "out of scope: no retrieval")
