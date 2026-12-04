"""Part 2: answering a question — the LangGraph workflow.

    START → contextualize_and_route ─┬─ smalltalk    → respond_direct → END
                                     ├─ out_of_scope → decline → END
                                     └─ rag → retrieve → grade_context ─┬─ relevant → generate → validate_citations ─┬─ cited → END
                                                 ↑                      │                                            └─ no valid citation ─┐
                                                 │                      ├─ weak, retries left → rewrite_query ─┐                           │
                                                 └──────────────────────┼──────────────────────────────────────┘                           │
                                                                        └─ weak, no retries → insufficient_context → END ←─────────────────┘

This file, top to bottom: 1. state  2. citations  3. nodes  4. edges  5. building the graph.
LLM calls per question: 2 on the normal path (route + generate), +1 per query rewrite.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from config import PROJECT_ROOT, Settings, get_settings
from data_preparation import Chunk
from llm import (
    DECLINE_REPLY,
    KNOWLEDGE_BASE,
    SMALLTALK_REPLY,
    Route,
    build_generation_messages,
    build_rewrite_messages,
    build_router_messages,
    create_llm_models,
    figure_images,
)
from retrieval import load_search_index, passes_relevance, retrieve as search

MERMAID_PATH = PROJECT_ROOT / "docs" / "graph.mmd"


# =========================================================================== 1. state
#
# The state holds plain data only (chunk IDs, scores, strings), never model objects:
# the checkpointer saves it after every node. `messages` is the conversation
# and is kept across turns; every other field is reset at the start of each turn.


class RetrievedRef(TypedDict):
    chunk_id: str
    score: float  # reranker score in [0, 1]
    via: str  # "id_lookup" | "hybrid"


class Source(TypedDict):
    label: str  # "C1", "C2", ...: the marker used in the answer
    chunk_id: str
    citation: str  # e.g. "NIST AI RMF 1.0 (NIST AI 100-1) — 5. AI RMF Core > Figure 5, p. 20 (PDF p. 25)"
    image_path: str  # linked figure image, "" if none


class TraceEntry(TypedDict):
    node: str
    detail: str


class GraphState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # whole conversation (saved)
    question: str  # the latest message, as typed
    standalone_question: str  # rewritten to be self-contained
    route: Route
    query_attempts: list[str]  # every search query tried this turn
    retry_count: int  # query rewrites this turn (max: max_query_rewrites)
    retrieved: list[RetrievedRef]  # last search, best first
    relevant: list[RetrievedRef]  # the part that passed the relevance check
    draft_answer: str  # LLM answer before citation checking
    cited_labels: list[str]  # labels the LLM says it used
    answer: str  # final answer shown to the user
    sources: list[Source]  # checked sources for `answer`
    trace: list[TraceEntry]  # what happened this turn (shown with --debug)


# =========================================================================== 2. citations
#
# The LLM sees each passage as [C1], [C2], ... and returns the labels it used.
# Code checks them: a label that was not in the context is removed (from the list
# AND the text), and sources are written from chunk metadata, never by the LLM.

_INLINE_LABEL = re.compile(r"\[(C\d+)\]")
_BRACKETS = str.maketrans({"【": "[", "】": "]", "［": "[", "］": "]"})  # gpt-oss sometimes writes 【C1】


@dataclass(frozen=True)
class CitationCheck:
    answer: str  # answer with invalid labels removed
    valid_labels: list[str]  # in first-use order
    dropped_labels: list[str]  # made-up labels


def label_context(chunks: list[Chunk]) -> list[tuple[str, Chunk]]:
    return [(f"C{i}", chunk) for i, chunk in enumerate(chunks, start=1)]


def check_citations(answer: str, cited_labels: list[str], known_labels: set[str]) -> CitationCheck:
    answer = answer.translate(_BRACKETS)
    cited = list(dict.fromkeys([*_INLINE_LABEL.findall(answer), *(label.strip("[] ") for label in cited_labels)]))
    cleaned = _INLINE_LABEL.sub(lambda m: m.group(0) if m.group(1) in known_labels else "", answer)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    valid = [label for label in cited if label in known_labels]
    dropped = [label for label in cited if label not in known_labels]
    return CitationCheck(cleaned, valid, dropped)


def format_citation(chunk: Chunk) -> str:
    """e.g. 'NIST AI RMF 1.0 (NIST AI 100-1) — 5. AI RMF Core > Figure 5, p. 20 (PDF p. 25)'."""
    where = chunk.section_title
    if chunk.chunk_type == "figure":
        where += f" > Figure {chunk.figure_no}"
    elif chunk.chunk_type in ("core_table", "action_table") and chunk.ids:
        where += f" > {chunk.ids.split(',')[0].strip()}"
    if chunk.page_end_pdf != chunk.page_pdf:
        pages = f"pp. {chunk.page_label}–{chunk.page_end_label} (PDF pp. {chunk.page_pdf}–{chunk.page_end_pdf})"
    else:
        pages = f"p. {chunk.page_label} (PDF p. {chunk.page_pdf})"
    return f"{chunk.doc_name} — {where}, {pages}"


# =========================================================================== 3. nodes
#
# Each node is a function: it takes the state and returns only the fields it changes.
# What a node needs besides the state (search index, LLM models, settings) is given
# to it once, in build_graph.


def _trace(state: GraphState, node: str, detail: str) -> list[TraceEntry]:
    return [*state.get("trace", []), {"node": node, "detail": detail}]


def _labelled(index: dict, refs: list[RetrievedRef]) -> list[tuple[str, Chunk]]:
    return label_context([index["chunks"][ref["chunk_id"]] for ref in refs])


def _reply(state: GraphState, node: str, text: str, detail: str) -> dict:
    return {"answer": text, "sources": [], "messages": [AIMessage(text)], "trace": _trace(state, node, detail)}


def contextualize_and_route(state: GraphState, models: dict, settings: Settings) -> dict:
    """Make follow-ups self-contained and decide whether to search."""
    messages = state["messages"]
    if not messages or not isinstance(messages[-1], HumanMessage):
        raise ValueError("Each turn must start with a user message")
    question = str(messages[-1].content).strip()
    decision = models["router"].invoke(build_router_messages(
        messages[:-1], question, settings.history_turns, settings.history_message_max_chars))
    standalone = decision.standalone_question.strip() or question
    # First node of the turn: reset every per-turn field (the checkpointer keeps the last turn's values).
    return {"question": question, "standalone_question": standalone, "route": decision.route,
            "query_attempts": [standalone], "retry_count": 0, "retrieved": [], "relevant": [],
            "draft_answer": "", "cited_labels": [], "answer": "", "sources": [],
            "trace": [{"node": "contextualize_and_route",
                       "detail": f"route={decision.route}; standalone question={standalone!r}"}]}


def retrieve(state: GraphState, index: dict) -> dict:
    query = state["query_attempts"][-1]
    refs: list[RetrievedRef] = [{"chunk_id": r.chunk.chunk_id, "score": round(r.score, 4), "via": r.via}
                                for r in search(index, query)]
    summary = ", ".join(f"{r['chunk_id']}={r['score']:.3f}{' (id)' if r['via'] == 'id_lookup' else ''}"
                        for r in refs)
    return {"retrieved": refs, "trace": _trace(state, "retrieve", f"query={query!r} -> {summary}")}


def grade_context(state: GraphState, settings: Settings) -> dict:
    """Relevance check: keep chunks whose reranker score passes the threshold."""
    threshold = settings.relevance_threshold
    relevant = [r for r in state["retrieved"] if passes_relevance(r["via"], r["score"], threshold)]
    detail = f"{len(relevant)}/{len(state['retrieved'])} chunks passed threshold {threshold}"
    return {"relevant": relevant, "trace": _trace(state, "grade_context", detail)}


def rewrite_query(state: GraphState, models: dict) -> dict:
    """Ask the LLM for a different search query, then search again (at most max_query_rewrites times)."""
    attempts = state["query_attempts"]
    result = models["rewriter"].invoke(build_rewrite_messages(state["standalone_question"], attempts))
    query = result.query.strip() or state["standalone_question"]
    return {"query_attempts": [*attempts, query], "retry_count": state["retry_count"] + 1,
            "trace": _trace(state, "rewrite_query", f"attempt {state['retry_count'] + 1}: {query!r}")}


def generate(state: GraphState, index: dict, models: dict, settings: Settings) -> dict:
    labelled = _labelled(index, state["relevant"])
    images = figure_images(labelled, settings.llm_max_images) if settings.llm_vision_enabled else []
    result = models["generator"].invoke(build_generation_messages(state["standalone_question"], labelled, images))
    detail = f"{len(labelled)} passages, {len(images)} figure images; cited {result.cited_ids}"
    return {"draft_answer": result.answer, "cited_labels": result.cited_ids,
            "trace": _trace(state, "generate", detail)}


def validate_citations(state: GraphState, index: dict) -> dict:
    """Drop made-up citations; build sources from metadata. An answer with no valid
    citation left is not grounded: it is not shown, and the next edge goes to insufficient_context."""
    labelled = dict(_labelled(index, state["relevant"]))
    check = check_citations(state["draft_answer"], state["cited_labels"], set(labelled))
    sources: list[Source] = [{"label": label, "chunk_id": labelled[label].chunk_id,
                              "citation": format_citation(labelled[label]),
                              "image_path": labelled[label].image_path} for label in check.valid_labels]
    detail = f"valid={check.valid_labels}; dropped={check.dropped_labels}"
    if not sources:
        return {"trace": _trace(state, "validate_citations", detail + " -> no valid citation, not grounded")}
    return {"answer": check.answer, "sources": sources, "messages": [AIMessage(check.answer)],
            "trace": _trace(state, "validate_citations", detail)}


def insufficient_context(state: GraphState, index: dict) -> dict:
    """Honest answer: nothing relevant found, or the passages did not support an answer."""
    closest = [index["chunks"][r["chunk_id"]] for r in state["retrieved"][:3]]
    text = f"I could not find information to answer this in the {KNOWLEDGE_BASE}, so I will not answer from general knowledge."
    if closest:
        text += "\n\nThe closest passages I found (they do not answer the question):\n" + "\n".join(
            f"- {format_citation(chunk)}" for chunk in closest)
    text += "\n\nYou could rephrase the question or ask about a related topic in these documents."
    if state["relevant"]:
        detail = "the relevant passages did not support an answer (no valid citation)"
    else:
        detail = f"no relevant chunks after {state['retry_count']} rewrite(s): {state['query_attempts']}"
    return _reply(state, "insufficient_context", text, detail)


def respond_direct(state: GraphState) -> dict:
    return _reply(state, "respond_direct", SMALLTALK_REPLY, "small talk: canned reply, no retrieval")


def decline(state: GraphState) -> dict:
    return _reply(state, "decline", DECLINE_REPLY, "out of scope: no retrieval")


# =========================================================================== 4. edges (the decisions)


def route_after_contextualize(state: GraphState) -> Literal["retrieve", "respond_direct", "decline"]:
    """Search only for questions about the documents."""
    return {"rag": "retrieve", "smalltalk": "respond_direct", "out_of_scope": "decline"}[state["route"]]


def make_route_after_grading(max_rewrites: int):
    """Relevant context → answer; otherwise rewrite and search again, at most ``max_rewrites`` times."""

    def route_after_grading(state: GraphState) -> Literal["generate", "rewrite_query", "insufficient_context"]:
        if state["relevant"]:
            return "generate"
        return "rewrite_query" if state["retry_count"] < max_rewrites else "insufficient_context"

    return route_after_grading


def route_after_validation(state: GraphState) -> Literal["answered", "insufficient_context"]:
    """Grounding rule: only an answer with at least one valid citation is returned."""
    return "answered" if state["sources"] else "insufficient_context"


# =========================================================================== 5. building the graph


def build_graph(index: dict | None, models: dict | None, settings: Settings, checkpointer=None):
    graph = StateGraph(GraphState)
    graph.add_node("contextualize_and_route", partial(contextualize_and_route, models=models, settings=settings))
    graph.add_node("respond_direct", respond_direct)
    graph.add_node("decline", decline)
    graph.add_node("retrieve", partial(retrieve, index=index))
    graph.add_node("grade_context", partial(grade_context, settings=settings))
    graph.add_node("rewrite_query", partial(rewrite_query, models=models))
    graph.add_node("generate", partial(generate, index=index, models=models, settings=settings))
    graph.add_node("validate_citations", partial(validate_citations, index=index))
    graph.add_node("insufficient_context", partial(insufficient_context, index=index))

    graph.add_edge(START, "contextualize_and_route")
    graph.add_conditional_edges("contextualize_and_route", route_after_contextualize,
                                {"retrieve": "retrieve", "respond_direct": "respond_direct", "decline": "decline"})
    graph.add_edge("retrieve", "grade_context")
    graph.add_conditional_edges("grade_context", make_route_after_grading(settings.max_query_rewrites),
                                {"generate": "generate", "rewrite_query": "rewrite_query",
                                 "insufficient_context": "insufficient_context"})
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", "validate_citations")
    graph.add_conditional_edges("validate_citations", route_after_validation,
                                {"answered": END, "insufficient_context": "insufficient_context"})
    for terminal in ("insufficient_context", "respond_direct", "decline"):
        graph.add_edge(terminal, END)
    return graph.compile(checkpointer=checkpointer)


def open_memory(path: Path) -> SqliteSaver:
    """Conversation memory on disk, so threads survive restarts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


def create_app(settings: Settings | None = None):
    """The real app: Groq LLM models + hybrid search + SQLite memory."""
    settings = settings or get_settings()
    models = create_llm_models(settings)  # first, so a missing API key fails before the local models load
    index = load_search_index(settings)
    return build_graph(index, models, settings, checkpointer=open_memory(settings.checkpoint_path))


def ask(app, question: str, thread_id: str) -> GraphState:
    """Run one turn of the conversation ``thread_id``; returns the final state."""
    return app.invoke({"messages": [HumanMessage(question)]}, config={"configurable": {"thread_id": thread_id}})


def mermaid_diagram() -> str:
    """The graph drawn from the code (no models loaded)."""
    return build_graph(index=None, models=None, settings=get_settings()).get_graph().draw_mermaid()
