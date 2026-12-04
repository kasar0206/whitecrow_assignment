"""Graph state.

Design: the state holds only plain data (strings, numbers, chunk IDs), never
model objects or full chunks. The checkpointer saves the state after every node,
so small, JSON-like state keeps the conversation store light and safe to reload.
Chunk text is looked up from the retriever when a node needs it.

``messages`` is the conversation, kept across turns by the checkpointer (D18).
Every other field is per-turn and is reset by the first node of each turn.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

Route = Literal["rag", "smalltalk", "out_of_scope"]


class RetrievedRef(TypedDict):
    chunk_id: str
    score: float  # reranker score in [0, 1]
    via: str  # "id_lookup" | "hybrid"


class Source(TypedDict):
    label: str  # "C1", "C2", ...: the marker used in the answer text
    chunk_id: str
    citation: str  # e.g. "NIST AI RMF 1.0 (NIST AI 100-1) — 5. AI RMF Core > Figure 5, p. 20 (PDF p. 25)"
    image_path: str  # linked figure image (D5), "" if none


class TraceEntry(TypedDict):
    node: str
    detail: str


class GraphState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # whole conversation (persisted)
    question: str  # the user's latest message, as typed
    standalone_question: str  # rewritten to be self-contained (follow-ups resolved)
    route: Route
    query_attempts: list[str]  # every search query tried this turn (standalone question first)
    retry_count: int  # number of query rewrites this turn (capped by max_query_rewrites)
    retrieved: list[RetrievedRef]  # last retrieval, best first
    relevant: list[RetrievedRef]  # the part of `retrieved` that passed the relevance check
    draft_answer: str  # raw LLM answer, before citation validation
    cited_labels: list[str]  # labels the LLM says it used
    answer: str  # final answer text shown to the user
    sources: list[Source]  # verified sources for `answer`
    trace: list[TraceEntry]  # what happened this turn (shown with --debug)
