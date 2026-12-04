"""Assemble the LangGraph workflow (decision D14) and its conversation memory (D18).

    START → contextualize_and_route ─┬─ smalltalk    → respond_direct → END
                                     ├─ out_of_scope → decline → END
                                     └─ rag → retrieve → grade_context ─┬─ relevant → generate → validate_citations ─┬─ cited → END
                                                 ↑                      │                                            └─ no valid citation ─┐
                                                 │                      ├─ weak, retries left → rewrite_query ─┐                           │
                                                 └──────────────────────┼──────────────────────────────────────┘                           │
                                                                        └─ weak, no retries → insufficient_context → END ←─────────────────┘

Print the diagram generated from the code:  python -m app.graph.build
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.config import PROJECT_ROOT, Settings, get_settings
from app.graph.edges import make_route_after_grading, route_after_contextualize, route_after_validation
from app.graph.llm import ChatLLMService, LLMService
from app.graph.nodes import GraphNodes, Retriever
from app.graph.state import GraphState
from app.retrieval.retriever import load_retriever

MERMAID_PATH = PROJECT_ROOT / "docs" / "graph.mmd"


def build_graph(
    retriever: Retriever,
    llm: LLMService,
    settings: Settings,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    nodes = GraphNodes(retriever, llm, settings)
    graph = StateGraph(GraphState)

    graph.add_node("contextualize_and_route", nodes.contextualize_and_route)
    graph.add_node("respond_direct", nodes.respond_direct)
    graph.add_node("decline", nodes.decline)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("grade_context", nodes.grade_context)
    graph.add_node("rewrite_query", nodes.rewrite_query)
    graph.add_node("generate", nodes.generate)
    graph.add_node("validate_citations", nodes.validate_citations)
    graph.add_node("insufficient_context", nodes.insufficient_context)

    graph.add_edge(START, "contextualize_and_route")
    graph.add_conditional_edges(
        "contextualize_and_route",
        route_after_contextualize,
        {"retrieve": "retrieve", "respond_direct": "respond_direct", "decline": "decline"},
    )
    graph.add_edge("retrieve", "grade_context")
    graph.add_conditional_edges(
        "grade_context",
        make_route_after_grading(settings.max_query_rewrites),
        {"generate": "generate", "rewrite_query": "rewrite_query",
         "insufficient_context": "insufficient_context"},
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", "validate_citations")
    graph.add_conditional_edges(
        "validate_citations",
        route_after_validation,
        {"answered": END, "insufficient_context": "insufficient_context"},
    )
    for terminal in ("insufficient_context", "respond_direct", "decline"):
        graph.add_edge(terminal, END)

    return graph.compile(checkpointer=checkpointer)


def open_checkpointer(path: Path) -> SqliteSaver:
    """Conversation memory on disk: threads survive restarts (D18)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


def create_app(settings: Settings | None = None) -> CompiledStateGraph:
    """The real application: hybrid retriever + Groq models + SQLite memory."""
    settings = settings or get_settings()
    llm = ChatLLMService(settings)  # first: a missing API key fails before the models load
    return build_graph(
        retriever=load_retriever(settings),
        llm=llm,
        settings=settings,
        checkpointer=open_checkpointer(settings.checkpoint_path),
    )


def ask(app: CompiledStateGraph, question: str, thread_id: str) -> GraphState:
    """Run one conversational turn in the given thread and return the final state."""
    return app.invoke(
        {"messages": [HumanMessage(question)]},
        config={"configurable": {"thread_id": thread_id}},
    )


def mermaid_diagram() -> str:
    """The graph structure as Mermaid, generated from the code (no models loaded)."""
    return build_graph(retriever=None, llm=None, settings=get_settings()).get_graph().draw_mermaid()  # type: ignore[arg-type]


if __name__ == "__main__":
    diagram = mermaid_diagram()
    MERMAID_PATH.parent.mkdir(parents=True, exist_ok=True)
    MERMAID_PATH.write_text(diagram, encoding="utf-8")
    print(diagram)
    print(f"Written: {MERMAID_PATH}")
