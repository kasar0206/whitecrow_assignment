"""LangGraph workflow tests (Phase 4): every path, with a scripted LLM and retriever.

No network calls and no models are loaded: the LLM and retriever are fakes that
implement the same small interfaces the real ones do (``LLMService``, ``Retriever``).
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from app.config import Settings, get_settings
from app.graph.build import ask, build_graph, mermaid_diagram, open_checkpointer
from app.graph.llm import GeneratedAnswer, RouteDecision
from app.llm_factory import LLMConfigurationError, create_chat_model, with_fallback

from tests.fakes import FUNCTIONS, GOVERN, WEAK, FakeLLM, FakeRetriever, make_chunk, rag


@pytest.fixture
def make_app(settings: Settings) -> Callable:
    def _make(retriever: FakeRetriever, llm: FakeLLM, **overrides):
        test_settings = settings.model_copy(update={"max_query_rewrites": 2, "relevance_threshold": 0.1,
                                                    "llm_vision_enabled": False, **overrides})
        return build_graph(retriever, llm, test_settings, checkpointer=InMemorySaver())
    return _make


def nodes_run(state) -> list[str]:
    return [entry["node"] for entry in state["trace"]]


# --------------------------------------------------------------------------- structure


def test_graph_has_planned_nodes_and_edges():
    diagram = mermaid_diagram()
    for node in ("contextualize_and_route", "respond_direct", "decline", "retrieve", "grade_context",
                 "rewrite_query", "generate", "validate_citations", "insufficient_context"):
        assert node in diagram
    for edge in ("rewrite_query --> retrieve", "retrieve --> grade_context", "generate --> validate_citations",
                 "validate_citations -.-> insufficient_context"):
        assert edge in diagram


# --------------------------------------------------------------------------- routing (when to retrieve)


@pytest.mark.parametrize(("route", "node"), [("smalltalk", "respond_direct"), ("out_of_scope", "decline")])
def test_non_rag_routes_never_retrieve(make_app, route, node):
    retriever = FakeRetriever({})
    llm = FakeLLM([RouteDecision(route=route, standalone_question="hi")])
    state = ask(make_app(retriever, llm), "hi", "t1")
    assert nodes_run(state) == ["contextualize_and_route", node]
    assert retriever.queries == []
    assert llm.count("generate") == 0
    assert state["sources"] == []
    assert isinstance(state["messages"][-1], AIMessage)


# --------------------------------------------------------------------------- answer path + citations


def test_relevant_context_is_answered_with_verified_sources(make_app):
    q = "What are the four functions of the AI RMF?"
    retriever = FakeRetriever({q: [(FUNCTIONS, 0.98, "hybrid"), (WEAK, 0.01, "hybrid")]})
    llm = FakeLLM([rag(q)], answers=[GeneratedAnswer(answer="GOVERN, MAP, MEASURE and MANAGE [C1].",
                                                     cited_ids=["C1"])])
    state = ask(make_app(retriever, llm), q, "t1")

    assert nodes_run(state) == ["contextualize_and_route", "retrieve", "grade_context", "generate",
                                "validate_citations"]
    assert [r["chunk_id"] for r in state["relevant"]] == [FUNCTIONS.chunk_id]  # weak chunk filtered out
    assert state["answer"] == "GOVERN, MAP, MEASURE and MANAGE [C1]."
    assert [s["chunk_id"] for s in state["sources"]] == [FUNCTIONS.chunk_id]
    assert state["sources"][0]["citation"] == "NIST AI RMF 1.0 (NIST AI 100-1) — 5. AI RMF Core, p. 20 (PDF p. 25)"
    # the generator saw only the relevant passage, under its label
    prompt = str(llm.calls[-1][1][-1].content)
    assert "[C1] (page 20)" in prompt and WEAK.text not in prompt


def test_hallucinated_citation_is_removed(make_app):
    q = "What are the four functions?"
    retriever = FakeRetriever({q: [(FUNCTIONS, 0.9, "hybrid")]})
    llm = FakeLLM([rag(q)], answers=[GeneratedAnswer(answer="Four functions [C1][C7].", cited_ids=["C1", "C7"])])
    state = ask(make_app(retriever, llm), q, "t1")
    assert state["answer"] == "Four functions [C1]."
    assert [s["label"] for s in state["sources"]] == ["C1"]
    assert "dropped=['C7']" in state["trace"][-1]["detail"]


@pytest.mark.parametrize(
    "draft",
    [
        GeneratedAnswer(answer="The documents do not state this.", cited_ids=[]),  # honest, uncited
        GeneratedAnswer(answer="It is 3e-4.", cited_ids=[]),  # general knowledge, uncited
        GeneratedAnswer(answer="It is 3e-4 [C9].", cited_ids=["C9"]),  # only a made-up citation
    ],
)
def test_answer_without_valid_citation_is_not_returned(make_app, draft):
    """Grounding rule (D16): an answer must keep at least one valid citation."""
    q = "What learning rate does NIST recommend?"
    retriever = FakeRetriever({q: [(FUNCTIONS, 0.7, "hybrid")]})
    state = ask(make_app(retriever, FakeLLM([rag(q)], answers=[draft])), q, "t1")

    assert nodes_run(state)[-3:] == ["generate", "validate_citations", "insufficient_context"]
    assert state["answer"].startswith("I could not find information")
    assert "3e-4" not in state["answer"] and state["sources"] == []
    assert [type(m) for m in state["messages"]] == [HumanMessage, AIMessage]  # the draft never reaches history
    assert "did not support an answer" in state["trace"][-1]["detail"]
    assert "5. AI RMF Core, p. 20 (PDF p. 25)" in state["answer"]  # closest passage listed


def test_full_width_citation_brackets_are_normalised(make_app):
    """Seen live: gpt-oss writes 【C1】 instead of [C1]."""
    q = "What are the four functions?"
    retriever = FakeRetriever({q: [(FUNCTIONS, 0.9, "hybrid")]})
    llm = FakeLLM([rag(q)], answers=[GeneratedAnswer(answer="Four functions【C1】【C9】.", cited_ids=["C1"])])
    state = ask(make_app(retriever, llm), q, "t1")
    assert state["answer"] == "Four functions[C1]."
    assert [s["label"] for s in state["sources"]] == ["C1"]


def test_id_lookup_hit_passes_relevance_even_with_low_score(make_app):
    q = "What does GOVERN 1.1 say?"
    retriever = FakeRetriever({q: [(GOVERN, 0.02, "id_lookup")]})
    llm = FakeLLM([rag(q)], answers=[GeneratedAnswer(answer="It says ... [C1]", cited_ids=["C1"])])
    state = ask(make_app(retriever, llm), q, "t1")
    assert "generate" in nodes_run(state)
    assert state["relevant"][0]["via"] == "id_lookup"


# --------------------------------------------------------------------------- insufficient context (bounded loop)


def test_weak_retrieval_is_rewritten_then_answered(make_app):
    q, better = "how do I stop bad outputs?", "GAI risk management suggested actions"
    retriever = FakeRetriever({q: [(WEAK, 0.01, "hybrid")], better: [(FUNCTIONS, 0.7, "hybrid")]})
    llm = FakeLLM([rag(q)], rewrites=[better], answers=[GeneratedAnswer(answer="... [C1]", cited_ids=["C1"])])
    state = ask(make_app(retriever, llm), q, "t1")

    assert retriever.queries == [q, better]
    assert state["query_attempts"] == [q, better]
    assert state["retry_count"] == 1
    assert nodes_run(state)[1:] == ["retrieve", "grade_context", "rewrite_query", "retrieve", "grade_context",
                                    "generate", "validate_citations"]
    assert "Queries already tried:\n- " + q in str(llm.calls[1][1][-1].content)


def test_loop_stops_after_max_rewrites_with_honest_answer(make_app):
    q = "What is the capital of Atlantis?"
    retriever = FakeRetriever({q: [(WEAK, 0.001, "hybrid")], "r1": [(WEAK, 0.002, "hybrid")], "r2": []})
    llm = FakeLLM([rag(q)], rewrites=["r1", "r2"])
    state = ask(make_app(retriever, llm), q, "t1")

    assert retriever.queries == [q, "r1", "r2"]  # 1 search + exactly 2 rewrites
    assert llm.count("rewrite") == 2 and llm.count("generate") == 0
    assert nodes_run(state)[-1] == "insufficient_context"
    assert state["answer"].startswith("I could not find information")
    assert state["sources"] == []


def test_insufficient_answer_lists_closest_passages(make_app):
    q = "unanswerable"
    retriever = FakeRetriever({q: [(WEAK, 0.05, "hybrid")]})
    state = ask(make_app(retriever, FakeLLM([rag(q)]), max_query_rewrites=0), q, "t1")
    assert "Appendix" not in state["answer"]  # chunk text is not shown, only its citation
    assert "5. AI RMF Core, p. 20 (PDF p. 25)" in state["answer"]


# --------------------------------------------------------------------------- conversation (follow-ups)


def test_follow_up_uses_history_of_the_same_thread(make_app):
    q1, q2 = "What are the four functions of the AI RMF?", "Which one is cross-cutting?"
    standalone = "Which of the four AI RMF functions is cross-cutting?"
    retriever = FakeRetriever({q1: [(FUNCTIONS, 0.95, "hybrid")], standalone: [(GOVERN, 0.9, "hybrid")]})
    llm = FakeLLM(
        [rag(q1), rag(standalone)],
        answers=[GeneratedAnswer(answer="GOVERN, MAP, MEASURE, MANAGE [C1].", cited_ids=["C1"]),
                 GeneratedAnswer(answer="GOVERN is cross-cutting [C1].", cited_ids=["C1"])],
    )
    app = make_app(retriever, llm)
    ask(app, q1, "conv")
    state = ask(app, q2, "conv")

    router_input = str(llm.calls[2][1][-1].content)  # second turn's route call
    assert "User: " + q1 in router_input and "Assistant: GOVERN, MAP, MEASURE, MANAGE [C1]." in router_input
    assert retriever.queries[-1] == standalone  # retrieval used the resolved question
    assert state["question"] == q2 and state["standalone_question"] == standalone
    assert [type(m) for m in state["messages"]] == [HumanMessage, AIMessage, HumanMessage, AIMessage]
    assert state["sources"][0]["chunk_id"] == GOVERN.chunk_id


def test_threads_are_isolated(make_app):
    llm = FakeLLM([RouteDecision(route="smalltalk", standalone_question="hi")] * 2)
    app = make_app(FakeRetriever({}), llm)
    ask(app, "hello from A", "thread-a")
    ask(app, "hello from B", "thread-b")
    assert "(no earlier messages)" in str(llm.calls[1][1][-1].content)
    assert "hello from A" not in str(llm.calls[1][1][-1].content)


def test_per_turn_fields_are_reset(make_app):
    q = "What are the functions?"
    retriever = FakeRetriever({q: [(FUNCTIONS, 0.9, "hybrid")]})
    llm = FakeLLM([rag(q), RouteDecision(route="smalltalk", standalone_question="thanks")],
                  answers=[GeneratedAnswer(answer="... [C1]", cited_ids=["C1"])])
    app = make_app(retriever, llm)
    ask(app, q, "t")
    state = ask(app, "thanks", "t")
    assert state["retrieved"] == [] and state["relevant"] == [] and state["sources"] == []
    assert state["query_attempts"] == ["thanks"] and state["cited_labels"] == []
    assert nodes_run(state) == ["contextualize_and_route", "respond_direct"]


def test_router_history_is_trimmed(make_app):
    llm = FakeLLM([RouteDecision(route="smalltalk", standalone_question="x")] * 4)
    app = make_app(FakeRetriever({}), llm, history_turns=1, history_message_max_chars=20)
    for i in range(3):
        ask(app, f"message number {i} " + "x" * 50, "t")
    ask(app, "last", "t")
    router_input = str(llm.calls[-1][1][-1].content)
    assert "message number 2" in router_input and "message number 1" not in router_input  # only the last turn
    assert "…" in router_input  # long messages truncated


def test_sqlite_memory_survives_restart(settings, tmp_path):
    db = tmp_path / "checkpoints.sqlite"
    first = build_graph(FakeRetriever({}), FakeLLM([RouteDecision(route="smalltalk", standalone_question="hi")]),
                        settings, checkpointer=open_checkpointer(db))
    ask(first, "remember me", "persist")

    llm = FakeLLM([RouteDecision(route="smalltalk", standalone_question="again")])
    second = build_graph(FakeRetriever({}), llm, settings, checkpointer=open_checkpointer(db))  # "restart"
    state = ask(second, "again", "persist")
    assert len(state["messages"]) == 4
    assert "User: remember me" in str(llm.calls[0][1][-1].content)


# --------------------------------------------------------------------------- vision path (D6)


def _figure_case(tmp_path, n_figures: int):
    figures = []
    for i in range(1, n_figures + 1):
        image = tmp_path / f"fig{i}.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        figures.append(make_chunk(f"ai_100_1-p0{i}-c01", f"Figure {i}: caption", "figure", str(image), i))
    q = "Show the figures"
    return q, FakeRetriever({q: [(f, 0.9, "hybrid") for f in figures]})


def _image_parts(llm: FakeLLM) -> list[dict]:
    content = llm.calls[-1][1][-1].content
    return [p for p in content if isinstance(p, dict) and p.get("type") == "image_url"] if isinstance(content, list) else []


def test_vision_attaches_at_most_max_images(make_app, tmp_path):
    q, retriever = _figure_case(tmp_path, 3)
    llm = FakeLLM([rag(q)], answers=[GeneratedAnswer(answer="See [C1].", cited_ids=["C1"])])
    state = ask(make_app(retriever, llm, llm_vision_enabled=True, llm_max_images=2), q, "t")
    parts = _image_parts(llm)
    assert len(parts) == 2 and parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert state["sources"][0]["image_path"].endswith("fig1.png")


def test_vision_disabled_sends_text_only(make_app, tmp_path):
    q, retriever = _figure_case(tmp_path, 1)
    llm = FakeLLM([rag(q)], answers=[GeneratedAnswer(answer="See [C1].", cited_ids=["C1"])])
    ask(make_app(retriever, llm), q, "t")
    assert isinstance(llm.calls[-1][1][-1].content, str)


# --------------------------------------------------------------------------- llm_factory


def test_missing_api_key_is_a_clear_error(settings):
    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        create_chat_model("openai/gpt-oss-20b", settings.model_copy(update={"groq_api_key": None}))


def test_reasoning_effort_only_for_gpt_oss(settings):
    from pydantic import SecretStr

    keyed = settings.model_copy(update={"groq_api_key": SecretStr("test-key")})
    assert create_chat_model("openai/gpt-oss-20b", keyed).reasoning_effort == "low"
    assert create_chat_model("qwen/qwen3.8-27b", keyed).reasoning_effort is None


def test_fallback_handles_model_errors_but_not_bugs():
    def broken_output(_):
        raise OutputParserException("not valid JSON")

    def bug(_):
        raise ValueError("programming error")

    fallback = RunnableLambda(lambda _: "fallback answer")
    assert with_fallback(RunnableLambda(broken_output), fallback).invoke("q") == "fallback answer"
    with pytest.raises(ValueError):
        with_fallback(RunnableLambda(bug), fallback).invoke("q")


def test_settings_defaults_match_plan():
    s = get_settings()
    assert (s.max_query_rewrites, s.relevance_threshold, s.history_turns) == (2, 0.1, 6)
