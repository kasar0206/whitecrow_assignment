"""CLI tests (Phase 6): output, transcripts, errors. The real graph runs with fakes.

Run:  pytest tests/test_cli.py -v
"""

from __future__ import annotations

import io

import groq
import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from rich.console import Console

import app.llm_factory as llm_factory
from app import cli
from app.graph.build import build_graph
from app.graph.llm import GeneratedAnswer, RouteDecision
from app.llm_factory import LLMConfigurationError
from tests.fakes import FUNCTIONS, GOVERN, FakeLLM, FakeRetriever, make_chunk, rag

Q1, Q2 = "What are the four functions of the AI RMF?", "Which one is cross-cutting?"
STANDALONE = "Which of the four AI RMF functions is cross-cutting?"


def two_turn_app(settings):
    retriever = FakeRetriever({Q1: [(FUNCTIONS, 0.95, "hybrid")], STANDALONE: [(GOVERN, 0.9, "hybrid")]})
    llm = FakeLLM(
        [rag(Q1), rag(STANDALONE)],
        answers=[GeneratedAnswer(answer="GOVERN, MAP, MEASURE and MANAGE [C1].", cited_ids=["C1"]),
                 GeneratedAnswer(answer="GOVERN is cross-cutting [C1].", cited_ids=["C1"])],
    )
    return build_graph(retriever, llm, settings, checkpointer=InMemorySaver())


def recording_console() -> Console:
    return Console(file=io.StringIO(), width=200, force_terminal=False, color_system=None)


def output(console: Console) -> str:
    return console.file.getvalue()


def test_questions_run_in_one_thread_and_print_sources(settings):
    console = recording_console()
    code = cli.main([Q1, Q2, "--thread", "t1"], app=two_turn_app(settings), console=console)
    text = output(console)
    assert code == 0
    assert "Thread: t1" in text
    assert "Assistant: GOVERN, MAP, MEASURE and MANAGE [C1]." in text  # "[C1]" not eaten as rich markup
    assert "Assistant: GOVERN is cross-cutting [C1]." in text  # follow-up resolved in the same thread
    assert "[C1] NIST AI RMF 1.0 (NIST AI 100-1) — 5. AI RMF Core, p. 20 (PDF p. 25)" in text
    assert "debug" not in text


def test_debug_shows_graph_path_and_rate_limits(settings, monkeypatch):
    monkeypatch.setattr(llm_factory, "_rate_limit_status", {"openai/gpt-oss-20b": {
        "x-ratelimit-remaining-requests": "990", "x-ratelimit-limit-requests": "1000",
        "x-ratelimit-remaining-tokens": "7000", "x-ratelimit-limit-tokens": "8000",
        "x-ratelimit-reset-tokens": "2s"}})
    console = recording_console()
    cli.main([Q1, "--debug"], app=two_turn_app(settings), console=console)
    text = output(console)
    for node in ("contextualize_and_route", "retrieve", "grade_context", "generate", "validate_citations"):
        assert f"  {node}: " in text
    assert "1/1 chunks passed threshold" in text
    assert "openai/gpt-oss-20b: requests/day 990/1000 · tokens/min 7000/8000 (resets in 2s)" in text


def test_transcript_is_written(settings, tmp_path):
    path = tmp_path / "out" / "conversation.md"
    cli.main([Q1, Q2, "--thread", "demo", "--save", str(path), "--debug"], app=two_turn_app(settings),
             console=recording_console())
    md = path.read_text(encoding="utf-8")
    assert md.startswith("# Transcript: thread `demo`")
    assert f"## 1. {Q1}" in md and f"## 2. {Q2}" in md
    assert "**Assistant:** GOVERN is cross-cutting [C1]." in md
    assert "- [C1] NIST AI RMF 1.0 (NIST AI 100-1) — 5. AI RMF Core, p. 20 (PDF p. 25)" in md
    assert "<summary>Graph trace" in md and f"standalone question='{STANDALONE}'" in md


def test_figure_sources_show_the_image_path():
    figure = make_chunk("ai_100_1-p25-c03", "Figure 5", "figure", "data/figures/ai_100_1-fig5.png", 5)
    turn = cli.Turn("q", answer="See [C1].", sources=[{
        "label": "C1", "chunk_id": figure.chunk_id, "citation": "Doc — 5. AI RMF Core > Figure 5, p. 20 (PDF p. 25)",
        "image_path": figure.image_path}])
    console = recording_console()
    cli.print_turn(console, turn, debug=False)
    assert "figure image: data/figures/ai_100_1-fig5.png" in output(console)
    assert "figure image: `data/figures/ai_100_1-fig5.png`" in cli.turn_markdown(turn, 1, debug=False)


class RateLimitedLLM:
    def route(self, messages):
        response = httpx.Response(429, headers={"retry-after": "30"},
                                  request=httpx.Request("POST", "https://api.groq.com"))
        raise groq.RateLimitError("rate limited", response=response, body=None)


def test_llm_failure_is_a_message_not_a_crash(settings):
    app = build_graph(FakeRetriever({}), RateLimitedLLM(), settings, checkpointer=InMemorySaver())
    console = recording_console()
    code = cli.main(["hello", "hello again"], app=app, console=console)
    text = output(console)
    assert code == 1
    assert text.count("Error: The Groq rate limit was reached") == 2  # both turns ran
    assert "Try again in about 30 s" in text and "Traceback" not in text


def test_startup_error_is_one_clear_message(monkeypatch):
    import app.graph.build as build

    def no_key(settings):
        raise LLMConfigurationError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")

    monkeypatch.setattr(build, "create_app", no_key)
    console = recording_console()
    assert cli.main(["hi"], console=console) == 1
    assert "Cannot start: GROQ_API_KEY is not set" in output(console)


def test_interactive_commands(settings, monkeypatch):
    llm = FakeLLM([RouteDecision(route="smalltalk", standalone_question="hi")] * 2)
    app = build_graph(FakeRetriever({}), llm, settings, checkpointer=InMemorySaver())
    inputs = iter(["hi", "/new", "", "hi", "/exit"])
    console = recording_console()
    monkeypatch.setattr(console, "input", lambda prompt="": next(inputs))
    assert cli.main(["--thread", "first"], app=app, console=console) == 0
    text = output(console)
    assert "New thread: cli-" in text
    assert text.count("Assistant: ") == 2
    # after /new the second "hi" starts with no history
    assert "(no earlier messages)" in str(llm.calls[1][1][-1].content)


def test_interactive_exit_on_end_of_input(settings, monkeypatch):
    console = recording_console()

    def eof(prompt=""):
        raise EOFError

    monkeypatch.setattr(console, "input", eof)
    app = build_graph(FakeRetriever({}), FakeLLM([]), settings, checkpointer=InMemorySaver())
    assert cli.main([], app=app, console=console) == 0


def test_rate_limit_headers_are_recorded_per_model(settings, monkeypatch):
    from pydantic import SecretStr

    monkeypatch.setattr(llm_factory, "_rate_limit_status", {})
    chat = llm_factory.create_chat_model(
        "openai/gpt-oss-20b", settings.model_copy(update={"groq_api_key": SecretStr("test-key")}))
    hook = chat.http_client.event_hooks["response"][0]
    hook(httpx.Response(200, headers={"x-ratelimit-remaining-tokens": "7748", "x-ratelimit-limit-tokens": "8000",
                                      "content-type": "application/json"}))
    assert llm_factory.rate_limit_status() == {
        "openai/gpt-oss-20b": {"x-ratelimit-remaining-tokens": "7748", "x-ratelimit-limit-tokens": "8000"}}


@pytest.mark.parametrize("argv", [["--help"]])
def test_help_exits_cleanly(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 0
    assert "--thread" in capsys.readouterr().out
