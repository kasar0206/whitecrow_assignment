"""Rate-limit and LLM failure handling (decision D20), with no network calls.

The real Groq SDK is used, but its HTTP transport is replaced by a scripted mock
server, so HTTP 429 / 401 responses can be produced on demand.

Run:  pytest tests/test_llm_errors.py -v
"""

from __future__ import annotations

import time
from collections.abc import Callable

import groq
import httpx
import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import SecretStr

from app.config import Settings
from app.graph.build import ask, build_graph
from app.graph.llm import RouteDecision
from app.llm_factory import (
    LLMConfigurationError,
    create_chat_model,
    describe_llm_error,
    rate_limiter_for,
    with_fallback,
)

URL = "https://api.groq.com/openai/v1/chat/completions"
COMPLETION = {
    "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "test",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


def rate_limited(retry_after: str = "0.2") -> httpx.Response:
    return httpx.Response(429, headers={"retry-after": retry_after},
                          json={"error": {"message": "Rate limit reached", "type": "tokens"}})


class MockGroq:
    """Answers each request with the next scripted response (the last one repeats)."""

    def __init__(self, *responses: httpx.Response) -> None:
        self._responses = list(responses)
        self.requests = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        return self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]


@pytest.fixture
def keyed(settings: Settings) -> Settings:
    # high RPM so the client-side limiter does not slow the tests down
    return settings.model_copy(update={"groq_api_key": SecretStr("test-key"), "llm_requests_per_minute": 6000})


@pytest.fixture
def model_with(keyed: Settings) -> Callable:
    """A chat model built by our factory, talking to a mock server."""

    def _make(server: MockGroq, model: str = "openai/gpt-oss-20b", **overrides):
        chat = create_chat_model(model, keyed.model_copy(update=overrides))
        client = groq.Groq(api_key="test-key", max_retries=chat.max_retries,
                           http_client=httpx.Client(transport=httpx.MockTransport(server.handler)))
        chat.client = client.chat.completions
        return chat

    return _make


def test_factory_sets_retries_and_timeout(keyed):
    chat = create_chat_model("openai/gpt-oss-20b", keyed)
    assert chat.max_retries == keyed.llm_max_retries
    assert chat.request_timeout == keyed.llm_timeout_seconds
    assert chat.rate_limiter is rate_limiter_for("openai/gpt-oss-20b", keyed.llm_requests_per_minute)


def test_429_is_retried_after_the_retry_after_wait(model_with):
    server = MockGroq(rate_limited("0.2"), rate_limited("0.2"), httpx.Response(200, json=COMPLETION))
    start = time.perf_counter()
    reply = model_with(server).invoke([HumanMessage("hi")])
    assert reply.content == "ok"
    assert server.requests == 3  # 2 rate-limited attempts, then success
    assert time.perf_counter() - start >= 0.4  # waited retry-after twice


def test_429_after_all_retries_raises_rate_limit_error(model_with):
    server = MockGroq(rate_limited("0.01"))
    with pytest.raises(groq.RateLimitError):
        model_with(server, llm_max_retries=2).invoke([HumanMessage("hi")])
    assert server.requests == 3  # first attempt + 2 retries


def test_rate_limited_primary_falls_back_to_second_model(model_with):
    primary = MockGroq(rate_limited("0.01"))
    fallback = MockGroq(httpx.Response(200, json=COMPLETION))
    chain = with_fallback(model_with(primary, llm_max_retries=0),
                          model_with(fallback, model="qwen/qwen3.8-27b"))
    assert chain.invoke([HumanMessage("hi")]).content == "ok"
    assert (primary.requests, fallback.requests) == (1, 1)


def test_first_call_is_not_delayed_by_the_limiter():
    limiter = rate_limiter_for("test-model-first-call", requests_per_minute=30)
    start = time.perf_counter()
    assert limiter.acquire()
    assert time.perf_counter() - start < 0.5  # an empty bucket would wait 2 s


# --------------------------------------------------------------------------- user-facing messages


def _error(cls: type[groq.APIStatusError], status: int, headers: dict | None = None) -> groq.APIStatusError:
    response = httpx.Response(status, headers=headers or {}, request=httpx.Request("POST", URL))
    return cls("error", response=response, body=None)


def test_rate_limit_message_includes_retry_after():
    message = describe_llm_error(_error(groq.RateLimitError, 429, {"retry-after": "12"}))
    assert "rate limit" in message and "12 s" in message


def test_other_errors_have_clear_messages():
    assert "API key" in describe_llm_error(_error(groq.AuthenticationError, 401))
    assert "HTTP 503" in describe_llm_error(_error(groq.InternalServerError, 503))
    assert "internet" in describe_llm_error(groq.APIConnectionError(request=httpx.Request("POST", URL)))
    assert "GROQ_API_KEY" in describe_llm_error(LLMConfigurationError("GROQ_API_KEY is not set."))


# --------------------------------------------------------------------------- failure inside the graph


class FailingLLM:
    """Routes fine on the second call; the first call fails like an exhausted rate limit."""

    def __init__(self) -> None:
        self.calls = 0

    def route(self, messages):
        self.calls += 1
        if self.calls == 1:
            raise _error(groq.RateLimitError, 429, {"retry-after": "30"})
        return RouteDecision(route="smalltalk", standalone_question="hello again")


def test_llm_failure_surfaces_and_thread_stays_usable(settings):
    """The error is raised to the caller (not hidden); the next turn in the thread still works."""
    app = build_graph(retriever=None, llm=FailingLLM(), settings=settings, checkpointer=InMemorySaver())
    with pytest.raises(groq.RateLimitError):
        ask(app, "hello", "t")
    state = ask(app, "hello again", "t")
    assert state["route"] == "smalltalk"
    assert state["answer"]
