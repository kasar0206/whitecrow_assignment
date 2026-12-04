"""The three LLM calls the graph makes, behind one small interface.

Nodes depend on ``LLMService``, not on a concrete model. The real implementation
calls Groq (through ``llm_factory``); tests pass a scripted fake, so every graph
path can be tested without network calls or API cost.
"""

from __future__ import annotations

from typing import Protocol

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field

from app.config import Settings
from app.graph.state import Route
from app.llm_factory import structured_model


class RouteDecision(BaseModel):
    route: Route = Field(description='"rag", "smalltalk" or "out_of_scope"')
    standalone_question: str = Field(description="The latest message rewritten as a self-contained question")


class RewrittenQuery(BaseModel):
    query: str = Field(description="A new search query for the same question")


class GeneratedAnswer(BaseModel):
    answer: str = Field(description="The answer, with [C1]-style citations after statements")
    cited_ids: list[str] = Field(description='Labels of the passages used, e.g. ["C1", "C3"]')


class LLMService(Protocol):
    def route(self, messages: list[BaseMessage]) -> RouteDecision: ...

    def rewrite(self, messages: list[BaseMessage]) -> RewrittenQuery: ...

    def generate(self, messages: list[BaseMessage]) -> GeneratedAnswer: ...


class ChatLLMService:
    """Real implementation: strict structured output, rate limiting, fallback."""

    def __init__(self, settings: Settings) -> None:
        self._router = structured_model(RouteDecision, settings.llm_router_model, settings)
        self._rewriter = structured_model(RewrittenQuery, settings.llm_router_model, settings)
        self._generator = structured_model(GeneratedAnswer, settings.llm_generator_model, settings)

    def route(self, messages: list[BaseMessage]) -> RouteDecision:
        return self._router.invoke(messages)

    def rewrite(self, messages: list[BaseMessage]) -> RewrittenQuery:
        return self._rewriter.invoke(messages)

    def generate(self, messages: list[BaseMessage]) -> GeneratedAnswer:
        return self._generator.invoke(messages)
