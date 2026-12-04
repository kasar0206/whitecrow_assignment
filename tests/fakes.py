"""Test doubles shared by the graph and CLI tests: a scripted LLM and an in-memory retriever.

They implement the same small interfaces as the real classes (``LLMService``,
``Retriever``), so the real graph runs with no network calls and no models.
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage

from app.graph.llm import GeneratedAnswer, RewrittenQuery, RouteDecision
from app.ingest.models import Chunk
from app.retrieval.retriever import RetrievedChunk


def make_chunk(chunk_id: str, text: str, chunk_type: str = "text", image_path: str = "", figure_no: int = 0) -> Chunk:
    return Chunk(
        chunk_id=chunk_id, doc_id="ai_100_1", doc_name="NIST AI RMF 1.0 (NIST AI 100-1)",
        chunk_type=chunk_type, section_id="s5", section_title="5. AI RMF Core",
        section_path="5. AI RMF Core", page_pdf=25, page_label="20", page_end_pdf=25,
        page_end_label="20", text=text, figure_no=figure_no, image_path=image_path,
    )


FUNCTIONS = make_chunk("ai_100_1-p25-c01", "The Core has four functions: GOVERN, MAP, MEASURE and MANAGE.")
GOVERN = make_chunk("ai_100_1-p26-c01", "GOVERN is a cross-cutting function infused throughout the other functions.")
WEAK = make_chunk("ai_100_1-p40-c01", "Appendix text unrelated to the question.")


class FakeRetriever:
    """Returns scripted results per query; records every query it receives."""

    def __init__(self, results: dict[str, list[tuple[Chunk, float, str]]]) -> None:
        self._results = results
        self._chunks = {c.chunk_id: c for rows in results.values() for c, _, _ in rows}
        self.queries: list[str] = []

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        self.queries.append(query)
        return [RetrievedChunk(chunk=c, score=s, via=v) for c, s, v in self._results.get(query, [])]

    def get_chunk(self, chunk_id: str) -> Chunk:
        return self._chunks[chunk_id]


class FakeLLM:
    """Scripted answers per call type; records the messages of every call."""

    def __init__(
        self,
        routes: list[RouteDecision],
        rewrites: list[str] | None = None,
        answers: list[GeneratedAnswer] | None = None,
    ) -> None:
        self._routes, self._rewrites, self._answers = list(routes), list(rewrites or []), list(answers or [])
        self.calls: list[tuple[str, list[BaseMessage]]] = []

    def route(self, messages: list[BaseMessage]) -> RouteDecision:
        self.calls.append(("route", messages))
        return self._routes.pop(0)

    def rewrite(self, messages: list[BaseMessage]) -> RewrittenQuery:
        self.calls.append(("rewrite", messages))
        return RewrittenQuery(query=self._rewrites.pop(0))

    def generate(self, messages: list[BaseMessage]) -> GeneratedAnswer:
        self.calls.append(("generate", messages))
        return self._answers.pop(0)

    def count(self, kind: str) -> int:
        return sum(1 for k, _ in self.calls if k == kind)


def rag(question: str) -> RouteDecision:
    return RouteDecision(route="rag", standalone_question=question)
