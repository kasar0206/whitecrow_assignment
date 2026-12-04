"""Everything about the LLM: creating the models, the prompts, and the 3 LLM calls.

The graph makes only three kinds of LLM call:
    route    – turn a follow-up into a full question and decide: rag / smalltalk / out_of_scope
    rewrite  – write a better search query when the first search found nothing relevant
    generate – write the answer from the retrieved passages, with [C1]-style citations

Rate limits, in layers:
1. Proactive: one client-side rate limiter per model (Groq limits are per model).
2. Reactive: the Groq SDK retries HTTP 429, waiting for `retry-after` (<= 60 s).
3. Degrade: if a model still fails, the same request goes to a fallback model (own quota).
4. Explain: describe_llm_error() turns a final failure into a clear message.
5. Observe: Groq's x-ratelimit-* headers are recorded per model (shown by `--debug`).
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Literal

import groq
import httpx
from langchain.chat_models import init_chat_model
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field, ValidationError

from config import PROJECT_ROOT, Settings
from data_preparation import Chunk

Route = Literal["rag", "smalltalk", "out_of_scope"]

# =========================================================================== 1. creating the models

# Errors worth trying the fallback model for. Programming errors are NOT caught.
FALLBACK_EXCEPTIONS: tuple[type[BaseException], ...] = (groq.APIError, OutputParserException, ValidationError)

# Groq quota headers: "requests" = per day, "tokens" = per minute.
RATE_LIMIT_HEADERS = ("x-ratelimit-limit-requests", "x-ratelimit-remaining-requests", "x-ratelimit-reset-requests",
                      "x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens", "x-ratelimit-reset-tokens")
_limiters: dict[str, InMemoryRateLimiter] = {}
_rate_limit_status: dict[str, dict[str, str]] = {}


def rate_limiter_for(model: str, requests_per_minute: int) -> InMemoryRateLimiter:
    """One shared limiter per model, no bursts."""
    if model not in _limiters:
        limiter = InMemoryRateLimiter(requests_per_second=requests_per_minute / 60.0,
                                      check_every_n_seconds=0.1, max_bucket_size=1)
        limiter.available_tokens = 1.0  # start full, so the first call does not wait 2 s
        _limiters[model] = limiter
    return _limiters[model]


def _record_headers(model: str):
    """An httpx hook that keeps the latest quota headers Groq sent for this model."""

    def record(response: httpx.Response) -> None:
        headers = {name: response.headers[name] for name in RATE_LIMIT_HEADERS if name in response.headers}
        if headers:
            _rate_limit_status[model] = headers

    return record


def rate_limit_status() -> dict[str, dict[str, str]]:
    return {model: dict(headers) for model, headers in _rate_limit_status.items()}


def create_chat_model(model: str, settings: Settings) -> BaseChatModel:
    """A chat model for the configured provider (only groq is tested)."""
    kwargs: dict = {"temperature": settings.llm_temperature,
                    "rate_limiter": rate_limiter_for(model, settings.llm_requests_per_minute)}
    if settings.llm_provider == "groq":
        if settings.groq_api_key is None or not settings.groq_api_key.get_secret_value().strip():
            raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
        kwargs |= {"api_key": settings.groq_api_key.get_secret_value(),
                   "max_retries": settings.llm_max_retries,
                   "timeout": settings.llm_timeout_seconds,
                   "http_client": groq.DefaultHttpxClient(event_hooks={"response": [_record_headers(model)]})}
        if model.startswith("openai/gpt-oss"):
            kwargs["reasoning_effort"] = settings.llm_reasoning_effort
    return init_chat_model(model, model_provider=settings.llm_provider, **kwargs)


def with_fallback(primary: Runnable, fallback: Runnable | None) -> Runnable:
    if fallback is None:
        return primary
    return primary.with_fallbacks([fallback], exceptions_to_handle=FALLBACK_EXCEPTIONS)


def structured_model(schema: type[BaseModel], model: str, settings: Settings) -> Runnable:
    """A model that must return ``schema`` (strict JSON schema), with the fallback model behind it."""

    def build(name: str) -> Runnable:
        return create_chat_model(name, settings).with_structured_output(schema, method="json_schema", strict=True)

    fallback = settings.llm_fallback_model
    return with_fallback(build(model), build(fallback) if fallback and fallback != model else None)


def describe_llm_error(exc: BaseException) -> str:
    """A short message for the user when an LLM call finally fails."""
    if isinstance(exc, groq.RateLimitError):
        retry_after = exc.response.headers.get("retry-after") if exc.response is not None else None
        wait = f" Try again in about {retry_after} s." if retry_after else " Try again shortly."
        return "The Groq rate limit was reached (free tier) and the fallback model was also limited." + wait
    if isinstance(exc, groq.APIConnectionError):
        return "Could not reach the Groq API. Check your internet connection."
    if isinstance(exc, groq.AuthenticationError):
        return "Groq rejected the API key. Check GROQ_API_KEY in .env."
    if isinstance(exc, groq.APIStatusError):
        return f"The Groq API returned an error (HTTP {exc.status_code}). Try again shortly."
    return f"The language model failed: {type(exc).__name__}: {exc}"


# =========================================================================== 2. prompts

KNOWLEDGE_BASE = ("NIST AI RMF 1.0 (NIST AI 100-1, the AI Risk Management Framework) and the "
                  "NIST AI RMF Generative AI Profile (NIST AI 600-1)")

# Canned replies: no LLM call needed.
SMALLTALK_REPLY = ("I'm here to help with questions about the " + KNOWLEDGE_BASE + ", answered with sources. "
                   "For example: \"What are the four core functions of the AI RMF?\" or "
                   "\"What is confabulation in generative AI?\"")
DECLINE_REPLY = ("That question is outside what I can answer. I only answer questions about the "
                 + KNOWLEDGE_BASE + ", and only from those documents.")

ROUTER_SYSTEM = f"""You are the first step of a question-answering assistant whose knowledge base is: {KNOWLEDGE_BASE}.

Do two things for the user's latest message:

1. standalone_question: rewrite it as a self-contained question, using the conversation so far to resolve references such as "it", "that one", "which one", "the second", "those". Keep the user's intent and wording; do not answer it. If it is already self-contained, return it unchanged.

2. route:
- "rag": the question is about AI risk management, the NIST AI RMF or its Generative AI Profile, trustworthy or responsible AI, AI governance, AI risks or harms, AI actors, or anything these documents could plausibly cover. When unsure, choose "rag".
- "smalltalk": greetings, thanks, or questions about what this assistant can do.
- "out_of_scope": clearly unrelated to AI risk management (e.g. cooking, sports, general trivia, coding help)."""

REWRITE_SYSTEM = f"""You improve search queries for a search engine over: {KNOWLEDGE_BASE}.
The previous queries did not find relevant passages. Write ONE new query for the same question that is more likely to match the documents' wording: use NIST terminology (e.g. "trustworthy AI characteristics", "AI actors", "GAI risks", "suggested actions"), expand abbreviations, and add likely synonyms. It must differ from the previous queries. Return only the query."""

GENERATE_SYSTEM = f"""You answer questions about {KNOWLEDGE_BASE}.

Rules:
- Use ONLY the numbered context passages below. Do not use outside knowledge, even if you know the answer.
- After each statement, cite the passage(s) it comes from with their labels in plain ASCII square brackets, e.g. [C1] or [C2][C3].
- In "cited_ids", list every label you cited, e.g. ["C1", "C3"].
- If the passages only partly answer the question, answer that part and say clearly what the documents do not cover.
- If the passages do not answer the question at all, say so in one sentence and return an empty "cited_ids".
- Be concise and precise: prefer the documents' own terms; use a short list when the answer has several items."""

VISION_NOTE = ("\n- Images of some cited figures are attached. Use them only to support what the "
               "figure's context passage says, and cite that passage's label.")


def _truncate(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


def build_router_messages(history: list[BaseMessage], question: str, history_turns: int,
                          max_chars: int) -> list[BaseMessage]:
    """System prompt + the last ``history_turns`` turns (shortened) + the new question."""
    recent = [m for m in history if isinstance(m, (HumanMessage, AIMessage))][-2 * history_turns:]
    lines = [f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {_truncate(str(m.content), max_chars)}"
             for m in recent]
    conversation = "\n".join(lines) if lines else "(no earlier messages)"
    return [SystemMessage(ROUTER_SYSTEM),
            HumanMessage(f"Conversation so far:\n{conversation}\n\nLatest user message:\n{question}")]


def build_rewrite_messages(question: str, previous_queries: list[str]) -> list[BaseMessage]:
    tried = "\n".join(f"- {q}" for q in previous_queries)
    return [SystemMessage(REWRITE_SYSTEM), HumanMessage(f"Question: {question}\n\nQueries already tried:\n{tried}")]


def figure_images(labelled: list[tuple[str, Chunk]], max_images: int) -> list[Path]:
    """Image files of the figure chunks in the context, in context order."""
    paths = []
    for _, chunk in labelled:
        if chunk.chunk_type == "figure" and chunk.image_path:
            path = Path(chunk.image_path)
            path = path if path.is_absolute() else PROJECT_ROOT / path
            if path.is_file():
                paths.append(path)
    return paths[:max_images]


def build_generation_messages(question: str, labelled: list[tuple[str, Chunk]],
                              images: list[Path]) -> list[BaseMessage]:
    """System rules + labelled passages + question; figure images attached as image parts if given."""
    context = "\n\n".join(f"[{label}] (page {chunk.page_label})\n{chunk.text}" for label, chunk in labelled)
    text = f"Context passages:\n\n{context}\n\nQuestion: {question}"
    if not images:
        return [SystemMessage(GENERATE_SYSTEM), HumanMessage(text)]
    parts: list = [{"type": "text", "text": text}]
    for path in images:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
    return [SystemMessage(GENERATE_SYSTEM + VISION_NOTE), HumanMessage(content=parts)]


# =========================================================================== 3. the three LLM calls


class RouteDecision(BaseModel):
    route: Route = Field(description='"rag", "smalltalk" or "out_of_scope"')
    standalone_question: str = Field(description="The latest message rewritten as a self-contained question")


class RewrittenQuery(BaseModel):
    query: str = Field(description="A new search query for the same question")


class GeneratedAnswer(BaseModel):
    answer: str = Field(description="The answer, with [C1]-style citations after statements")
    cited_ids: list[str] = Field(description='Labels of the passages used, e.g. ["C1", "C3"]')


def create_llm_models(settings: Settings) -> dict[str, Runnable]:
    """The three LLM calls of the graph. Each one returns a fixed schema:
    router -> RouteDecision, rewriter -> RewrittenQuery, generator -> GeneratedAnswer.
    Use: models["router"].invoke(messages)."""
    return {
        "router": structured_model(RouteDecision, settings.llm_router_model, settings),
        "rewriter": structured_model(RewrittenQuery, settings.llm_router_model, settings),
        "generator": structured_model(GeneratedAnswer, settings.llm_generator_model, settings),
    }
