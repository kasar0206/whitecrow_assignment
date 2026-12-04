"""Chat-model construction: provider switch, rate limiting, retries, fallback (D19–D21).

Rate-limit strategy (D20), in layers:
1. Proactive: one client-side ``InMemoryRateLimiter`` per model (Groq limits are
   per model), plus small prompts (top-5 chunks, trimmed history).
2. Reactive: ``max_retries`` on the client. The Groq SDK waits for the
   ``retry-after`` header (if <= 60 s), otherwise backs off exponentially.
3. Degrade: if the primary model still fails, the same request goes to the
   fallback model, which has its own Groq quota.
4. Explain: ``describe_llm_error`` turns a final failure into a clear message.
5. Observe: the ``x-ratelimit-*`` headers of every Groq response are recorded
   per model (``rate_limit_status``) and shown by the CLI in ``--debug``.

Only ``groq`` is tested. ``azure_openai`` / ``bedrock_converse`` are selectable
through ``init_chat_model`` by configuration, but were not exercised (no access).
"""

from __future__ import annotations

from typing import TypeVar

import groq
import httpx
from langchain.chat_models import init_chat_model
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable
from pydantic import BaseModel, ValidationError

from app.config import Settings

SchemaT = TypeVar("SchemaT", bound=BaseModel)

# Failures that justify trying the fallback model: API/rate-limit/connection
# errors, and a model output that does not match the schema. Programming
# errors are NOT caught, so they surface instead of being hidden by a fallback.
FALLBACK_EXCEPTIONS: tuple[type[BaseException], ...] = (
    groq.APIError,
    OutputParserException,
    ValidationError,
)

_limiters: dict[str, InMemoryRateLimiter] = {}

# Groq quota headers: "requests" = requests per day, "tokens" = tokens per minute.
RATE_LIMIT_HEADERS = (
    "x-ratelimit-limit-requests", "x-ratelimit-remaining-requests", "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens", "x-ratelimit-reset-tokens",
)
_rate_limit_status: dict[str, dict[str, str]] = {}


class LLMConfigurationError(RuntimeError):
    """The LLM cannot be created with the current configuration."""


def rate_limiter_for(model: str, requests_per_minute: int) -> InMemoryRateLimiter:
    """One shared limiter per model name (Groq quotas are per model)."""
    if model not in _limiters:
        limiter = InMemoryRateLimiter(
            requests_per_second=requests_per_minute / 60.0,
            check_every_n_seconds=0.1,
            max_bucket_size=1,  # no bursts
        )
        # The bucket starts empty, which would delay the first call to each model by
        # 60/RPM seconds (2 s at 30 RPM). Start it full: one call may go at once.
        limiter.available_tokens = 1.0
        _limiters[model] = limiter
    return _limiters[model]


def _header_recorder(model: str):
    """httpx response hook: keep the latest quota headers Groq sent for this model."""

    def record(response: httpx.Response) -> None:
        headers = {name: response.headers[name] for name in RATE_LIMIT_HEADERS if name in response.headers}
        if headers:
            _rate_limit_status[model] = headers

    return record


def rate_limit_status() -> dict[str, dict[str, str]]:
    """Latest quota headers per model (empty until the first response)."""
    return {model: dict(headers) for model, headers in _rate_limit_status.items()}


def create_chat_model(model: str, settings: Settings) -> BaseChatModel:
    provider = settings.llm_provider
    kwargs: dict = {
        "temperature": settings.llm_temperature,
        "rate_limiter": rate_limiter_for(model, settings.llm_requests_per_minute),
    }
    if provider == "groq":
        if settings.groq_api_key is None or not settings.groq_api_key.get_secret_value().strip():
            raise LLMConfigurationError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        kwargs |= {
            "api_key": settings.groq_api_key.get_secret_value(),
            "max_retries": settings.llm_max_retries,
            "timeout": settings.llm_timeout_seconds,
            "http_client": groq.DefaultHttpxClient(event_hooks={"response": [_header_recorder(model)]}),
        }
        if model.startswith("openai/gpt-oss"):
            kwargs["reasoning_effort"] = settings.llm_reasoning_effort
    return init_chat_model(model, model_provider=provider, **kwargs)


def with_fallback(primary: Runnable, fallback: Runnable | None) -> Runnable:
    if fallback is None:
        return primary
    return primary.with_fallbacks([fallback], exceptions_to_handle=FALLBACK_EXCEPTIONS)


def structured_model(schema: type[SchemaT], model: str, settings: Settings) -> Runnable:
    """A model that returns ``schema`` instances (strict JSON schema), with fallback."""

    def build(name: str) -> Runnable:
        return create_chat_model(name, settings).with_structured_output(
            schema, method="json_schema", strict=True
        )

    fallback_name = settings.llm_fallback_model
    fallback = build(fallback_name) if fallback_name and fallback_name != model else None
    return with_fallback(build(model), fallback)


def describe_llm_error(exc: BaseException) -> str:
    """A short, user-facing explanation of a final LLM failure."""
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
    if isinstance(exc, LLMConfigurationError):
        return str(exc)
    return f"The language model failed: {type(exc).__name__}: {exc}"
