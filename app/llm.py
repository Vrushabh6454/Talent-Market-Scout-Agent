"""LLM initialization, concurrency limiting, 429 backoff, and structured-output retries."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional, Sequence, Type, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ValidationError

from app.config import MAX_BATCH_CONCURRENCY, Settings, get_settings

T = TypeVar("T", bound=BaseModel)

# Enforces at most 2 concurrent LLM batch calls to respect Gemini free-tier limits.
_LLM_SEMAPHORE = threading.Semaphore(MAX_BATCH_CONCURRENCY)
_EXHAUSTED_MODEL_IDS: set[int] = set()
_EXHAUSTED_LOCK = threading.Lock()


class StructuredOutputError(RuntimeError):
    """Raised when primary and fallback models both fail to produce valid structured output."""


def is_rate_limit_error(exc: Exception) -> bool:
    """Detect HTTP 429 / quota / rate-limit errors across LLM providers."""
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(
        token in msg
        for token in ("429", "rate limit", "ratelimit", "resource_exhausted", "quota", "too many requests")
    )


def is_transient_llm_error(exc: Exception) -> bool:
    """Detect retryable rate-limit, connection-drop, or 5xx/timeout errors from LLM providers."""
    if is_rate_limit_error(exc):
        return True
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(
        token in msg
        for token in (
            "500",
            "502",
            "503",
            "504",
            "deadline_exceeded",
            "unavailable",
            "timeout",
            "overloaded",
            "remoteprotocolerror",
            "disconnected",
            "connect",
            "reset",
        )
    )


def is_daily_quota_error(exc: Exception) -> bool:
    """Detect daily quota exhaustion where short backoff cannot recover."""
    msg = f"{exc}".lower()
    return "per day" in msg or "generaterequestsperday" in msg


def build_chat_model(
    model_name: Optional[str] = None,
    *,
    settings: Optional[Settings] = None,
) -> BaseChatModel:
    """Initialize a chat model via init_chat_model, omitting temperature=0 if unsupported."""
    cfg = settings or get_settings()
    chosen_model = model_name or cfg.llm_model
    kwargs: dict[str, Any] = {
        "model": chosen_model,
        "model_provider": cfg.llm_provider,
    }
    if cfg.llm_api_key:
        kwargs["api_key"] = cfg.llm_api_key
    if cfg.llm_provider == "google_genai":
        # Let _invoke_with_429_retry manage backoff and fast failover instead of hidden SDK delays.
        kwargs["max_retries"] = 1
        kwargs["timeout"] = 45.0

    try:
        return init_chat_model(**kwargs, temperature=0)
    except (TypeError, ValueError) as exc:
        if "temperature" in str(exc).lower():
            return init_chat_model(**kwargs)
        raise


def _invoke_with_429_retry(
    fn: Callable[[], Any],
    *,
    max_rate_limit_retries: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Run a model call under the concurrency semaphore with transient 429/5xx exponential backoff."""
    for attempt in range(max_rate_limit_retries + 1):
        try:
            with _LLM_SEMAPHORE:
                return fn()
        except Exception as exc:
            if is_transient_llm_error(exc) and not is_daily_quota_error(exc) and attempt < max_rate_limit_retries:
                sleep_fn(float(2**attempt))
                continue
            raise


def invoke_structured(
    schema: Type[T],
    messages: Sequence[BaseMessage],
    *,
    primary_model: BaseChatModel,
    fallback_model: Optional[BaseChatModel] = None,
    max_parse_retries: int = 2,
    max_rate_limit_retries: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[T, list[str]]:
    """Invoke a chat model with Pydantic structured output, retries, and fallback model."""
    notes: list[str] = []
    last_error: Optional[Exception] = None

    def _attempt_model(model: BaseChatModel, label: str) -> Optional[T]:
        nonlocal last_error
        structured = model.with_structured_output(schema)
        for attempt in range(max_parse_retries + 1):
            try:
                raw = _invoke_with_429_retry(
                    lambda: structured.invoke(list(messages)),
                    max_rate_limit_retries=max_rate_limit_retries,
                    sleep_fn=sleep_fn,
                )
                if raw is None:
                    raise ValueError(f"{label} returned None for structured schema {schema.__name__}")
                if isinstance(raw, schema):
                    return raw
                if isinstance(raw, dict):
                    return schema.model_validate(raw)
                return schema.model_validate(raw)
            except Exception as exc:
                if is_transient_llm_error(exc):
                    if is_daily_quota_error(exc):
                        with _EXHAUSTED_LOCK:
                            _EXHAUSTED_MODEL_IDS.add(id(model))
                    last_error = exc
                    return None
                if isinstance(exc, (ValidationError, ValueError, TypeError)):
                    last_error = exc
                    if attempt < max_parse_retries:
                        continue
                    return None
                raise
        return None

    with _EXHAUSTED_LOCK:
        primary_exhausted = id(primary_model) in _EXHAUSTED_MODEL_IDS

    parsed = None if (primary_exhausted and fallback_model is not None) else _attempt_model(primary_model, "primary")
    if parsed is not None:
        return parsed, notes

    if fallback_model is not None:
        reason = (
            "Primary model daily quota exhausted"
            if (primary_exhausted or (last_error is not None and is_daily_quota_error(last_error)))
            else f"Primary model failed structured output for {schema.__name__}"
        )
        notes.append(f"{reason}; used fallback model.")
        parsed = _attempt_model(fallback_model, "fallback")
        if parsed is not None:
            return parsed, notes

    raise StructuredOutputError(
        f"Failed to produce valid {schema.__name__} after primary and fallback attempts: {last_error}"
    )


def invoke_model_with_tools(
    bound_model: Any,
    messages: Sequence[BaseMessage],
    *,
    fallback_bound_model: Any = None,
    primary_model_id: Optional[int] = None,
    max_rate_limit_retries: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[Any, list[str]]:
    """Invoke a tool-bound model under concurrency limits, 429 backoff, and optional fallback."""
    with _EXHAUSTED_LOCK:
        primary_exhausted = primary_model_id is not None and primary_model_id in _EXHAUSTED_MODEL_IDS

    if primary_exhausted and fallback_bound_model is not None:
        resp = _invoke_with_429_retry(
            lambda: fallback_bound_model.invoke(list(messages)),
            max_rate_limit_retries=max_rate_limit_retries,
            sleep_fn=sleep_fn,
        )
        return resp, ["Primary model daily quota exhausted in fetch; used fallback model."]

    try:
        resp = _invoke_with_429_retry(
            lambda: bound_model.invoke(list(messages)),
            max_rate_limit_retries=max_rate_limit_retries,
            sleep_fn=sleep_fn,
        )
        return resp, []
    except Exception as exc:
        if fallback_bound_model is not None and is_transient_llm_error(exc):
            if is_daily_quota_error(exc) and primary_model_id is not None:
                with _EXHAUSTED_LOCK:
                    _EXHAUSTED_MODEL_IDS.add(primary_model_id)
            resp = _invoke_with_429_retry(
                lambda: fallback_bound_model.invoke(list(messages)),
                max_rate_limit_retries=max_rate_limit_retries,
                sleep_fn=sleep_fn,
            )
            return resp, ["Primary model hit transient/rate-limit error in fetch; used fallback model."]
        raise
