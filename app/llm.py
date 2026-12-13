"""LLM initialization, rate pacing, concurrency limiting, 429 RetryInfo backoff, and retries."""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Callable, Optional, Sequence, Type, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ValidationError

from app.config import (
    LLM_MAX_RETRY_WAIT_SECONDS,
    LLM_MIN_INTERVAL_SECONDS,
    MAX_BATCH_CONCURRENCY,
    Settings,
    get_settings,
)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

_LLM_SEMAPHORE = threading.Semaphore(MAX_BATCH_CONCURRENCY)
_PACING_LOCK = threading.Lock()
_LAST_CALL_TS: Optional[float] = None
_EXHAUSTED_MODEL_IDS: set[int] = set()
_EXHAUSTED_LOCK = threading.Lock()

_RETRY_IN_RE = re.compile(r"(?:retry|try\s+again)\s+in\s+(\d+(?:\.\d+)?)\s*(ms|s)", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"['\"]retryDelay['\"]\s*:\s*['\"](\d+(?:\.\d+)?)s['\"]", re.IGNORECASE)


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


def parse_retry_delay_seconds(exc: Exception) -> Optional[float]:
    """Extract API-provided retry delay in seconds (Gemini RetryInfo or Groq 'try again in Xs/ms')."""
    text = str(exc)
    match = _RETRY_IN_RE.search(text)
    if match:
        try:
            raw_val = float(match.group(1))
            unit = match.group(2).lower()
            delay = (raw_val / 1000.0) if unit == "ms" else raw_val
            if delay > 0:
                return min(delay + 0.5, LLM_MAX_RETRY_WAIT_SECONDS)
        except ValueError:
            pass
    match_delay = _RETRY_DELAY_RE.search(text)
    if match_delay:
        try:
            delay = float(match_delay.group(1))
            if delay > 0:
                return min(delay + 0.5, LLM_MAX_RETRY_WAIT_SECONDS)
        except ValueError:
            pass
    return None


def _pace_llm_call(
    *,
    min_interval_seconds: float,
    sleep_fn: Callable[[float], None],
    time_fn: Callable[[], float],
) -> None:
    """Pace outbound LLM calls to stay within free-tier RPM limits."""
    global _LAST_CALL_TS
    if min_interval_seconds <= 0:
        return
    with _PACING_LOCK:
        now = time_fn()
        if _LAST_CALL_TS is not None:
            elapsed = now - _LAST_CALL_TS
            if elapsed < min_interval_seconds:
                sleep_fn(min_interval_seconds - elapsed)
        _LAST_CALL_TS = time_fn()


def reset_pacing_state() -> None:
    """Reset global pacing/exhaustion caches (for deterministic tests)."""
    global _LAST_CALL_TS
    with _PACING_LOCK:
        _LAST_CALL_TS = None
    with _EXHAUSTED_LOCK:
        _EXHAUSTED_MODEL_IDS.clear()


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
    if cfg.llm_provider in {"google_genai", "xai", "groq"}:
        kwargs["max_retries"] = 1
        kwargs["timeout"] = 45.0

    try:
        return init_chat_model(**kwargs, temperature=0)
    except (TypeError, ValueError) as exc:
        if "temperature" in str(exc).lower():
            return init_chat_model(**kwargs)
        raise


def _default_min_interval(model: Any) -> float:
    """Pace calls by provider tier: 4s Gemini, 2s Groq (30 RPM), 0.5s xAI, 0s fake test models."""
    mod = type(model).__module__
    cls_name = type(model).__name__
    if mod.startswith("tests.") or "Fake" in cls_name:
        return 0.0
    if "groq" in mod.lower() or "groq" in cls_name.lower():
        return 2.0
    if "xai" in mod.lower() or "xai" in cls_name.lower():
        return 0.5
    return LLM_MIN_INTERVAL_SECONDS


def _invoke_with_429_retry(
    fn: Callable[[], Any],
    *,
    max_rate_limit_retries: int = 3,
    min_interval_seconds: float = 0.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    time_fn: Callable[[], float] = time.monotonic,
) -> Any:
    """Run a paced model call under the concurrency semaphore with 429 RetryInfo / 5xx backoff."""
    for attempt in range(max_rate_limit_retries + 1):
        try:
            with _LLM_SEMAPHORE:
                _pace_llm_call(
                    min_interval_seconds=min_interval_seconds,
                    sleep_fn=sleep_fn,
                    time_fn=time_fn,
                )
                return fn()
        except Exception as exc:
            if is_transient_llm_error(exc) and not is_daily_quota_error(exc) and attempt < max_rate_limit_retries:
                api_delay = parse_retry_delay_seconds(exc) if is_rate_limit_error(exc) else None
                wait_seconds = api_delay if api_delay is not None else float(2**attempt)
                logger.warning(
                    "Transient LLM error (%s); retrying in %.1fs (attempt %d/%d)",
                    type(exc).__name__,
                    wait_seconds,
                    attempt + 1,
                    max_rate_limit_retries,
                )
                sleep_fn(wait_seconds)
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
    min_interval_seconds: Optional[float] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    time_fn: Callable[[], float] = time.monotonic,
) -> tuple[T, list[str]]:
    """Invoke a chat model with Pydantic structured output, retries, pacing, and fallback model."""
    notes: list[str] = []
    last_error: Optional[Exception] = None

    def _attempt_model(model: BaseChatModel, label: str) -> Optional[T]:
        nonlocal last_error
        interval = (
            min_interval_seconds
            if min_interval_seconds is not None
            else _default_min_interval(model)
        )
        structured = model.with_structured_output(schema)
        for attempt in range(max_parse_retries + 1):
            try:
                raw = _invoke_with_429_retry(
                    lambda: structured.invoke(list(messages)),
                    max_rate_limit_retries=max_rate_limit_retries,
                    min_interval_seconds=interval,
                    sleep_fn=sleep_fn,
                    time_fn=time_fn,
                )
                if raw is None:
                    raise ValueError(f"{label} returned None for structured schema {schema.__name__}")
                if isinstance(raw, schema):
                    return raw
                return schema.model_validate(raw)
            except Exception as exc:
                if is_transient_llm_error(exc):
                    if is_daily_quota_error(exc):
                        with _EXHAUSTED_LOCK:
                            _EXHAUSTED_MODEL_IDS.add(id(model))
                    logger.warning("%s model transient failure for %s: %s", label, schema.__name__, exc)
                    last_error = exc
                    return None
                if isinstance(exc, (ValidationError, ValueError, TypeError)):
                    logger.warning(
                        "%s model structured output validation failed for %s (attempt %d): %s",
                        label,
                        schema.__name__,
                        attempt + 1,
                        exc,
                    )
                    last_error = exc
                    if attempt < max_parse_retries:
                        continue
                    return None
                logger.exception("Unexpected error from %s model for %s", label, schema.__name__)
                last_error = exc
                return None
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
            else f"Primary model failed for {schema.__name__}"
        )
        notes.append(f"{reason}; used fallback model.")
        parsed = _attempt_model(fallback_model, "fallback")
        if parsed is not None:
            return parsed, notes

    raise StructuredOutputError(
        f"Failed to produce valid {schema.__name__} after primary and fallback attempts."
    ) from last_error


def invoke_model_with_tools(
    bound_model: Any,
    messages: Sequence[BaseMessage],
    *,
    fallback_bound_model: Any = None,
    primary_model_id: Optional[int] = None,
    max_rate_limit_retries: int = 3,
    min_interval_seconds: Optional[float] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    time_fn: Callable[[], float] = time.monotonic,
) -> tuple[Any, list[str]]:
    """Invoke a tool-bound model under concurrency limits, pacing, 429 RetryInfo backoff, and fallback."""
    interval = (
        min_interval_seconds
        if min_interval_seconds is not None
        else _default_min_interval(bound_model)
    )
    with _EXHAUSTED_LOCK:
        primary_exhausted = primary_model_id is not None and primary_model_id in _EXHAUSTED_MODEL_IDS

    if primary_exhausted and fallback_bound_model is not None:
        resp = _invoke_with_429_retry(
            lambda: fallback_bound_model.invoke(list(messages)),
            max_rate_limit_retries=max_rate_limit_retries,
            min_interval_seconds=interval,
            sleep_fn=sleep_fn,
            time_fn=time_fn,
        )
        return resp, ["Primary model daily quota exhausted in fetch; used fallback model."]

    try:
        resp = _invoke_with_429_retry(
            lambda: bound_model.invoke(list(messages)),
            max_rate_limit_retries=max_rate_limit_retries,
            min_interval_seconds=interval,
            sleep_fn=sleep_fn,
            time_fn=time_fn,
        )
        return resp, []
    except Exception as exc:
        if fallback_bound_model is not None and is_transient_llm_error(exc):
            if is_daily_quota_error(exc) and primary_model_id is not None:
                with _EXHAUSTED_LOCK:
                    _EXHAUSTED_MODEL_IDS.add(primary_model_id)
            logger.warning("Primary tool model failed (%s); switching to fallback.", exc)
            resp = _invoke_with_429_retry(
                lambda: fallback_bound_model.invoke(list(messages)),
                max_rate_limit_retries=max_rate_limit_retries,
                min_interval_seconds=interval,
                sleep_fn=sleep_fn,
                time_fn=time_fn,
            )
            return resp, ["Primary model hit transient/rate-limit error in fetch; used fallback model."]
        raise
