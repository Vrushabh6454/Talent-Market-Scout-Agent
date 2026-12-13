"""Adzuna Jobs API HTTP client and LangChain content_and_artifact tool."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Optional

import httpx
from langchain_core.tools import BaseTool, tool

from app.config import (
    ADZUNA_BASE_URL,
    ADZUNA_MAX_RETRIES,
    ADZUNA_MIN_INTERVAL_SECONDS,
    ADZUNA_RESULTS_PER_PAGE,
    ADZUNA_TIMEOUT_SECONDS,
    get_settings,
)
from app.schemas import Posting

logger = logging.getLogger(__name__)


def _parse_bool_flag(value: Any) -> bool:
    """Parse Adzuna boolean/string/int flags such as salary_is_predicted."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return False


def _to_optional_float(value: Any) -> Optional[float]:
    """Safely convert numeric or numeric-string salary values to float."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_posting(raw: dict[str, Any]) -> Posting:
    """Convert one raw Adzuna JSON result object into a Posting schema."""
    company_obj = raw.get("company") or {}
    location_obj = raw.get("location") or {}
    company_name = (
        company_obj.get("display_name")
        if isinstance(company_obj, dict)
        else str(company_obj)
    ) or "Unknown"
    location_name = (
        location_obj.get("display_name")
        if isinstance(location_obj, dict)
        else str(location_obj)
    ) or ""

    return Posting(
        id=str(raw.get("id", "")),
        title=str(raw.get("title") or "").strip(),
        company=str(company_name).strip() or "Unknown",
        location=str(location_name).strip(),
        description=str(raw.get("description") or "").strip(),
        created=raw.get("created"),
        salary_min=_to_optional_float(raw.get("salary_min")),
        salary_max=_to_optional_float(raw.get("salary_max")),
        salary_is_predicted=_parse_bool_flag(raw.get("salary_is_predicted", False)),
        redirect_url=raw.get("redirect_url"),
    )


class AdzunaClient:
    """Resilient HTTP client for the Adzuna Jobs search API."""

    def __init__(
        self,
        app_id: Optional[str] = None,
        app_key: Optional[str] = None,
        *,
        timeout: float = ADZUNA_TIMEOUT_SECONDS,
        min_interval_seconds: float = ADZUNA_MIN_INTERVAL_SECONDS,
        max_retries: int = ADZUNA_MAX_RETRIES,
        http_client: Optional[httpx.Client] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        settings = get_settings()
        self._app_id = app_id if app_id is not None else settings.adzuna_app_id
        self._app_key = app_key if app_key is not None else settings.adzuna_app_key
        self._timeout = timeout
        self._min_interval = min_interval_seconds
        self._max_retries = max_retries
        self._http_client = http_client or httpx.Client(timeout=timeout)
        self._owns_client = http_client is None
        self._sleep = sleep_fn
        self._time = time_fn
        self._lock = threading.Lock()
        self._last_request_ts: Optional[float] = None
        self._cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    def close(self) -> None:
        """Close the owned httpx.Client."""
        if self._owns_client:
            self._http_client.close()

    def _sanitize_error(self, message: str) -> str:
        """Ensure API credentials never appear in returned error strings."""
        sanitized = message
        for secret in (self._app_id, self._app_key):
            if secret:
                sanitized = sanitized.replace(secret, "***")
        return sanitized

    def _throttle(self) -> None:
        """Enforce minimum spacing between outbound Adzuna API requests."""
        if self._min_interval <= 0:
            return
        with self._lock:
            now = self._time()
            if self._last_request_ts is not None:
                elapsed = now - self._last_request_ts
                if elapsed < self._min_interval:
                    self._sleep(self._min_interval - elapsed)
            self._last_request_ts = self._time()

    def search(
        self,
        *,
        country: str,
        what: str,
        where: str = "",
        what_or: str = "",
        title_only: bool = False,
        max_days_old: int = 30,
        page: int = 1,
        results_per_page: int = ADZUNA_RESULTS_PER_PAGE,
    ) -> dict[str, Any]:
        """Search Adzuna postings with caching, throttling, and retry/backoff."""
        country_code = country.strip().lower()
        cache_key = (
            country_code,
            what.strip(),
            where.strip(),
            what_or.strip(),
            bool(title_only),
            int(max_days_old),
            int(page),
            int(results_per_page),
        )
        if cache_key in self._cache:
            cached = dict(self._cache[cache_key])
            cached["cached"] = True
            return cached

        if not self._app_id or not self._app_key:
            return {
                "ok": False,
                "count": 0,
                "total_available": None,
                "postings": [],
                "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment.",
                "cached": False,
            }

        url = f"{ADZUNA_BASE_URL}/{country_code}/search/{int(page)}"
        params: dict[str, Any] = {
            "app_id": self._app_id,
            "app_key": self._app_key,
            "what": what.strip(),
            "max_days_old": int(max_days_old),
            "results_per_page": int(results_per_page),
        }
        if where.strip():
            params["where"] = where.strip()
        if what_or.strip():
            params["what_or"] = what_or.strip()
        if title_only:
            params["title_only"] = "1"

        last_error = "Unknown error"
        for attempt in range(self._max_retries + 1):
            self._throttle()
            try:
                response = self._http_client.get(url, params=params)
                status = response.status_code
                if status == 429 or 500 <= status < 600:
                    last_error = f"Adzuna API returned HTTP {status}"
                    logger.warning("Adzuna transient HTTP %s on %s page %s", status, country_code, page)
                    if attempt < self._max_retries:
                        self._sleep(float(2**attempt))
                        continue
                    return {
                        "ok": False,
                        "count": 0,
                        "total_available": None,
                        "postings": [],
                        "error": last_error,
                        "cached": False,
                    }

                if status >= 400:
                    logger.warning("Adzuna client HTTP %s on %s page %s", status, country_code, page)
                    return {
                        "ok": False,
                        "count": 0,
                        "total_available": None,
                        "postings": [],
                        "error": f"Adzuna API returned HTTP {status}",
                        "cached": False,
                    }

                payload = response.json()
                raw_results = payload.get("results") or []
                postings = [_parse_posting(item).model_dump() for item in raw_results if item.get("id")]
                result = {
                    "ok": True,
                    "count": len(postings),
                    "total_available": payload.get("count"),
                    "postings": postings,
                    "error": None,
                    "cached": False,
                }
                self._cache[cache_key] = result
                return dict(result)
            except (httpx.TimeoutException, httpx.TransportError, ValueError) as exc:
                sanitized_exc = self._sanitize_error(f"{type(exc).__name__}: {exc}")
                logger.warning("Adzuna request error on %s page %s: %s", country_code, page, sanitized_exc)
                last_error = "Adzuna API request timed out or failed."
                if attempt < self._max_retries:
                    self._sleep(float(2**attempt))
                    continue

        return {
            "ok": False,
            "count": 0,
            "total_available": None,
            "postings": [],
            "error": last_error,
            "cached": False,
        }


def make_search_jobs_tool(
    client: AdzunaClient,
    *,
    country: str,
    location: str,
    max_days_old: int,
) -> BaseTool:
    """Create a search_jobs tool where code enforces country, location, and max_days_old."""

    @tool("search_jobs", response_format="content_and_artifact")
    def search_jobs(
        what: str,
        what_or: str = "",
        title_only: bool = False,
        page: int = 1,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Search real job postings using the pre-configured country, location, and date window.

        Args:
            what: Required job title or primary keywords.
            what_or: Optional space-separated alternative keywords (any may match).
            title_only: If True, match keywords in job titles only.
            page: 1-based result page number.
        """
        result = client.search(
            country=country,
            what=what,
            where=location,
            what_or=what_or,
            title_only=title_only,
            max_days_old=max_days_old,
            page=page,
        )
        if not result["ok"]:
            summary = f"Search failed for '{what}' (page {page}): {result['error']}"
            return summary, []

        postings: list[dict[str, Any]] = result["postings"]
        sample_titles = [p["title"] for p in postings[:5] if p.get("title")]
        sample_text = "; ".join(sample_titles) if sample_titles else "none"
        total_avail = result.get("total_available")
        avail_note = f" (total available on Adzuna: {total_avail})" if total_avail is not None else ""
        cache_note = " [cached]" if result.get("cached") else ""
        summary = (
            f"Fetched {len(postings)} postings for '{what}' in '{location or country}' "
            f"(page {page}, last {max_days_old} days){avail_note}{cache_note}. "
            f"Sample titles: {sample_text}"
        )
        return summary, postings

    return search_jobs
