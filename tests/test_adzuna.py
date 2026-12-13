"""Phase 2 tests: Adzuna HTTP client and content_and_artifact tool."""

from __future__ import annotations

import json
import httpx
from langchain_core.messages import ToolMessage

from app.tools.adzuna import AdzunaClient, make_search_jobs_tool


def _sample_adzuna_payload():
    return {
        "count": 42,
        "results": [
            {
                "id": "101",
                "title": "Data Analyst",
                "company": {"display_name": "Acme Analytics"},
                "location": {"display_name": "Bangalore, Karnataka"},
                "description": "Looking for SQL, Python, and Power BI skills in a long snippet.",
                "created": "2026-12-10T10:00:00Z",
                "salary_min": 800000,
                "salary_max": 1200000,
                "salary_is_predicted": "0",
                "redirect_url": "https://www.adzuna.in/details/101",
            },
            {
                "id": "102",
                "title": "Junior Data Analyst",
                "company": {"display_name": "Beta Corp"},
                "location": {"display_name": "Bangalore"},
                "description": "Excel and Tableau reporting role.",
                "created": "2026-12-09T09:00:00Z",
                "salary_min": 500000,
                "salary_max": 600000,
                "salary_is_predicted": 1,
                "redirect_url": "https://www.adzuna.in/details/102",
            },
        ],
    }


def test_adzuna_tool_content_and_artifact_and_enforced_plan_params():
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, json=_sample_adzuna_payload())

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = AdzunaClient(
        app_id="secret_id",
        app_key="secret_key",
        min_interval_seconds=0,
        http_client=http_client,
    )
    tool = make_search_jobs_tool(
        client,
        country="in",
        location="Bangalore",
        max_days_old=30,
    )

    # Confirm country, location, max_days_old are NOT exposed in the model schema
    schema_fields = set(tool.args_schema.model_fields.keys())
    assert schema_fields == {"what", "what_or", "title_only", "page"}

    tool_msg = tool.invoke(
        {
            "name": "search_jobs",
            "args": {"what": "Data Analyst", "title_only": True, "page": 1},
            "id": "call_1",
            "type": "tool_call",
        }
    )
    assert isinstance(tool_msg, ToolMessage)
    assert "Fetched 2 postings" in tool_msg.content
    assert "long snippet" not in tool_msg.content  # description hidden from LLM
    assert isinstance(tool_msg.artifact, list)
    assert len(tool_msg.artifact) == 2
    assert tool_msg.artifact[0]["salary_is_predicted"] is False
    assert tool_msg.artifact[1]["salary_is_predicted"] is True

    # Verify HTTP request enforced plan parameters in code
    req = captured_requests[0]
    assert "/v1/api/jobs/in/search/1" in req.url.path
    assert req.url.params["where"] == "Bangalore"
    assert req.url.params["max_days_old"] == "30"
    assert req.url.params["title_only"] == "1"
    assert req.url.params["results_per_page"] == "50"


def test_adzuna_query_cache_prevents_duplicate_http_calls():
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_sample_adzuna_payload())

    client = AdzunaClient(
        app_id="id",
        app_key="key",
        min_interval_seconds=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    first = client.search(country="in", what="Data Analyst", where="Bangalore")
    second = client.search(country="in", what="Data Analyst", where="Bangalore")
    assert calls == 1
    assert first["cached"] is False
    assert second["cached"] is True
    assert second["count"] == 2


def test_adzuna_retries_429_with_backoff_and_succeeds():
    attempts = 0
    sleeps: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(200, json=_sample_adzuna_payload())

    client = AdzunaClient(
        app_id="id",
        app_key="key",
        min_interval_seconds=0,
        max_retries=3,
        sleep_fn=sleeps.append,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    res = client.search(country="in", what="Data Analyst", where="Bangalore")
    assert res["ok"] is True
    assert attempts == 3
    assert sleeps == [1.0, 2.0]


def test_adzuna_timeout_returns_error_without_leaking_keys():
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"Timed out calling {request.url}", request=request)

    client = AdzunaClient(
        app_id="MY_SECRET_APP_ID",
        app_key="MY_SECRET_APP_KEY",
        min_interval_seconds=0,
        max_retries=2,
        sleep_fn=sleeps.append,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    res = client.search(country="in", what="Data Analyst", where="Bangalore")
    assert res["ok"] is False
    assert res["postings"] == []
    assert "MY_SECRET_APP_ID" not in res["error"]
    assert "MY_SECRET_APP_KEY" not in res["error"]
    assert sleeps == [1.0, 2.0]
