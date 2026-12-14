"""End-to-end graph tests: >200 postings, number verification, failed data source, fallback."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langgraph.types import Command

from app.graph import build_graph, default_run_config
from app.render import render_brief_markdown
from app.schemas import (
    BriefText,
    ClarityCheck,
    HiringRequest,
    InsightDraft,
    PostingSkills,
    RelevanceBatch,
    RelevanceItem,
    SearchPlan,
    SkillBatch,
)
from app.state import make_initial_state
from app.tools.adzuna import AdzunaClient


class _GraphFakeModel:
    """Thread-safe fake chat model tracking max concurrent invocations."""

    def __init__(self, handler_fn):
        self._handler_fn = handler_fn
        self._lock = threading.Lock()
        self.active_calls = 0
        self.max_active_calls = 0

    def with_structured_output(self, schema: Any) -> "_GraphFakeStructured":
        return _GraphFakeStructured(self, schema)

    def bind_tools(self, _tools: list[Any]) -> "_GraphFakeModel":
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        return self._handler_fn("tools", messages)


class _GraphFakeStructured:
    def __init__(self, parent: _GraphFakeModel, schema: Any):
        self._parent = parent
        self._schema = schema

    def invoke(self, messages: list[Any]) -> Any:
        with self._parent._lock:
            self._parent.active_calls += 1
            self._parent.max_active_calls = max(
                self._parent.max_active_calls, self._parent.active_calls
            )
        try:
            return self._parent._handler_fn(self._schema, messages)
        finally:
            with self._parent._lock:
                self._parent.active_calls -= 1


def _fixed_now() -> datetime:
    return datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)


def test_full_graph_with_over_200_postings_and_number_grounding():
    total_postings = 225  # > 200 postings -> 6 batches

    def adzuna_handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.path.rstrip("/").split("/")[-1])
        start = (page - 1) * 50
        end = min(start + 50, total_postings)
        results = []
        for idx in range(start, end):
            has_real_salary = idx < 50
            results.append(
                {
                    "id": f"job_{idx}",
                    "title": f"Data Analyst #{idx}",
                    "company": {"display_name": f"Company {idx % 6}"},
                    "location": {"display_name": "Bangalore"},
                    "description": (
                        "General analyst duties."
                        if idx >= 200
                        else "Must know SQL, Python, and PowerBI."
                        if idx % 2 == 0
                        else "Looking for SQL and Excel."
                    ),
                    "created": "2026-12-10T10:00:00Z",
                    "salary_min": 800000 + (idx * 10000) if has_real_salary else None,
                    "salary_max": 1200000 + (idx * 10000) if has_real_salary else None,
                    "salary_is_predicted": 0,
                }
            )
        return httpx.Response(200, json={"count": total_postings, "results": results})

    adzuna = AdzunaClient(
        app_id="id",
        app_key="key",
        min_interval_seconds=0,
        http_client=httpx.Client(transport=httpx.MockTransport(adzuna_handler)),
    )

    tool_page_counter = 0

    def model_handler(kind: Any, messages: list[Any]) -> Any:
        nonlocal tool_page_counter
        if kind is ClarityCheck:
            return ClarityCheck(
                is_clear=True,
                request=HiringRequest(role="Data Analyst", location="Bangalore"),
            )
        if kind is SearchPlan:
            return SearchPlan(
                country="in",
                primary_title="Data Analyst",
                title_variants=["BI Analyst"],
                location="Bangalore",
                broad_location="Karnataka",
                max_days_old=30,
            )
        if kind == "tools":
            tool_page_counter += 1
            if tool_page_counter <= 5:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_jobs",
                            "args": {"what": "Data Analyst", "page": tool_page_counter},
                            "id": f"call_{tool_page_counter}",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(content="Fetched all 225 postings.")
        if kind is RelevanceBatch:
            payload = json.loads(messages[1].content.split("Postings JSON:\n", 1)[1])
            return RelevanceBatch(
                decisions=[RelevanceItem(id=item["id"], relevant=True) for item in payload]
            )
        if kind is SkillBatch:
            time.sleep(0.02)
            payload = json.loads(messages[1].content.split("Postings JSON:\n", 1)[1])
            items = []
            for item in payload:
                snippet = item["snippet"]
                skills = []
                if "SQL" in snippet:
                    skills.append("sql")
                if "Python" in snippet:
                    skills.append("python3")
                if "PowerBI" in snippet:
                    skills.append("powerbi")
                if "Excel" in snippet:
                    skills.append("ms excel")
                items.append(PostingSkills(posting_id=item["posting_id"], skills=skills))
            return SkillBatch(items=items)
        if kind is BriefText:
            return BriefText(
                summary="Bangalore has 999 fake roles.",  # must be rejected!
                insight_drafts=[
                    InsightDraft(fact_id="demand_volume", finding="Strong hiring demand with 225 relevant roles."),
                    InsightDraft(fact_id="skill_1", finding="SQL is requested in 200 postings."),
                    InsightDraft(fact_id="skill_2", finding="Power BI is requested in 777 postings."),  # fake number -> rejected!
                    InsightDraft(fact_id="bogus_id", finding="Unknown fact id -> rejected!"),
                ],
            )
        raise AssertionError(f"Unexpected schema: {kind}")

    fake_llm = _GraphFakeModel(model_handler)
    graph = build_graph(
        primary_model=fake_llm,
        fallback_model=fake_llm,
        adzuna_client=adzuna,
        now_fn=_fixed_now,
    )

    result = graph.invoke(
        make_initial_state("Data Analyst, Bangalore"),
        default_run_config("t-225"),
    )
    assert "__interrupt__" not in result
    assert fake_llm.max_active_calls <= 2

    brief = result["brief"]
    assert brief is not None
    assert brief.demand.relevant_count == 225
    assert "999" not in brief.summary  # ungrounded LLM summary was rejected
    assert "225 relevant postings" in brief.summary  # deterministic summary used
    assert brief.outlook == "Hard to fill"  # >= 100 rule computed in code
    assert brief.recommendations.suggested_title == "Data Analyst"
    assert "suggested_title" not in BriefText.model_fields
    assert brief.recommendations.top_skills == ["SQL", "Excel", "Power BI", "Python"]
    assert "INR" in brief.recommendations.salary_band
    assert brief.run_notes.postings_with_any_skill == 200

    # Insights use each fact's exact statement with real numbers, always including pay & top skills
    insight_ids = [i.fact_id for i in brief.insights]
    assert "demand_volume" in insight_ids
    assert "compensation_band" in insight_ids
    assert "skill_1" in insight_ids
    assert "skill_2" in insight_ids  # auto-included from top skills with real count 100
    assert "bogus_id" not in insight_ids
    by_fid = {i.fact_id: i for i in brief.insights}
    assert "200 of 225" in by_fid["skill_1"].finding
    assert "100 of 225" in by_fid["skill_2"].finding
    assert "INR" in by_fid["compensation_band"].finding
    assert by_fid["skill_1"].postings_count == 200
    assert by_fid["skill_1"].confidence == "High"
    assert any("ungrounded numbers" in a.lower() for a in brief.run_notes.assumptions)

    md = render_brief_markdown(brief)
    assert "200 of 225 relevant postings mentioned at least one skill" in md
    assert "Source: The Adzuna API" in md


def test_full_graph_all_searches_failed_gives_no_market_conclusion():
    def adzuna_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "server down"})

    adzuna = AdzunaClient(
        app_id="id",
        app_key="key",
        min_interval_seconds=0,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(adzuna_handler)),
    )

    def model_handler(kind: Any, _messages: list[Any]) -> Any:
        if kind is ClarityCheck:
            return ClarityCheck(
                is_clear=True,
                request=HiringRequest(role="Data Analyst", location="Bangalore"),
            )
        if kind is SearchPlan:
            return SearchPlan(country="in", primary_title="Data Analyst", location="Bangalore")
        if kind == "tools":
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "search_jobs", "args": {"what": "Data Analyst", "page": 1}, "id": "c1", "type": "tool_call"}
                ],
            )
        raise AssertionError(f"Unexpected call: {kind}")

    fake_llm = _GraphFakeModel(model_handler)
    graph = build_graph(primary_model=fake_llm, fallback_model=fake_llm, adzuna_client=adzuna)
    result = graph.invoke(make_initial_state("Data Analyst, Bangalore"), default_run_config("t-fail"))

    assert result["retries"] == 0  # skips broadening when data source failed
    brief = result["brief"]
    assert "data source failed" in brief.summary.lower()
    assert brief.outlook == "Unavailable"
    assert brief.recommendations.salary_band == "Unavailable — data source failed"


def test_full_graph_zero_postings_when_search_succeeds():
    def adzuna_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"count": 0, "results": []})

    adzuna = AdzunaClient(
        app_id="id",
        app_key="key",
        min_interval_seconds=0,
        http_client=httpx.Client(transport=httpx.MockTransport(adzuna_handler)),
    )

    def model_handler(kind: Any, _messages: list[Any]) -> Any:
        if kind is ClarityCheck:
            return ClarityCheck(
                is_clear=True,
                request=HiringRequest(role="Astronaut Chef", location="Remote Village"),
            )
        if kind is SearchPlan:
            return SearchPlan(
                country="us",
                primary_title="Astronaut Chef",
                location="Remote Village",
                broad_location="Alaska",
            )
        if kind == "tools":
            return AIMessage(content="No results.")
        raise AssertionError(f"Unexpected call: {kind}")

    fake_llm = _GraphFakeModel(model_handler)
    graph = build_graph(primary_model=fake_llm, fallback_model=fake_llm, adzuna_client=adzuna)

    result = graph.invoke(
        make_initial_state("Astronaut Chef, Remote Village"),
        default_run_config("t-zero"),
    )
    assert result["retries"] == 2
    brief = result["brief"]
    assert brief.demand.relevant_count == 0
    assert brief.outlook == "Unavailable"
    assert "Not enough evidence" in brief.summary


def test_full_graph_brief_fallback_hides_raw_exception_text():
    def adzuna_handler(_: httpx.Request) -> httpx.Response:
        results = [
            {
                "id": f"id_{i}",
                "title": f"Data Analyst {i}",
                "company": {"display_name": f"Co {i}"},
                "location": {"display_name": "Austin, TX"},
                "description": "SQL and Tableau required.",
                "created": "2026-12-10T10:00:00Z",
                "salary_min": 90000,
                "salary_max": 110000,
                "salary_is_predicted": 0,
            }
            for i in range(22)
        ]
        return httpx.Response(200, json={"count": 22, "results": results})

    adzuna = AdzunaClient(
        app_id="id",
        app_key="key",
        min_interval_seconds=0,
        http_client=httpx.Client(transport=httpx.MockTransport(adzuna_handler)),
    )

    intake_calls = 0

    def model_handler(kind: Any, messages: list[Any]) -> Any:
        nonlocal intake_calls
        if kind is ClarityCheck:
            intake_calls += 1
            if intake_calls == 1:
                return ClarityCheck(
                    is_clear=False,
                    request=HiringRequest(role="Analyst", location="Texas"),
                    questions=["Which analyst type?", "Which city in Texas?"],
                )
            return ClarityCheck(
                is_clear=True,
                request=HiringRequest(role="Data Analyst", location="Austin, TX"),
            )
        if kind is SearchPlan:
            return SearchPlan(country="us", primary_title="Data Analyst", location="Austin, TX")
        if kind == "tools":
            return AIMessage(content="Let fallback fetch.")
        if kind is RelevanceBatch:
            payload = json.loads(messages[1].content.split("Postings JSON:\n", 1)[1])
            return RelevanceBatch(
                decisions=[RelevanceItem(id=item["id"], relevant=True) for item in payload]
            )
        if kind is SkillBatch:
            payload = json.loads(messages[1].content.split("Postings JSON:\n", 1)[1])
            return SkillBatch(
                items=[PostingSkills(posting_id=item["posting_id"], skills=["SQL", "Tableau"]) for item in payload]
            )
        if kind is BriefText:
            raise ValueError("RAW_INTERNAL_EXCEPTION_SECRET_STRING")
        raise AssertionError(f"Unexpected schema: {kind}")

    fake_llm = _GraphFakeModel(model_handler)
    graph = build_graph(
        primary_model=fake_llm,
        fallback_model=fake_llm,
        adzuna_client=adzuna,
        now_fn=_fixed_now,
    )
    cfg = default_run_config("t-brief-fallback")
    paused = graph.invoke(make_initial_state("Analyst, Texas"), cfg)
    assert paused["__interrupt__"][0].value["type"] == "clarify"

    resumed = graph.invoke(Command(resume=["Data Analyst", "Austin, TX"]), cfg)
    brief = resumed["brief"]
    assert brief is not None
    assert brief.demand.relevant_count == 22
    assert brief.compensation.median == 100_000.0
    assert brief.outlook == "Favourable"
    assert any("templated brief fallback" in a.lower() for a in brief.run_notes.assumptions)
    # Raw exception text must never leak into the brief
    assert "RAW_INTERNAL_EXCEPTION_SECRET_STRING" not in brief.model_dump_json()


def test_failed_skill_batch_retries_and_reports_skill_analysis_failed():
    skill_attempts = 0

    def adzuna_handler(_: httpx.Request) -> httpx.Response:
        results = [
            {
                "id": f"sk_{i}",
                "title": f"Data Analyst {i}",
                "company": {"display_name": f"Co {i}"},
                "location": {"display_name": "Pune"},
                "description": "Python and SQL required.",
                "created": "2026-12-10T10:00:00Z",
                "salary_min": 900000,
                "salary_max": 1200000,
                "salary_is_predicted": 0,
            }
            for i in range(25)
        ]
        return httpx.Response(200, json={"count": 25, "results": results})

    adzuna = AdzunaClient(
        app_id="id",
        app_key="key",
        min_interval_seconds=0,
        http_client=httpx.Client(transport=httpx.MockTransport(adzuna_handler)),
    )

    def model_handler(kind: Any, messages: list[Any]) -> Any:
        nonlocal skill_attempts
        if kind is ClarityCheck:
            return ClarityCheck(
                is_clear=True,
                request=HiringRequest(role="Data Analyst", location="Pune"),
            )
        if kind is SearchPlan:
            return SearchPlan(country="in", primary_title="Data Analyst", location="Pune")
        if kind == "tools":
            return AIMessage(content="Fallback fetch")
        if kind is RelevanceBatch:
            payload = json.loads(messages[1].content.split("Postings JSON:\n", 1)[1])
            return RelevanceBatch(
                decisions=[RelevanceItem(id=item["id"], relevant=True) for item in payload]
            )
        if kind is SkillBatch:
            skill_attempts += 1
            raise RuntimeError("Simulated skill extraction failure")
        if kind is BriefText:
            return BriefText(
                summary="Found 25 relevant postings for Data Analyst in Pune.",
                insight_drafts=[InsightDraft(fact_id="demand_volume", finding="25 postings")],
            )
        raise AssertionError(f"Unexpected schema: {kind}")

    fake_llm = _GraphFakeModel(model_handler)
    graph = build_graph(
        primary_model=fake_llm,
        fallback_model=fake_llm,
        adzuna_client=adzuna,
        now_fn=_fixed_now,
    )
    result = graph.invoke(
        make_initial_state("Data Analyst, Pune"),
        default_run_config("t-skill-fail"),
    )
    brief = result["brief"]
    assert skill_attempts >= 2  # retried before failing
    assert brief.run_notes.skill_batches_total == 1
    assert brief.run_notes.skill_batches_failed == 1
    assert "skill analysis failed" in brief.skill_coverage_note.lower()
    assert "0 of 25 relevant postings mentioned" not in brief.skill_coverage_note.lower()

    md = render_brief_markdown(brief)
    assert "skill analysis failed" in md.lower()

