"""Phase 3 tests: LLM wrapper, dedupe, HITL clarify/approve_plan, and fetch tool loop."""

from __future__ import annotations

from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.logic.dedupe import dedupe_postings
from app.llm import StructuredOutputError, invoke_structured, reset_pacing_state
from app.nodes.approve_plan import approve_plan_node
from app.nodes.clarify import clarify_node
from app.nodes.fetch import make_fetch_node
from app.nodes.intake import make_intake_node
from app.nodes.plan_search import make_plan_search_node
from app.schemas import ClarityCheck, HiringRequest, Posting, SearchPlan
from app.state import ScoutState, make_initial_state
from app.tools.adzuna import AdzunaClient


class _FakeStructuredWrapper:
    def __init__(self, responses: list[Any]):
        self._responses = responses

    def invoke(self, _messages: list[Any]) -> Any:
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeChatModel:
    """Deterministic fake BaseChatModel for offline tests."""

    def __init__(self, structured_responses=None, tool_responses=None):
        self._structured_responses = list(structured_responses or [])
        self._tool_responses = list(tool_responses or [])
        self.bound_tools = []

    def with_structured_output(self, _schema: Any) -> _FakeStructuredWrapper:
        return _FakeStructuredWrapper(self._structured_responses)

    def bind_tools(self, tools: list[Any]) -> "_FakeChatModel":
        self.bound_tools = list(tools)
        return self

    def invoke(self, _messages: list[Any]) -> AIMessage:
        if self._tool_responses:
            return self._tool_responses.pop(0)
        return AIMessage(content="Done fetching.")


def test_dedupe_postings_by_id_and_normalized_signature():
    existing = {
        "1": Posting(id="1", title="Data Analyst", company="Acme Corp.", location="Bangalore"),
    }
    incoming = [
        Posting(id="1", title="Data Analyst", company="Acme Corp.", location="Bangalore"),
        Posting(id="2", title="data analyst!", company="Acme Corp", location="bangalore"),
        Posting(id="3", title="BI Analyst", company="Beta Inc", location="Bangalore"),
    ]
    new_map = dedupe_postings(incoming, existing=existing)
    assert list(new_map.keys()) == ["3"]


def test_invoke_structured_retries_429_and_uses_fallback():
    sleeps: list[float] = []
    primary = _FakeChatModel(
        structured_responses=[
            RuntimeError("429 RESOURCE_EXHAUSTED"),
            ValueError("malformed JSON"),
            ValueError("still malformed"),
            ValueError("third failure"),
        ]
    )
    fallback = _FakeChatModel(
        structured_responses=[
            HiringRequest(role="Data Analyst", location="Bangalore"),
        ]
    )
    result, notes = invoke_structured(
        HiringRequest,
        [],
        primary_model=primary,
        fallback_model=fallback,
        max_parse_retries=2,
        sleep_fn=sleeps.append,
    )
    assert result.role == "Data Analyst"
    assert sleeps == [1.0]
    assert any("fallback" in n.lower() for n in notes)


def test_invoke_structured_waits_for_api_retry_delay_and_paces():
    reset_pacing_state()
    sleeps: list[float] = []
    clock = [100.0]

    def fake_time() -> float:
        return clock[0]

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        clock[0] += sec

    primary = _FakeChatModel(
        structured_responses=[
            RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 12.6s."),
            HiringRequest(role="Data Analyst", location="Bangalore"),
        ]
    )
    res, _ = invoke_structured(
        HiringRequest,
        [],
        primary_model=primary,
        min_interval_seconds=4.0,
        sleep_fn=fake_sleep,
        time_fn=fake_time,
    )
    assert res.role == "Data Analyst"
    # First wait is 13.1s (12.6s + 0.5s margin); pacing sees 13.1s already elapsed so 0 extra wait
    assert sleeps == [13.1]

    # Immediate second call within 1.0s must pace by remaining 3.0s
    primary2 = _FakeChatModel(
        structured_responses=[HiringRequest(role="BI Analyst", location="Bangalore")]
    )
    clock[0] += 1.0
    invoke_structured(
        HiringRequest,
        [],
        primary_model=primary2,
        min_interval_seconds=4.0,
        sleep_fn=fake_sleep,
        time_fn=fake_time,
    )
    assert sleeps == [13.1, 3.0]
    reset_pacing_state()


def test_intake_plan_search_and_fetch_fall_back_cleanly_on_llm_errors():
    failing_llm = _FakeChatModel(
        structured_responses=[RuntimeError("RAW_LLM_SECRET_FAILURE")],
        tool_responses=[RuntimeError("RAW_TOOL_LLM_FAILURE")],
    )
    # 1. intake fallback
    intake = make_intake_node(failing_llm)
    intake_out = intake(make_initial_state("Data Analyst, Bangalore"))
    assert intake_out["is_clear"] is True
    assert intake_out["request"].role == "Data Analyst"
    assert intake_out["request"].location == "Bangalore"
    assert not any("RAW_LLM_SECRET_FAILURE" in n for n in intake_out["notes"])

    # 2. plan_search fallback
    failing_plan_llm = _FakeChatModel(
        structured_responses=[
            RuntimeError("RAW_PLAN_SECRET_FAILURE"),
            RuntimeError("RAW_PLAN_SECRET_FAILURE"),
            RuntimeError("RAW_PLAN_SECRET_FAILURE"),
        ]
    )
    plan_node = make_plan_search_node(failing_plan_llm)
    plan_out = plan_node({"request": intake_out["request"], "raw_request": "Data Analyst, Bangalore"})
    assert plan_out["plan"].country == "in"
    assert plan_out["plan"].location == "Bangalore"
    assert not any("RAW_PLAN_SECRET_FAILURE" in n for n in plan_out["notes"])

    # 2b. plan_search whole-word matching ('Lucknow' / 'Sauk' must NOT match 'uk')
    lucknow_plan = plan_node({"request": HiringRequest(role="Analyst", location="Lucknow, India"), "raw_request": "Analyst, Lucknow, India"})
    assert lucknow_plan["plan"].country == "in"
    sauk_plan = plan_node({"request": HiringRequest(role="Analyst", location="Sauk"), "raw_request": "Analyst, Sauk"})
    assert sauk_plan["plan"].country == "us"

    # 3. fetch fallback
    urls: list[str] = []
    adzuna = _mock_adzuna_client(urls)
    failing_fetch_llm = _FakeChatModel(tool_responses=[RuntimeError("RAW_FETCH_FAILURE")])
    fetch_node = make_fetch_node(failing_fetch_llm, adzuna)
    fetch_out = fetch_node({"plan": plan_out["plan"], "request": intake_out["request"], "postings": {}})
    assert len(fetch_out["postings"]) == 2
    assert fetch_out["search_success_count"] == 1
    assert not any("RAW_FETCH_FAILURE" in n for n in fetch_out["notes"])
def test_invoke_structured_raises_when_all_fail():
    primary = _FakeChatModel(structured_responses=[ValueError("bad"), ValueError("bad"), ValueError("bad")])
    fallback = _FakeChatModel(structured_responses=[ValueError("bad"), ValueError("bad"), ValueError("bad")])
    try:
        invoke_structured(HiringRequest, [], primary_model=primary, fallback_model=fallback, max_parse_retries=2)
        assert False, "Expected StructuredOutputError"
    except StructuredOutputError:
        pass


def _build_phase3_graph(fake_llm, adzuna_client):
    builder = StateGraph(ScoutState)
    builder.add_node("intake", make_intake_node(fake_llm))
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", make_plan_search_node(fake_llm))
    builder.add_node("approve_plan", approve_plan_node)
    builder.add_node("fetch", make_fetch_node(fake_llm, adzuna_client))

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        lambda s: "plan_search" if s.get("is_clear") else "clarify",
    )
    builder.add_edge("clarify", "intake")
    builder.add_conditional_edges(
        "plan_search",
        lambda s: "approve_plan" if s.get("require_plan_approval") else "fetch",
    )
    builder.add_edge("approve_plan", "fetch")
    builder.add_edge("fetch", END)
    return builder.compile(checkpointer=MemorySaver())


def _mock_adzuna_client(captured_urls: list[str]) -> AdzunaClient:
    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "count": 2,
                "results": [
                    {
                        "id": "p1",
                        "title": "Software Engineer",
                        "company": {"display_name": "TechCo"},
                        "location": {"display_name": "Austin, TX"},
                        "description": "Python and SQL.",
                    },
                    {
                        "id": "p2",
                        "title": "Backend Engineer",
                        "company": {"display_name": "CloudInc"},
                        "location": {"display_name": "Austin, TX"},
                        "description": "Go and Kubernetes.",
                    },
                ],
            },
        )

    return AdzunaClient(
        app_id="id",
        app_key="key",
        min_interval_seconds=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_phase3_clarify_pause_resume_and_fetch_without_plan_approval():
    captured_urls: list[str] = []
    adzuna = _mock_adzuna_client(captured_urls)

    fake_llm = _FakeChatModel(
        structured_responses=[
            # 1st intake: ambiguous
            ClarityCheck(
                is_clear=False,
                request=HiringRequest(role="Engineer", location="Texas"),
                questions=["Which engineering discipline?", "Whole state or a specific city?"],
            ),
            # 2nd intake after resume: clear
            ClarityCheck(
                is_clear=True,
                request=HiringRequest(role="Software Engineer", location="Austin, TX"),
                questions=[],
            ),
            # plan_search
            SearchPlan(
                country="us",
                primary_title="Software Engineer",
                title_variants=["Backend Engineer"],
                location="Austin, TX",
                broad_location="Texas",
                max_days_old=30,
            ),
        ],
        tool_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"what": "Software Engineer", "page": 1},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Fetched page 1."),
        ],
    )

    graph = _build_phase3_graph(fake_llm, adzuna)
    cfg = {"configurable": {"thread_id": "t-clarify"}}

    paused = graph.invoke(make_initial_state("Engineer, Texas"), cfg)
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["type"] == "clarify"

    resumed = graph.invoke(
        Command(resume=["Software Engineering", "Austin, TX"]),
        cfg,
    )
    assert "__interrupt__" not in resumed
    assert resumed["plan_approved"] is False  # plan approval OFF by default
    assert set(resumed["postings"].keys()) == {"p1", "p2"}
    assert len(resumed["qa_history"]) == 2
    assert "/v1/api/jobs/us/search/1" in captured_urls[0]


def test_phase3_plan_approval_enabled_with_edit_and_vague_answer_cap():
    captured_urls: list[str] = []
    adzuna = _mock_adzuna_client(captured_urls)

    fake_llm = _FakeChatModel(
        structured_responses=[
            ClarityCheck(is_clear=False, request=HiringRequest(role="Engineer", location="Texas"), questions=["Q1?"]),
            ClarityCheck(is_clear=False, request=HiringRequest(role="Engineer", location="Texas"), questions=["Q2?"]),
            # Round 2 completed -> intake forces proceed with assumption
            ClarityCheck(is_clear=False, request=HiringRequest(role="Engineer", location="Texas"), questions=["Q3?"]),
            SearchPlan(
                country="us",
                primary_title="Software Engineer",
                location="Texas",
                max_days_old=30,
            ),
        ],
        tool_responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "search_jobs", "args": {"what": "Software Engineer", "page": 1}, "id": "c1", "type": "tool_call"}],
            ),
            AIMessage(content="Done"),
        ],
    )

    graph = _build_phase3_graph(fake_llm, adzuna)
    cfg = {"configurable": {"thread_id": "t-cap-approve"}}

    p1 = graph.invoke(make_initial_state("Engineer, Texas", require_plan_approval=True), cfg)
    assert p1["__interrupt__"][0].value["type"] == "clarify"

    p2 = graph.invoke(Command(resume="not sure"), cfg)
    assert p2["__interrupt__"][0].value["type"] == "clarify"

    # After 2nd round, intake stops clarifying, creates plan, and pauses at approve_plan
    p3 = graph.invoke(Command(resume="still not sure"), cfg)
    assert p3["__interrupt__"][0].value["type"] == "approve_plan"
    assert any("Clarification limit" in n for n in p3["notes"])

    final = graph.invoke(
        Command(resume={"approved": True, "plan": {"location": "Dallas, TX"}}),
        cfg,
    )
    assert final["plan"].location == "Dallas, TX"
    assert final["plan_approved"] is True
    assert "where=Dallas" in captured_urls[0]
