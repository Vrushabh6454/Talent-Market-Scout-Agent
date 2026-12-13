"""Phase 4 tests: relevance filtering, rejected_ids tracking, and broadening loop."""

from __future__ import annotations

from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.config import MAX_BROADEN_RETRIES, MIN_RELEVANT_POSTINGS
from app.nodes.broaden import broaden_node
from app.nodes.fetch import make_fetch_node
from app.nodes.filter_relevant import make_filter_relevant_node
from app.schemas import HiringRequest, Posting, RelevanceBatch, RelevanceItem, SearchPlan
from app.state import ScoutState, make_initial_state
from app.tools.adzuna import AdzunaClient


class _RecordingWrapper:
    def __init__(self, responses: list[Any], recorded_messages: list[Any]):
        self._responses = responses
        self._recorded = recorded_messages

    def invoke(self, messages: list[Any]) -> Any:
        self._recorded.append(messages)
        return self._responses.pop(0)


class _RecordingFakeModel:
    def __init__(self, structured_responses=None, tool_responses=None):
        self._structured_responses = list(structured_responses or [])
        self._tool_responses = list(tool_responses or [])
        self.recorded_structured_messages: list[Any] = []

    def with_structured_output(self, _schema: Any) -> _RecordingWrapper:
        return _RecordingWrapper(self._structured_responses, self.recorded_structured_messages)

    def bind_tools(self, _tools: list[Any]) -> "_RecordingFakeModel":
        return self

    def invoke(self, _messages: list[Any]) -> AIMessage:
        if self._tool_responses:
            return self._tool_responses.pop(0)
        return AIMessage(content="Done")


def test_filter_relevant_skips_already_relevant_and_rejected_ids():
    fake_llm = _RecordingFakeModel(
        structured_responses=[
            RelevanceBatch(
                decisions=[
                    RelevanceItem(id="p3", relevant=True),
                    RelevanceItem(id="p4", relevant=False),
                ]
            )
        ]
    )
    node = make_filter_relevant_node(fake_llm)
    state: ScoutState = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore"),
        "plan": SearchPlan(country="in", primary_title="Data Analyst", location="Bangalore"),
        "postings": {
            "p1": Posting(id="p1", title="Data Analyst"),
            "p2": Posting(id="p2", title="HR Manager"),
            "p3": Posting(id="p3", title="BI Data Analyst"),
            "p4": Posting(id="p4", title="Sales Executive"),
        },
        "relevant_ids": ["p1"],
        "rejected_ids": ["p2"],
    }

    out = node(state)
    assert out["relevant_ids"] == ["p3"]
    assert out["rejected_ids"] == ["p4"]

    # Verify only p3 and p4 were sent to the LLM (p1 and p2 were NOT re-filtered)
    sent_human_text = fake_llm.recorded_structured_messages[0][1].content
    assert '"id": "p3"' in sent_human_text
    assert '"id": "p4"' in sent_human_text
    assert '"id": "p1"' not in sent_human_text
    assert '"id": "p2"' not in sent_human_text


def test_broaden_step_1_relaxes_seniority_in_plan_and_filter_prompt():
    plan = SearchPlan(
        country="in",
        primary_title="Senior Data Analyst",
        title_variants=["Data Analyst", "BI Analyst"],
        location="Bangalore",
        broad_location="Karnataka",
        max_days_old=30,
    )
    step1_out = broaden_node({"plan": plan, "retries": 0})
    updated_plan = step1_out["plan"]

    assert updated_plan.primary_title == "Data Analyst"
    assert updated_plan.relaxed_seniority is True
    assert updated_plan.max_days_old == 60
    assert step1_out["retries"] == 1
    assert any("relaxed seniority" in n.lower() for n in step1_out["notes"])

    # Verify staff/lead/associate are NOT stripped when part of the role name
    for preserved in ("Chief of Staff", "Team Lead", "Sales Associate", "Staff Engineer"):
        kept_out = broaden_node({"plan": SearchPlan(country="us", primary_title=preserved, location="Austin"), "retries": 0})
        assert kept_out["plan"].primary_title == preserved

    # Confirm filter_relevant receives the relaxed seniority instruction AND widened location
    fake_llm = _RecordingFakeModel(
        structured_responses=[RelevanceBatch(decisions=[RelevanceItem(id="p10", relevant=True)])]
    )
    filter_node = make_filter_relevant_node(fake_llm)
    widened_plan = updated_plan.model_copy(update={"location": "Karnataka", "location_widened": True})
    filter_node(
        {
            "request": HiringRequest(role="Data Analyst", location="Bangalore", seniority="Senior"),
            "plan": widened_plan,
            "postings": {"p10": Posting(id="p10", title="Data Analyst")},
            "relevant_ids": [],
            "rejected_ids": [],
        }
    )
    system_prompt = fake_llm.recorded_structured_messages[0][0].content
    human_prompt = fake_llm.recorded_structured_messages[0][1].content
    assert "RELAXED" in system_prompt
    assert "Target location: Karnataka" in human_prompt


def test_broaden_loop_stops_after_at_most_two_retries():
    fetch_calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal fetch_calls
        fetch_calls += 1
        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": f"niche_{fetch_calls}",
                        "title": f"Niche Quantum Analyst {fetch_calls}",
                        "company": {"display_name": f"RareCo {fetch_calls}"},
                        "location": {"display_name": "SmallTown"},
                        "description": "Quantum analytics.",
                    }
                ],
            },
        )

    adzuna = AdzunaClient(
        app_id="id",
        app_key="key",
        min_interval_seconds=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    fake_llm = _RecordingFakeModel(
        tool_responses=[
            AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "Quantum Analyst", "page": 1}, "id": "t1", "type": "tool_call"}]),
            AIMessage(content="done"),
            AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "Quantum Analyst", "page": 1}, "id": "t2", "type": "tool_call"}]),
            AIMessage(content="done"),
            AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "Quantum Analyst", "page": 1}, "id": "t3", "type": "tool_call"}]),
            AIMessage(content="done"),
        ],
        structured_responses=[
            RelevanceBatch(decisions=[RelevanceItem(id="niche_1", relevant=True)]),
            RelevanceBatch(decisions=[RelevanceItem(id="niche_2", relevant=True)]),
            RelevanceBatch(decisions=[RelevanceItem(id="niche_3", relevant=True)]),
        ],
    )

    builder = StateGraph(ScoutState)
    builder.add_node("fetch", make_fetch_node(fake_llm, adzuna))
    builder.add_node("filter_relevant", make_filter_relevant_node(fake_llm))
    builder.add_node("broaden", broaden_node)

    builder.add_edge(START, "fetch")
    builder.add_edge("fetch", "filter_relevant")
    builder.add_conditional_edges(
        "filter_relevant",
        lambda s: (
            "broaden"
            if len(s.get("relevant_ids") or []) < MIN_RELEVANT_POSTINGS
            and int(s.get("retries", 0)) < MAX_BROADEN_RETRIES
            else END
        ),
    )
    builder.add_edge("broaden", "fetch")

    graph = builder.compile(checkpointer=MemorySaver())
    init_state = make_initial_state("Senior Quantum Analyst, SmallTown")
    init_state["request"] = HiringRequest(role="Quantum Analyst", location="SmallTown", seniority="Senior")
    init_state["plan"] = SearchPlan(
        country="us",
        primary_title="Senior Quantum Analyst",
        title_variants=["Quantum Analyst"],
        location="SmallTown",
        broad_location="Texas",
        max_days_old=30,
    )

    final = graph.invoke(init_state, {"configurable": {"thread_id": "t-broaden-cap"}})
    assert final["retries"] == 2
    assert fetch_calls == 3  # initial fetch + 2 broadened fetches
    assert len(final["relevant_ids"]) == 3
    assert final["plan"].location == "Texas"
    assert final["plan"].location_widened is True
    assert final["plan"].max_days_old == 90
