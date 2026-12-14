"""Phase 7 tests: Streamlit session helpers, UI controls, and pause/resume flow."""

from __future__ import annotations

import json
from contextlib import nullcontext
from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langgraph.types import Command

import streamlit_app
from app.graph import build_graph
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
from streamlit_app import execute_graph_step


class _UiFakeModel:
    def __init__(self, handler_fn):
        self._handler_fn = handler_fn

    def with_structured_output(self, schema: Any) -> "_UiFakeStructured":
        return _UiFakeStructured(self._handler_fn, schema)

    def bind_tools(self, _tools: list[Any]) -> "_UiFakeModel":
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        return self._handler_fn("tools", messages)


class _UiFakeStructured:
    def __init__(self, handler_fn, schema: Any):
        self._handler_fn = handler_fn
        self._schema = schema

    def invoke(self, messages: list[Any]) -> Any:
        return self._handler_fn(self._schema, messages)


def test_streamlit_execute_graph_step_handles_clarify_and_resume():
    def adzuna_handler(_: httpx.Request) -> httpx.Response:
        results = [
            {
                "id": f"ui_{i}",
                "title": f"Software Engineer {i}",
                "company": {"display_name": f"Co {i % 4}"},
                "location": {"display_name": "Austin, TX"},
                "description": "Python and SQL.",
                "created": "2026-12-10T10:00:00Z",
                "salary_min": 110000,
                "salary_max": 130000,
                "salary_is_predicted": 0,
            }
            for i in range(20)
        ]
        return httpx.Response(200, json={"count": 20, "results": results})

    adzuna = AdzunaClient(
        app_id="id",
        app_key="key",
        min_interval_seconds=0,
        http_client=httpx.Client(transport=httpx.MockTransport(adzuna_handler)),
    )

    intake_round = 0

    def model_handler(kind: Any, messages: list[Any]) -> Any:
        nonlocal intake_round
        if kind is ClarityCheck:
            intake_round += 1
            if intake_round == 1:
                return ClarityCheck(
                    is_clear=False,
                    request=HiringRequest(role="Engineer", location="Texas"),
                    questions=["Which field?", "Which city?"],
                )
            return ClarityCheck(
                is_clear=True,
                request=HiringRequest(role="Software Engineer", location="Austin, TX"),
            )
        if kind is SearchPlan:
            return SearchPlan(country="us", primary_title="Software Engineer", location="Austin, TX")
        if kind == "tools":
            return AIMessage(content="Fallback fetch")
        if kind is RelevanceBatch:
            payload = json.loads(messages[1].content.split("Postings JSON:\n", 1)[1])
            return RelevanceBatch(decisions=[RelevanceItem(id=item["id"], relevant=True) for item in payload])
        if kind is SkillBatch:
            payload = json.loads(messages[1].content.split("Postings JSON:\n", 1)[1])
            return SkillBatch(
                items=[PostingSkills(posting_id=item["posting_id"], skills=["Python", "SQL"]) for item in payload]
            )
        if kind is BriefText:
            return BriefText(
                summary="Austin Software Engineer market shows 20 active postings.",
                insight_drafts=[InsightDraft(fact_id="demand_volume", finding="20 active postings.")],
            )
        raise AssertionError(f"Unexpected schema: {kind}")

    graph = build_graph(
        primary_model=_UiFakeModel(model_handler),
        fallback_model=_UiFakeModel(model_handler),
        adzuna_client=adzuna,
    )

    first = execute_graph_step(graph, make_initial_state("Engineer, Texas"), "ui-thread-1")
    assert first["interrupt"] is not None
    assert first["interrupt"]["type"] == "clarify"
    assert first["brief"] is None

    second = execute_graph_step(graph, Command(resume=["Software", "Austin, TX"]), "ui-thread-1")
    assert second["interrupt"] is None
    assert second["brief"] is not None
    assert second["brief"].demand.relevant_count == 20


class _DummyCol:
    def __init__(self):
        self.captions: list[str] = []

    def metric(self, *_args, **_kwargs):
        return None

    def caption(self, text: str):
        self.captions.append(text)

    def download_button(self, *_args, **_kwargs):
        return None


class _DummySt:
    def __init__(self):
        self.session_state: dict[str, Any] = {}
        self.checkbox_calls: list[tuple[str, bool]] = []
        self.text_inputs: list[str] = []
        self.warnings: list[str] = []
        self.captions: list[str] = []
        self.all_cols: list[_DummyCol] = []

    def set_page_config(self, **_kwargs):
        return None

    def title(self, *_args, **_kwargs):
        return None

    def caption(self, text: str, *_args, **_kwargs):
        self.captions.append(text)
        return None

    def header(self, *_args, **_kwargs):
        return None

    @property
    def sidebar(self):
        return nullcontext()

    def checkbox(self, label: str, value: bool = False, **_kwargs) -> bool:
        self.checkbox_calls.append((label, value))
        return value

    def button(self, *_args, **_kwargs) -> bool:
        return False

    def form(self, *_args, **_kwargs):
        return nullcontext()

    def text_input(self, label: str, value: str = "", **_kwargs) -> str:
        self.text_inputs.append(label)
        return value

    def number_input(self, _label: str, value: int = 30, **_kwargs) -> int:
        return value

    def form_submit_button(self, *_args, **_kwargs) -> bool:
        return False

    def warning(self, text: str):
        self.warnings.append(text)

    def info(self, *_args, **_kwargs):
        return None

    def columns(self, n: int):
        cols = [_DummyCol() for _ in range(n)]
        if n == 4:
            self.metric_cols = cols
        self.all_cols.extend(cols)
        return cols

    def tabs(self, names: list[str]):
        return [nullcontext() for _ in names]

    def markdown(self, *_args, **_kwargs):
        return None

    def code(self, *_args, **_kwargs):
        return None

    def write(self, *_args, **_kwargs):
        return None

    def json(self, *_args, **_kwargs):
        return None

    def rerun(self):
        return None


def test_streamlit_main_renders_with_plan_approval_off_and_interrupt_forms(monkeypatch):
    dummy = _DummySt()
    monkeypatch.setattr(streamlit_app, "st", dummy)

    streamlit_app.main()
    assert ("Approve search plan before fetching", False) in dummy.checkbox_calls
    assert dummy.session_state["pending_interrupt"] is None

    # Verify clarify interrupt form renders questions cleanly
    streamlit_app._render_interrupt_form(
        {"type": "clarify", "round": 1, "questions": ["Which engineering field?", "Which city?"]},
        "thread-1",
    )
    assert "Clarification needed (round 1)" in dummy.warnings
    assert "Which engineering field?" in dummy.text_inputs
    assert "Which city?" in dummy.text_inputs

    # Verify friendly step names, fallback/failure warning banner, and Median Pay caption
    assert streamlit_app.friendly_step_name("analyse_batch") == "Extracting skills from postings"
    from app.schemas import Compensation, Demand, MarketBrief, Recommendations, RunNotes

    dummy.warnings.clear()
    brief = MarketBrief(
        summary="Test summary.",
        demand=Demand(
            relevant_count=40,
            posted_last_7_days=10,
            posted_last_30_days=40,
            share_last_7_days=0.25,
            share_last_30_days=1.0,
        ),
        compensation=Compensation(
            disclosed_count=8,
            disclosure_rate=0.20,
            currency="INR",
            median=1_200_000.0,
            p25=900_000.0,
            p75=1_500_000.0,
            confidence="Low",
        ),
        skills=[],
        skill_coverage_note="Skill analysis failed across 1 of 1 batch(es); skills could not be extracted.",
        insights=[],
        recommendations=Recommendations(
            suggested_title="AI Engineer",
            salary_band="INR 900,000–1,500,000",
            top_skills=[],
        ),
        outlook="Competitive",
        outlook_reason="Competitive demand.",
        run_notes=RunNotes(
            postings_fetched=40,
            postings_relevant=40,
            postings_with_any_skill=0,
            skill_batches_total=1,
            skill_batches_failed=1,
            assumptions=["Used fallback model."],
        ),
    )
    streamlit_app._render_brief(brief)
    assert len(dummy.warnings) == 1
    assert "Skill analysis failed" in dummy.warnings[0]
    assert "Used fallback model." in dummy.warnings[0]
    assert "8 postings · Low confidence" in dummy.metric_cols[1].captions
