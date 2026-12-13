"""Phase 6 tests: CLI argument parsing, interrupt loops, and sample file saving."""

from __future__ import annotations

import json
from typing import Any

import httpx
from langchain_core.messages import AIMessage

from app.graph import build_graph
from app.schemas import (
    BriefText,
    ClarityCheck,
    HiringRequest,
    InsightDraft,
    PostingSkills,
    Recommendations,
    RelevanceBatch,
    RelevanceItem,
    SearchPlan,
    SkillBatch,
)
from app.tools.adzuna import AdzunaClient
from cli import build_parser, run_cli


class _CliFakeModel:
    def __init__(self, handler_fn):
        self._handler_fn = handler_fn

    def with_structured_output(self, schema: Any) -> "_CliFakeStructured":
        return _CliFakeStructured(self._handler_fn, schema)

    def bind_tools(self, _tools: list[Any]) -> "_CliFakeModel":
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        return self._handler_fn("tools", messages)


class _CliFakeStructured:
    def __init__(self, handler_fn, schema: Any):
        self._handler_fn = handler_fn
        self._schema = schema

    def invoke(self, messages: list[Any]) -> Any:
        return self._handler_fn(self._schema, messages)


def test_cli_parser_approve_plan_defaults_false_and_enables_with_flag():
    parser = build_parser()
    default_args = parser.parse_args(["Data Analyst, Bangalore"])
    assert default_args.approve_plan is False

    enabled_args = parser.parse_args(["Data Analyst, Bangalore", "--approve-plan", "--save-sample", "demo"])
    assert enabled_args.approve_plan is True
    assert enabled_args.save_sample == "demo"


def test_cli_interactive_clarify_and_approve_plan_save_sample(tmp_path):
    captured_urls: list[str] = []

    def adzuna_handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        results = [
            {
                "id": f"job_{i}",
                "title": f"Software Engineer {i}",
                "company": {"display_name": f"Co {i % 3}"},
                "location": {"display_name": "Austin, TX"},
                "description": "Python and SQL required.",
                "created": "2026-12-10T10:00:00Z",
                "salary_min": 120000,
                "salary_max": 140000,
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
                    questions=["Which engineering field?", "Whole state or a specific city?"],
                )
            return ClarityCheck(
                is_clear=True,
                request=HiringRequest(role="Software Engineer", location="Austin, TX"),
            )
        if kind is SearchPlan:
            return SearchPlan(country="us", primary_title="Software Engineer", location="Austin, TX")
        if kind == "tools":
            return AIMessage(content="Use fallback fetch.")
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
                summary="Austin has steady Software Engineer demand.",
                insight_drafts=[InsightDraft(fact_id="demand_volume", finding="20 relevant roles active.")],
                recommendations=Recommendations(
                    suggested_title="Software Engineer",
                    salary_band="USD 130,000",
                    top_skills=["Python", "SQL"],
                ),
                outlook="Competitive",
                outlook_reason="Steady demand across employers (posting demand only).",
            )
        raise AssertionError(f"Unexpected call: {kind}")

    graph = build_graph(
        primary_model=_CliFakeModel(model_handler),
        fallback_model=_CliFakeModel(model_handler),
        adzuna_client=adzuna,
    )

    # User answers Q1, Q2, then edits location in approve_plan (primary_title="", location="Dallas, TX", max_days_old="")
    answers_iter = iter(["Software", "Austin, TX", "", "Dallas, TX", ""])
    printed: list[str] = []

    brief = run_cli(
        "Engineer, Texas",
        approve_plan=True,
        save_sample="engineer_texas",
        output_dir=str(tmp_path),
        graph=graph,
        input_fn=lambda _prompt: next(answers_iter),
        print_fn=printed.append,
    )

    assert brief.demand.relevant_count == 20
    assert len(brief.run_notes.questions_asked) == 2
    assert "where=Dallas" in captured_urls[0]
    assert (tmp_path / "engineer_texas.json").exists()
    assert (tmp_path / "engineer_texas.md").exists()
    assert any("Talent Market Brief" in line for line in printed)
