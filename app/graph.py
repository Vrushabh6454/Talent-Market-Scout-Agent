"""Main LangGraph StateGraph assembly, routing decisions, and run config."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Optional, Union

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.config import (
    BATCH_SIZE,
    MAX_BATCH_CONCURRENCY,
    MAX_BROADEN_RETRIES,
    MIN_RELEVANT_POSTINGS,
    get_settings,
)
from app.llm import build_chat_model
from app.nodes.aggregate import make_aggregate_node
from app.nodes.analyse_batch import make_analyse_batch_node
from app.nodes.approve_plan import approve_plan_node
from app.nodes.broaden import broaden_node
from app.nodes.clarify import clarify_node
from app.nodes.fetch import make_fetch_node
from app.nodes.filter_relevant import make_filter_relevant_node
from app.nodes.intake import make_intake_node
from app.nodes.plan_search import make_plan_search_node
from app.nodes.write_brief import make_write_brief_node
from app.state import ScoutState
from app.tools.adzuna import AdzunaClient

_ALLOWED_MSGPACK_SCHEMAS = [
    ("app.schemas", name)
    for name in (
        "HiringRequest",
        "QA",
        "SearchPlan",
        "Posting",
        "PostingSkills",
        "EmployerCount",
        "Demand",
        "Compensation",
        "SkillCount",
        "Fact",
        "MarketStats",
        "Recommendations",
        "Insight",
        "RunNotes",
        "MarketBrief",
    )
]


def default_run_config(thread_id: str) -> dict[str, Any]:
    """Return RunnableConfig with thread_id and top-level max_concurrency=2."""
    return {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": MAX_BATCH_CONCURRENCY,
    }


def route_after_intake(state: ScoutState) -> str:
    """Route to plan_search when request is clear, otherwise pause at clarify."""
    return "plan_search" if state.get("is_clear") else "clarify"


def route_after_plan(state: ScoutState) -> str:
    """Route to approve_plan only when require_plan_approval is True (OFF by default)."""
    return "approve_plan" if state.get("require_plan_approval") else "fetch"


def route_after_filter(state: ScoutState) -> Union[str, list[Send]]:
    """Route to write_brief on total search failure, broaden, or parallel Send(analyse_batch)."""
    relevant_ids = state.get("relevant_ids") or []
    retries = int(state.get("retries", 0))
    all_searches_failed = (
        int(state.get("search_success_count", 0)) == 0
        and int(state.get("search_failure_count", 0)) > 0
    )

    if all_searches_failed and len(relevant_ids) == 0:
        return "write_brief"

    if len(relevant_ids) < MIN_RELEVANT_POSTINGS and retries < MAX_BROADEN_RETRIES:
        return "broaden"

    if len(relevant_ids) == 0:
        return "write_brief"

    postings = state.get("postings") or {}
    relevant_postings = [postings[pid] for pid in relevant_ids if pid in postings]
    request = state.get("request")
    plan = state.get("plan")
    role = (
        request.role
        if request
        else (plan.primary_title if plan else state.get("raw_request", "Role"))
    )

    sends: list[Send] = []
    for batch_index, start in enumerate(range(0, len(relevant_postings), BATCH_SIZE)):
        chunk = relevant_postings[start : start + BATCH_SIZE]
        sends.append(
            Send(
                "analyse_batch",
                {
                    "postings": chunk,
                    "role": role,
                    "batch_index": batch_index,
                },
            )
        )
    return sends


def build_graph(
    *,
    primary_model: Optional[BaseChatModel] = None,
    fallback_model: Optional[BaseChatModel] = None,
    adzuna_client: Optional[AdzunaClient] = None,
    checkpointer: Optional[MemorySaver] = None,
    now_fn: Optional[Callable[[], datetime]] = None,
):
    """Compile the full Talent Market Scout LangGraph with MemorySaver checkpointer."""
    settings = get_settings()
    primary = primary_model or build_chat_model(settings.llm_model, settings=settings)
    fallback = fallback_model or build_chat_model(settings.llm_fallback_model, settings=settings)
    client = adzuna_client or AdzunaClient()
    saver = checkpointer or MemorySaver(
        serde=JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK_SCHEMAS)
    )

    builder = StateGraph(ScoutState)
    builder.add_node("intake", make_intake_node(primary, fallback))
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", make_plan_search_node(primary, fallback))
    builder.add_node("approve_plan", approve_plan_node)
    builder.add_node("fetch", make_fetch_node(primary, client, fallback_model=fallback))
    builder.add_node("filter_relevant", make_filter_relevant_node(primary, fallback))
    builder.add_node("broaden", broaden_node)
    builder.add_node("analyse_batch", make_analyse_batch_node(primary, fallback))
    builder.add_node("aggregate", make_aggregate_node(now_fn=now_fn))
    builder.add_node("write_brief", make_write_brief_node(primary, fallback))

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"plan_search": "plan_search", "clarify": "clarify"},
    )
    builder.add_edge("clarify", "intake")
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {"approve_plan": "approve_plan", "fetch": "fetch"},
    )
    builder.add_edge("approve_plan", "fetch")
    builder.add_edge("fetch", "filter_relevant")
    builder.add_conditional_edges(
        "filter_relevant",
        route_after_filter,
        ["broaden", "write_brief", "analyse_batch"],
    )
    builder.add_edge("broaden", "fetch")
    builder.add_edge("analyse_batch", "aggregate")
    builder.add_edge("aggregate", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=saver)
