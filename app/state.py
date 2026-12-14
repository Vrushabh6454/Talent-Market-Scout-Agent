"""Typed LangGraph state definitions and state reducers."""

from __future__ import annotations

import operator
from typing import Annotated, Optional, TypedDict

from app.schemas import (
    HiringRequest,
    MarketBrief,
    MarketStats,
    Posting,
    PostingSkills,
    QA,
    SearchPlan,
)


def merge_postings(
    left: Optional[dict[str, Posting]],
    right: Optional[dict[str, Posting]],
) -> dict[str, Posting]:
    """Merge posting maps keyed by posting ID without mutating inputs."""
    merged: dict[str, Posting] = dict(left or {})
    if right:
        merged.update(right)
    return merged


def merge_unique_ids(
    left: Optional[list[str]],
    right: Optional[list[str]],
) -> list[str]:
    """Append IDs while preserving insertion order and preventing duplicates."""
    seen: set[str] = set()
    merged: list[str] = []
    for item in (left or []) + (right or []):
        if item not in seen:
            seen.add(item)
            merged.append(item)
    return merged


class ScoutState(TypedDict, total=False):
    """Main LangGraph state for the Talent Market Scout Agent."""

    raw_request: str
    request: Optional[HiringRequest]
    is_clear: bool
    questions: list[str]
    qa_history: Annotated[list[QA], operator.add]
    clarify_rounds: int
    plan: Optional[SearchPlan]
    require_plan_approval: bool
    plan_approved: bool
    postings: Annotated[dict[str, Posting], merge_postings]
    relevant_ids: Annotated[list[str], merge_unique_ids]
    rejected_ids: Annotated[list[str], merge_unique_ids]
    retries: int
    search_success_count: Annotated[int, operator.add]
    search_failure_count: Annotated[int, operator.add]
    extractions: Annotated[list[PostingSkills], operator.add]
    skill_batches_total: Annotated[int, operator.add]
    skill_batches_failed: Annotated[int, operator.add]
    stats: Optional[MarketStats]
    brief: Optional[MarketBrief]
    notes: Annotated[list[str], operator.add]


class BatchWorkerState(TypedDict):
    """State passed to parallel analyse_batch workers via LangGraph Send."""

    postings: list[Posting]
    role: str
    batch_index: int


def make_initial_state(raw_request: str, *, require_plan_approval: bool = False) -> ScoutState:
    """Create a clean initial ScoutState for a new thread."""
    return ScoutState(
        raw_request=raw_request,
        request=None,
        is_clear=False,
        questions=[],
        qa_history=[],
        clarify_rounds=0,
        plan=None,
        require_plan_approval=require_plan_approval,
        plan_approved=False,
        postings={},
        relevant_ids=[],
        rejected_ids=[],
        retries=0,
        search_success_count=0,
        search_failure_count=0,
        extractions=[],
        skill_batches_total=0,
        skill_batches_failed=0,
        stats=None,
        brief=None,
        notes=[],
    )
