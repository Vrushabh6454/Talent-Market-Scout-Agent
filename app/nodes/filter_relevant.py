"""Relevance filtering node: classifies unchecked postings using widened location & relaxed seniority."""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from langchain_core.language_models import BaseChatModel

from app.config import BATCH_SIZE
from app.llm import invoke_structured
from app.prompts import build_filter_messages
from app.schemas import HiringRequest, Posting, RelevanceBatch, SearchPlan
from app.state import ScoutState

logger = logging.getLogger(__name__)


def make_filter_relevant_node(
    primary_model: BaseChatModel,
    fallback_model: Optional[BaseChatModel] = None,
    *,
    batch_size: int = BATCH_SIZE,
) -> Callable[[ScoutState], dict[str, Any]]:
    """Create the filter_relevant LangGraph node."""

    def filter_relevant_node(state: ScoutState) -> dict[str, Any]:
        postings: dict[str, Posting] = state.get("postings") or {}
        already_checked = set(state.get("relevant_ids") or []) | set(state.get("rejected_ids") or [])
        unchecked = [p for pid, p in postings.items() if pid not in already_checked]

        if not unchecked:
            return {"relevant_ids": [], "rejected_ids": [], "notes": []}

        plan: Optional[SearchPlan] = state.get("plan")
        relaxed_seniority = bool(plan.relaxed_seniority) if plan else False
        base_request = state.get("request") or HiringRequest(
            role=plan.primary_title if plan else state.get("raw_request", ""),
            location=plan.location if plan else "",
        )

        # After widening location, give filter_relevant the new plan location.
        if plan and plan.location_widened:
            widened_loc = plan.location or f"country-wide ({plan.country})"
            effective_request = base_request.model_copy(update={"location": widened_loc})
        else:
            effective_request = base_request

        newly_relevant: list[str] = []
        newly_rejected: list[str] = []
        notes: list[str] = []

        for start in range(0, len(unchecked), batch_size):
            batch = unchecked[start : start + batch_size]
            batch_ids = [p.id for p in batch]
            messages = build_filter_messages(
                effective_request,
                batch,
                relaxed_seniority=relaxed_seniority,
            )

            try:
                result, llm_notes = invoke_structured(
                    RelevanceBatch,
                    messages,
                    primary_model=primary_model,
                    fallback_model=fallback_model,
                )
                notes.extend(llm_notes)
                decision_map = {item.id: item.relevant for item in result.decisions}
                for pid in batch_ids:
                    if decision_map.get(pid, False):
                        newly_relevant.append(pid)
                    else:
                        newly_rejected.append(pid)
            except Exception as exc:
                logger.warning("Relevance filter batch failed: %s", exc)
                notes.append(
                    "Relevance filter batch unavailable; kept batch postings conservatively."
                )
                newly_relevant.extend(batch_ids)

        return {
            "relevant_ids": newly_relevant,
            "rejected_ids": newly_rejected,
            "notes": notes,
        }

    return filter_relevant_node
