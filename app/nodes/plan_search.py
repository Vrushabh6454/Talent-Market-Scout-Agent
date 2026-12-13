"""Search planning node: translates HiringRequest into a SearchPlan."""

from __future__ import annotations

from typing import Any, Callable, Optional

from langchain_core.language_models import BaseChatModel

from app.config import HARD_CAP_POSTINGS, TARGET_POSTINGS
from app.llm import invoke_structured
from app.prompts import build_plan_messages
from app.schemas import HiringRequest, SearchPlan
from app.state import ScoutState


def make_plan_search_node(
    primary_model: BaseChatModel,
    fallback_model: Optional[BaseChatModel] = None,
) -> Callable[[ScoutState], dict[str, Any]]:
    """Create the plan_search LangGraph node."""

    def plan_search_node(state: ScoutState) -> dict[str, Any]:
        request = state.get("request") or HiringRequest(
            role=state.get("raw_request", "Role"),
            location="",
        )
        messages = build_plan_messages(request)
        plan, notes = invoke_structured(
            SearchPlan,
            messages,
            primary_model=primary_model,
            fallback_model=fallback_model,
        )
        # Clamp target_count and normalize defaults defensively.
        clamped_target = min(max(plan.target_count, 1), HARD_CAP_POSTINGS) or TARGET_POSTINGS
        normalized_plan = plan.model_copy(
            update={
                "country": plan.country.strip().lower(),
                "target_count": clamped_target,
                "relaxed_seniority": False,
                "location_widened": False,
            }
        )
        return {
            "plan": normalized_plan,
            "notes": notes,
        }

    return plan_search_node
