"""Search planning node: translates HiringRequest into a SearchPlan with LLM error fallback."""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Optional

from langchain_core.language_models import BaseChatModel

from app.config import HARD_CAP_POSTINGS, TARGET_POSTINGS
from app.llm import invoke_structured
from app.prompts import build_plan_messages
from app.schemas import HiringRequest, SearchPlan
from app.state import ScoutState

logger = logging.getLogger(__name__)

_LOCATION_COUNTRY_HINTS: dict[str, tuple[str, str]] = {
    "bangalore": ("in", "Karnataka"),
    "bengaluru": ("in", "Karnataka"),
    "mumbai": ("in", "Maharashtra"),
    "delhi": ("in", "Delhi"),
    "hyderabad": ("in", "Telangana"),
    "pune": ("in", "Maharashtra"),
    "chennai": ("in", "Tamil Nadu"),
    "india": ("in", ""),
    "london": ("gb", "United Kingdom"),
    "manchester": ("gb", "United Kingdom"),
    "uk": ("gb", ""),
    "toronto": ("ca", "Ontario"),
    "vancouver": ("ca", "British Columbia"),
    "canada": ("ca", ""),
    "sydney": ("au", "New South Wales"),
    "melbourne": ("au", "Victoria"),
    "australia": ("au", ""),
    "singapore": ("sg", ""),
    "austin": ("us", "Texas"),
    "dallas": ("us", "Texas"),
    "houston": ("us", "Texas"),
    "texas": ("us", ""),
    "new york": ("us", "New York"),
    "san francisco": ("us", "California"),
    "seattle": ("us", "Washington"),
}


def _fallback_plan(request: HiringRequest) -> SearchPlan:
    loc_lower = request.location.strip().lower()
    country = "us"
    broad = ""
    for hint, (code, region) in sorted(
        _LOCATION_COUNTRY_HINTS.items(), key=lambda kv: -len(kv[0])
    ):
        if re.search(rf"\b{re.escape(hint)}\b", loc_lower):
            country = code
            broad = region
            break
    return SearchPlan(
        country=country,
        primary_title=request.role.strip() or "Analyst",
        title_variants=[],
        location=request.location.strip(),
        broad_location=broad,
        max_days_old=30,
        target_count=TARGET_POSTINGS,
    )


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
        notes: list[str] = []

        try:
            plan, llm_notes = invoke_structured(
                SearchPlan,
                messages,
                primary_model=primary_model,
                fallback_model=fallback_model,
            )
            notes.extend(llm_notes)
        except Exception as exc:
            logger.warning("plan_search LLM failed; using deterministic search plan fallback: %s", exc)
            plan = _fallback_plan(request)
            notes.append(
                "Used deterministic search plan fallback because the LLM was temporarily unavailable."
            )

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
