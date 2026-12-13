"""Broaden node: relaxes search parameters one step at a time (max 2 retries)."""

from __future__ import annotations

import re
from typing import Any

from app.schemas import SearchPlan
from app.state import ScoutState

_SENIORITY_WORDS_RE = re.compile(
    r"\b(senior|sr\.?|junior|jr\.?|lead|principal|staff|entry[\s-]?level|associate|intern)\b",
    re.IGNORECASE,
)


def _strip_seniority(title: str) -> str:
    cleaned = _SENIORITY_WORDS_RE.sub("", title)
    return re.sub(r"\s+", " ", cleaned).strip()


def broaden_node(state: ScoutState) -> dict[str, Any]:
    """Relax the SearchPlan by one step and record the broadening action in notes."""
    plan: SearchPlan = state["plan"]  # type: ignore[assignment]
    retries = int(state.get("retries", 0))
    next_retry = retries + 1

    if retries == 0:
        stripped_title = _strip_seniority(plan.primary_title) or plan.primary_title
        new_days = max(plan.max_days_old, 60)
        updated_plan = plan.model_copy(
            update={
                "primary_title": stripped_title,
                "relaxed_seniority": True,
                "max_days_old": new_days,
            }
        )
        note = (
            f"Broadening step 1/2: relaxed seniority in both search and relevance filtering "
            f"(primary_title='{stripped_title}', title_variants={plan.title_variants}), "
            f"widened max_days_old to {new_days}."
        )
    else:
        old_location = plan.location
        new_location = plan.broad_location.strip()
        if new_location.lower() == old_location.strip().lower():
            new_location = ""
        new_days = max(plan.max_days_old, 90)
        updated_plan = plan.model_copy(
            update={
                "location": new_location,
                "location_widened": True,
                "max_days_old": new_days,
            }
        )
        loc_label = new_location or f"country-wide ({plan.country})"
        note = (
            f"Broadening step 2/2: widened location from '{old_location or plan.country}' "
            f"to '{loc_label}' and max_days_old to {new_days}."
        )

    return {
        "plan": updated_plan,
        "retries": next_retry,
        "notes": [note],
    }
