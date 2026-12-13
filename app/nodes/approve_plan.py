"""Optional second HITL node: lets the user approve or edit the SearchPlan."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from app.schemas import SearchPlan
from app.state import ScoutState


def approve_plan_node(state: ScoutState) -> dict[str, Any]:
    """Pause via interrupt() so the user can approve or adjust the search plan (no LLM calls)."""
    plan = state.get("plan")
    if plan is None:
        return {"plan_approved": True}

    decision = interrupt(
        {
            "type": "approve_plan",
            "plan": plan.model_dump(),
        }
    )

    notes: list[str] = []
    updated_plan = plan

    if isinstance(decision, dict):
        overrides = decision.get("plan") if isinstance(decision.get("plan"), dict) else decision
        editable_fields = {
            k: v
            for k, v in overrides.items()
            if k in SearchPlan.model_fields and k != "approved"
        }
        if editable_fields:
            updated_plan = plan.model_copy(update=editable_fields)
            changed = ", ".join(f"{k}={v!r}" for k, v in editable_fields.items())
            notes.append(f"User edited search plan before fetch: {changed}.")

    return {
        "plan": updated_plan,
        "plan_approved": True,
        "notes": notes,
    }
