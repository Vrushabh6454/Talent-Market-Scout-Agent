"""Aggregate node: merges batch skill extractions and computes MarketStats in pure Python."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Optional

from app.logic.stats import compute_market_stats
from app.schemas import HiringRequest, Posting, PostingSkills, SearchPlan
from app.state import ScoutState


def make_aggregate_node(
    *,
    now_fn: Optional[Callable[[], datetime]] = None,
) -> Callable[[ScoutState], dict[str, Any]]:
    """Create the pure-Python aggregate node."""

    def aggregate_node(state: ScoutState) -> dict[str, Any]:
        postings: dict[str, Posting] = state.get("postings") or {}
        relevant_ids: list[str] = state.get("relevant_ids") or []
        extractions: list[PostingSkills] = state.get("extractions") or []
        plan: Optional[SearchPlan] = state.get("plan")
        request: Optional[HiringRequest] = state.get("request")

        country = plan.country if plan else "us"
        location_widened = bool(plan.location_widened) if plan else False
        requested_currency = request.currency if request else None
        now = now_fn() if now_fn else None

        stats, comp_notes = compute_market_stats(
            postings=postings,
            relevant_ids=relevant_ids,
            extractions=extractions,
            country=country,
            requested_currency=requested_currency,
            location_widened=location_widened,
            skill_batches_total=int(state.get("skill_batches_total", 0)),
            skill_batches_failed=int(state.get("skill_batches_failed", 0)),
            now=now,
        )

        return {
            "stats": stats,
            "notes": comp_notes,
        }

    return aggregate_node
