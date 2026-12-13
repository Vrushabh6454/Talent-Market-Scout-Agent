"""Write-brief node: grounds LLM narrative in computed facts with templated fallback."""

from __future__ import annotations

from typing import Any, Callable, Optional

from langchain_core.language_models import BaseChatModel

from app.config import COUNTRY_SALARY_RULES, DEFAULT_SALARY_RULE
from app.llm import StructuredOutputError, invoke_structured
from app.prompts import build_brief_messages
from app.schemas import (
    BriefText,
    Compensation,
    Demand,
    HiringRequest,
    Insight,
    MarketBrief,
    MarketStats,
    Recommendations,
    RunNotes,
    SearchPlan,
)
from app.state import ScoutState


def _split_notes(notes: list[str]) -> tuple[list[str], list[str]]:
    broadening: list[str] = []
    assumptions: list[str] = []
    seen: set[str] = set()
    for note in notes:
        if note in seen:
            continue
        seen.add(note)
        if note.startswith("Broadening step"):
            broadening.append(note)
        else:
            assumptions.append(note)
    return broadening, assumptions


def _build_zero_posting_brief(state: ScoutState) -> MarketBrief:
    plan: Optional[SearchPlan] = state.get("plan")
    request = state.get("request") or HiringRequest(
        role=state.get("raw_request", "Role"),
        location="",
    )
    country = plan.country if plan else "us"
    currency = COUNTRY_SALARY_RULES.get(country, DEFAULT_SALARY_RULE).currency
    broadening, assumptions = _split_notes(list(state.get("notes") or []))
    assumptions.append("Zero relevant postings remained after search and broadening; no market metrics computed.")

    return MarketBrief(
        summary=(
            f"Not enough evidence was found on Adzuna for '{request.role}' in "
            f"'{request.location or country}' even after broadening the search."
        ),
        demand=Demand(
            relevant_count=0,
            posted_last_7_days=0,
            posted_last_30_days=0,
            share_last_7_days=0.0,
            share_last_30_days=0.0,
            top_employers=[],
        ),
        compensation=Compensation(
            disclosed_count=0,
            disclosure_rate=0.0,
            currency=currency,
            period="annual",
            note="Insufficient data (0 relevant postings).",
        ),
        skills=[],
        skill_coverage_note="0 of 0 relevant postings mentioned any skill (Adzuna provides description snippets only).",
        insights=[
            Insight(
                finding="No matching job postings were found after exhausting broadening retries.",
                confidence="Low",
                postings_count=0,
                fact_id="zero_postings",
            )
        ],
        recommendations=Recommendations(
            suggested_title=request.role,
            salary_band="Insufficient disclosed data",
            top_skills=[],
        ),
        outlook="Hard to fill",
        outlook_reason=(
            "Zero relevant postings found in the target window; treat as directional only (no candidate supply data)."
        ),
        run_notes=RunNotes(
            questions_asked=list(state.get("qa_history") or []),
            postings_fetched=len(state.get("postings") or {}),
            postings_relevant=0,
            postings_with_any_skill=0,
            broadening_steps=broadening,
            assumptions=assumptions,
        ),
    )


def _templated_brief_text(request: HiringRequest, stats: MarketStats) -> BriefText:
    comp = stats.compensation
    if comp.median is not None and comp.p25 is not None and comp.p75 is not None:
        salary_band = f"{comp.currency} {comp.p25:,.0f}–{comp.p75:,.0f} (median {comp.median:,.0f} {comp.period})"
    else:
        salary_band = "Insufficient disclosed data"

    top_skills = [s.skill for s in stats.skills[:5]]
    if stats.relevant_count >= 40:
        outlook = "Competitive"
        outlook_reason = (
            f"High demand ({stats.relevant_count} active postings) suggests multiple employers hiring; "
            "assessment reflects posting demand only (no candidate supply data)."
        )
    elif stats.relevant_count >= 15:
        outlook = "Favourable"
        outlook_reason = (
            f"Moderate demand ({stats.relevant_count} active postings); "
            "assessment reflects posting demand only (no candidate supply data)."
        )
    else:
        outlook = "Hard to fill"
        outlook_reason = (
            f"Thin market volume ({stats.relevant_count} relevant postings); "
            "assessment reflects posting demand only (no candidate supply data)."
        )

    from app.schemas import InsightDraft

    drafts = [InsightDraft(fact_id=f.fact_id, finding=f.statement) for f in stats.facts[:6]]
    return BriefText(
        summary=(
            f"Found {stats.relevant_count} relevant postings for {request.role} in {request.location} "
            f"out of {stats.total_fetched} fetched Adzuna listings. "
            f"Pay disclosure is {comp.disclosure_rate * 100:.1f}% ({comp.disclosed_count} postings)."
        ),
        insight_drafts=drafts,
        recommendations=Recommendations(
            suggested_title=request.role,
            salary_band=salary_band,
            top_skills=top_skills,
        ),
        outlook=outlook,
        outlook_reason=outlook_reason,
    )


def make_write_brief_node(
    primary_model: BaseChatModel,
    fallback_model: Optional[BaseChatModel] = None,
) -> Callable[[ScoutState], dict[str, Any]]:
    """Create the write_brief LangGraph node."""

    def write_brief_node(state: ScoutState) -> dict[str, Any]:
        relevant_ids = state.get("relevant_ids") or []
        stats: Optional[MarketStats] = state.get("stats")

        if not relevant_ids or stats is None:
            return {"brief": _build_zero_posting_brief(state)}

        request = state.get("request") or HiringRequest(
            role=state.get("raw_request", "Role"),
            location="",
        )
        all_notes = list(state.get("notes") or [])

        messages = build_brief_messages(request, stats, stats.facts, all_notes)
        try:
            brief_text, llm_notes = invoke_structured(
                BriefText,
                messages,
                primary_model=primary_model,
                fallback_model=fallback_model,
            )
            all_notes.extend(llm_notes)
        except StructuredOutputError as exc:
            all_notes.append(
                f"Used deterministic templated brief fallback after structured-output failure ({exc})."
            )
            brief_text = _templated_brief_text(request, stats)

        # Ground every insight to code-computed facts; reject unknown fact_ids.
        fact_map = {f.fact_id: f for f in stats.facts}
        grounded_insights: list[Insight] = []
        rejected_ids_count = 0
        for draft in brief_text.insight_drafts:
            fact = fact_map.get(draft.fact_id)
            if fact is None:
                rejected_ids_count += 1
                continue
            grounded_insights.append(
                Insight(
                    finding=draft.finding,
                    confidence=fact.confidence,
                    postings_count=fact.postings_count,
                    fact_id=fact.fact_id,
                )
            )

        if rejected_ids_count:
            all_notes.append(
                f"Rejected {rejected_ids_count} LLM insight(s) referencing unknown fact IDs."
            )

        if not grounded_insights:
            grounded_insights = [
                Insight(
                    finding=f.statement,
                    confidence=f.confidence,
                    postings_count=f.postings_count,
                    fact_id=f.fact_id,
                )
                for f in stats.facts[:6]
            ]

        broadening, assumptions = _split_notes(all_notes)
        skill_coverage_note = (
            f"{stats.postings_with_any_skill} of {stats.relevant_count} relevant postings "
            "mentioned at least one skill (Adzuna provides description snippets only)."
        )

        brief = MarketBrief(
            summary=brief_text.summary,
            demand=stats.demand,
            compensation=stats.compensation,
            skills=stats.skills[:15],
            skill_coverage_note=skill_coverage_note,
            insights=grounded_insights,
            recommendations=brief_text.recommendations,
            outlook=brief_text.outlook,
            outlook_reason=brief_text.outlook_reason,
            run_notes=RunNotes(
                questions_asked=list(state.get("qa_history") or []),
                postings_fetched=len(state.get("postings") or {}),
                postings_relevant=stats.relevant_count,
                postings_with_any_skill=stats.postings_with_any_skill,
                broadening_steps=broadening,
                assumptions=assumptions,
            ),
        )

        return {"brief": brief, "notes": []}

    return write_brief_node
