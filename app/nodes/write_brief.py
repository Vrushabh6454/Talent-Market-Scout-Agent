"""Write-brief node: computes band/skills/outlook in code, verifies numbers, and handles failures."""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Optional

from langchain_core.language_models import BaseChatModel

from app.config import COUNTRY_SALARY_RULES, DEFAULT_SALARY_RULE
from app.llm import invoke_structured
from app.logic.stats import compute_outlook
from app.prompts import build_brief_messages
from app.schemas import (
    BriefText,
    Compensation,
    Demand,
    Fact,
    HiringRequest,
    Insight,
    InsightDraft,
    MarketBrief,
    MarketStats,
    Recommendations,
    RunNotes,
    SearchPlan,
)
from app.state import ScoutState

logger = logging.getLogger(__name__)

_NUMBER_RE = re.compile(r"(?<!\w)\d[\d,]*(?:\.\d+)?(?!\w)")


def _extract_numbers(text: str) -> set[float]:
    """Extract numeric tokens (e.g. '168,250', '32.2%', '59') as normalized floats."""
    nums: set[float] = set()
    for match in _NUMBER_RE.findall(text):
        cleaned = match.replace(",", "")
        try:
            nums.add(float(cleaned))
        except ValueError:
            continue
    return nums


def _has_ungrounded_numbers(text: str, allowed_numbers: set[float]) -> bool:
    """Return True if text contains any numeric value not present in allowed_numbers."""
    found = _extract_numbers(text)
    return any(num not in allowed_numbers for num in found)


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


def _build_salary_band(stats: MarketStats) -> str:
    comp = stats.compensation
    if comp.median is not None and comp.p25 is not None and comp.p75 is not None:
        return f"{comp.currency} {comp.p25:,.0f}–{comp.p75:,.0f} (median {comp.median:,.0f} {comp.period})"
    return "Insufficient disclosed data"


def _build_data_source_failed_brief(state: ScoutState) -> MarketBrief:
    plan: Optional[SearchPlan] = state.get("plan")
    request = state.get("request") or HiringRequest(
        role=state.get("raw_request", "Role"),
        location="",
    )
    country = plan.country if plan else "us"
    currency = COUNTRY_SALARY_RULES.get(country, DEFAULT_SALARY_RULE).currency
    broadening, assumptions = _split_notes(list(state.get("notes") or []))
    assumptions.append("All Adzuna search requests failed; no market conclusion drawn.")

    return MarketBrief(
        summary=(
            f"Unable to generate a market brief for '{request.role}' in "
            f"'{request.location or country}' because the Adzuna data source failed on all search requests."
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
            note="Unavailable — data source failed.",
        ),
        skills=[],
        skill_coverage_note="0 of 0 postings analysed because the Adzuna data source failed.",
        insights=[
            Insight(
                finding="Data source failure: all Adzuna job search requests failed.",
                confidence="Low",
                postings_count=0,
                fact_id="data_source_failed",
            )
        ],
        recommendations=Recommendations(
            suggested_title=request.role,
            salary_band="Unavailable — data source failed",
            top_skills=[],
        ),
        outlook="Unavailable",
        outlook_reason="Data source failed (all Adzuna searches failed); no market conclusion can be drawn.",
        run_notes=RunNotes(
            questions_asked=list(state.get("qa_history") or []),
            postings_fetched=len(state.get("postings") or {}),
            postings_relevant=0,
            postings_with_any_skill=0,
            broadening_steps=broadening,
            assumptions=assumptions,
        ),
    )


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
        outlook="Unavailable",
        outlook_reason="Zero relevant postings found after broadening; no market conclusion can be drawn.",
        run_notes=RunNotes(
            questions_asked=list(state.get("qa_history") or []),
            postings_fetched=len(state.get("postings") or {}),
            postings_relevant=0,
            postings_with_any_skill=0,
            broadening_steps=broadening,
            assumptions=assumptions,
        ),
    )


def _templated_summary(request: HiringRequest, stats: MarketStats) -> str:
    comp = stats.compensation
    return (
        f"Found {stats.relevant_count} relevant postings for {request.role} in {request.location} "
        f"out of {stats.total_fetched} fetched Adzuna listings. "
        f"Pay disclosure is {comp.disclosure_rate * 100:.1f}% ({comp.disclosed_count} postings)."
    )


def _templated_brief_text(request: HiringRequest, stats: MarketStats) -> BriefText:
    drafts = [InsightDraft(fact_id=f.fact_id, finding=f.statement) for f in stats.facts[:6]]
    return BriefText(
        summary=_templated_summary(request, stats),
        insight_drafts=drafts,
    )


def make_write_brief_node(
    primary_model: BaseChatModel,
    fallback_model: Optional[BaseChatModel] = None,
) -> Callable[[ScoutState], dict[str, Any]]:
    """Create the write_brief LangGraph node."""

    def write_brief_node(state: ScoutState) -> dict[str, Any]:
        all_searches_failed = (
            int(state.get("search_success_count", 0)) == 0
            and int(state.get("search_failure_count", 0)) > 0
        )
        relevant_ids = state.get("relevant_ids") or []
        stats: Optional[MarketStats] = state.get("stats")

        if all_searches_failed and not relevant_ids:
            return {"brief": _build_data_source_failed_brief(state)}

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
        except Exception as exc:
            logger.warning("write_brief LLM call failed; using deterministic template: %s", exc)
            all_notes.append(
                "Used deterministic templated brief fallback because the LLM brief writer was unavailable."
            )
            brief_text = _templated_brief_text(request, stats)

        # Build allowed numbers strictly from computed facts.
        fact_map: dict[str, Fact] = {f.fact_id: f for f in stats.facts}
        all_fact_numbers: set[float] = set()
        for f in stats.facts:
            all_fact_numbers.update(_extract_numbers(f.statement))

        # Reject LLM summary if it contains any number not present in the facts.
        summary = brief_text.summary.strip()
        if not summary or _has_ungrounded_numbers(summary, all_fact_numbers):
            logger.warning("Rejected LLM summary due to ungrounded numbers: %s", summary)
            all_notes.append(
                "Rejected LLM summary containing ungrounded numbers; used deterministic summary."
            )
            summary = _templated_summary(request, stats)

        # Build grounded insights using each fact's exact code-computed statement (with real numbers).
        # Always include demand, pay (compensation_band), and top skills alongside valid LLM picks.
        grounded_insights: list[Insight] = []
        seen_fact_ids: set[str] = set()
        rejected_unknown = 0
        rejected_ungrounded_num = 0

        def _add_fact_insight(fact: Fact) -> None:
            if fact.fact_id in seen_fact_ids:
                return
            seen_fact_ids.add(fact.fact_id)
            grounded_insights.append(
                Insight(
                    finding=fact.statement,
                    confidence=fact.confidence,
                    postings_count=fact.postings_count,
                    fact_id=fact.fact_id,
                )
            )

        for draft in brief_text.insight_drafts:
            fact = fact_map.get(draft.fact_id)
            if fact is None:
                rejected_unknown += 1
                continue
            fact_numbers = _extract_numbers(fact.statement)
            if _has_ungrounded_numbers(draft.finding, fact_numbers):
                logger.warning(
                    "Rejected LLM finding for fact_id=%s due to ungrounded numbers: %s",
                    draft.fact_id,
                    draft.finding,
                )
                rejected_ungrounded_num += 1
                continue
            _add_fact_insight(fact)

        # Ensure pay and top skills (plus core demand) are always represented with real numbers.
        must_include_ids = [
            "demand_volume",
            "demand_recency",
            "compensation_band",
            "skill_1",
            "skill_2",
            "skill_3",
        ]
        for fid in must_include_ids:
            if fid in fact_map:
                _add_fact_insight(fact_map[fid])

        if rejected_unknown:
            all_notes.append(
                f"Rejected {rejected_unknown} LLM insight(s) referencing unknown fact IDs."
            )
        if rejected_ungrounded_num:
            all_notes.append(
                f"Rejected {rejected_ungrounded_num} LLM insight(s) containing numbers not in facts."
            )

        # Build suggested_title, salary_band, top_skills, and outlook strictly in code.
        recommendations = Recommendations(
            suggested_title=request.role,
            salary_band=_build_salary_band(stats),
            top_skills=[s.skill for s in stats.skills[:5]],
        )
        outlook, outlook_reason = compute_outlook(stats)

        broadening, assumptions = _split_notes(all_notes)
        if stats.skill_batches_failed > 0 and stats.postings_with_any_skill == 0:
            skill_coverage_note = (
                f"Skill analysis failed across {stats.skill_batches_failed} of "
                f"{stats.skill_batches_total} batch(es); skills could not be extracted."
            )
        elif stats.skill_batches_failed > 0:
            skill_coverage_note = (
                f"{stats.postings_with_any_skill} of {stats.relevant_count} relevant postings "
                f"mentioned at least one skill (partial: skill analysis failed on "
                f"{stats.skill_batches_failed} of {stats.skill_batches_total} batch(es); "
                "Adzuna provides description snippets only)."
            )
        else:
            skill_coverage_note = (
                f"{stats.postings_with_any_skill} of {stats.relevant_count} relevant postings "
                "mentioned at least one skill (Adzuna provides description snippets only)."
            )

        brief = MarketBrief(
            summary=summary,
            demand=stats.demand,
            compensation=stats.compensation,
            skills=stats.skills[:15],
            skill_coverage_note=skill_coverage_note,
            insights=grounded_insights,
            recommendations=recommendations,
            outlook=outlook,
            outlook_reason=outlook_reason,
            run_notes=RunNotes(
                questions_asked=list(state.get("qa_history") or []),
                postings_fetched=len(state.get("postings") or {}),
                postings_relevant=stats.relevant_count,
                postings_with_any_skill=stats.postings_with_any_skill,
                skill_batches_total=stats.skill_batches_total,
                skill_batches_failed=stats.skill_batches_failed,
                broadening_steps=broadening,
                assumptions=assumptions,
            ),
        )

        return {"brief": brief, "notes": []}

    return write_brief_node
