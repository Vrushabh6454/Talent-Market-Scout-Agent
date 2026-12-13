"""Pure Python market statistics and traceable fact generation."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Optional, Sequence

from app.logic.confidence import assign_confidence
from app.logic.salary import compute_compensation
from app.logic.skills import aggregate_skills
from app.schemas import (
    Demand,
    EmployerCount,
    Fact,
    MarketStats,
    Posting,
    PostingSkills,
)


def _parse_created_dt(created: Optional[str]) -> Optional[datetime]:
    if not created:
        return None
    text = created.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def compute_demand(
    relevant_postings: Sequence[Posting],
    *,
    now: Optional[datetime] = None,
) -> Demand:
    """Compute posting volume, 7d/30d recency, and top 5 hiring employers."""
    ref_now = now or datetime.now(timezone.utc)
    cutoff_7 = ref_now - timedelta(days=7)
    cutoff_30 = ref_now - timedelta(days=30)

    count_7 = 0
    count_30 = 0
    employers: Counter[str] = Counter()

    for p in relevant_postings:
        dt = _parse_created_dt(p.created)
        if dt is not None:
            if dt >= cutoff_7:
                count_7 += 1
            if dt >= cutoff_30:
                count_30 += 1

        company = p.company.strip()
        if company and company.lower() != "unknown":
            employers[company] += 1

    total = len(relevant_postings)
    top_employers = [
        EmployerCount(name=name, count=cnt)
        for name, cnt in employers.most_common(5)
    ]

    return Demand(
        relevant_count=total,
        posted_last_7_days=count_7,
        posted_last_30_days=count_30,
        share_last_7_days=round(count_7 / total, 4) if total > 0 else 0.0,
        share_last_30_days=round(count_30 / total, 4) if total > 0 else 0.0,
        top_employers=top_employers,
    )


def compute_market_stats(
    *,
    postings: dict[str, Posting],
    relevant_ids: Sequence[str],
    extractions: Sequence[PostingSkills],
    country: str,
    requested_currency: Optional[str] = None,
    location_widened: bool = False,
    now: Optional[datetime] = None,
) -> tuple[MarketStats, list[str]]:
    """Compute all demand, compensation, skill, and traceable fact metrics in pure Python."""
    relevant_postings = [postings[pid] for pid in relevant_ids if pid in postings]
    demand = compute_demand(relevant_postings, now=now)
    compensation, comp_notes = compute_compensation(
        relevant_postings,
        country=country,
        requested_currency=requested_currency,
    )
    skills, postings_with_any_skill = aggregate_skills(relevant_ids, extractions)

    facts: list[Fact] = []
    rel_count = demand.relevant_count

    facts.append(
        Fact(
            fact_id="demand_volume",
            category="demand",
            statement=(
                f"Identified {rel_count} relevant postings out of {len(postings)} unique fetched postings."
            ),
            postings_count=rel_count,
            confidence=assign_confidence(
                rel_count, "demand", location_widened=location_widened
            ),
        )
    )
    facts.append(
        Fact(
            fact_id="demand_recency",
            category="demand",
            statement=(
                f"{demand.posted_last_7_days} of {rel_count} relevant postings "
                f"({demand.share_last_7_days * 100:.1f}%) were posted in the last 7 days; "
                f"{demand.posted_last_30_days} ({demand.share_last_30_days * 100:.1f}%) in the last 30 days."
            ),
            postings_count=rel_count,
            confidence=assign_confidence(
                rel_count, "demand", location_widened=location_widened
            ),
        )
    )
    if demand.top_employers:
        top_names = ", ".join(f"{e.name} ({e.count})" for e in demand.top_employers[:3])
        facts.append(
            Fact(
                fact_id="demand_employers",
                category="demand",
                statement=f"Top active employers include {top_names}.",
                postings_count=rel_count,
                confidence=assign_confidence(
                    rel_count, "demand", location_widened=location_widened
                ),
            )
        )

    if compensation.median is not None:
        comp_stmt = (
            f"Based on {compensation.disclosed_count} postings disclosing real salaries "
            f"({compensation.disclosure_rate * 100:.1f}% disclosure), median annual pay is "
            f"{compensation.currency} {compensation.median:,.0f} "
            f"(middle 50%: {compensation.p25:,.0f}–{compensation.p75:,.0f})."
        )
    else:
        comp_stmt = (
            f"Only {compensation.disclosed_count} of {rel_count} relevant postings disclosed "
            f"non-predicted pay ({compensation.disclosure_rate * 100:.1f}%); insufficient data for a band."
        )
    facts.append(
        Fact(
            fact_id="compensation_band",
            category="compensation",
            statement=comp_stmt,
            postings_count=compensation.disclosed_count,
            confidence=assign_confidence(
                compensation.disclosed_count,
                "compensation",
                disclosure_rate=compensation.disclosure_rate,
                location_widened=location_widened,
            ),
        )
    )

    # For each skill insight, n = number of postings that mention that skill.
    for idx, sk in enumerate(skills[:8]):
        facts.append(
            Fact(
                fact_id=f"skill_{idx + 1}",
                category="skills",
                statement=(
                    f"{sk.skill} is requested in {sk.count} of {rel_count} relevant postings "
                    f"({sk.share_of_relevant * 100:.1f}%)."
                ),
                postings_count=sk.count,
                confidence=assign_confidence(
                    sk.count,
                    "skills",
                    location_widened=location_widened,
                ),
            )
        )

    stats = MarketStats(
        total_fetched=len(postings),
        relevant_count=rel_count,
        postings_with_any_skill=postings_with_any_skill,
        demand=demand,
        compensation=compensation,
        skills=skills,
        facts=facts,
    )
    return stats, comp_notes
