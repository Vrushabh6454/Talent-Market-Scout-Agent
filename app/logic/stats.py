"""Pure Python market statistics, company-name normalization, outlook rules, and facts."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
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
    OutlookLevel,
    Posting,
    PostingSkills,
)

_COMPANY_SUFFIX_RE = re.compile(
    r"(?:,|\s)+(?:pvt\.?\s*ltd\.?|private\s+limited|corporation|incorporated|limited|corp\.?|inc\.?|ltd\.?|llc|llp|plc|gmbh|co\.?)\s*\.?$",
    re.IGNORECASE,
)


def normalize_company_name(name: str) -> str:
    """Strip common trailing legal suffixes (Corporation, Ltd, Inc, LLC, etc.) for grouping."""
    cleaned = re.sub(r"\s+", " ", name.strip()).rstrip("., ")
    while True:
        updated = _COMPANY_SUFFIX_RE.sub("", cleaned).strip().rstrip("., ")
        if not updated or updated == cleaned:
            break
        cleaned = updated
    return cleaned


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
    """Compute posting volume, 7d/30d recency, and top 5 normalized hiring employers."""
    ref_now = now or datetime.now(timezone.utc)
    cutoff_7 = ref_now - timedelta(days=7)
    cutoff_30 = ref_now - timedelta(days=30)

    count_7 = 0
    count_30 = 0
    employer_counts: Counter[str] = Counter()
    employer_variants: dict[str, Counter[str]] = defaultdict(Counter)

    for p in relevant_postings:
        dt = _parse_created_dt(p.created)
        if dt is not None:
            if dt >= cutoff_7:
                count_7 += 1
            if dt >= cutoff_30:
                count_30 += 1

        raw_company = p.company.strip()
        if raw_company and raw_company.lower() != "unknown":
            base = normalize_company_name(raw_company)
            if base:
                key = base.lower()
                employer_counts[key] += 1
                employer_variants[key][base] += 1

    total = len(relevant_postings)
    top_employers = [
        EmployerCount(
            name=employer_variants[key].most_common(1)[0][0],
            count=cnt,
        )
        for key, cnt in employer_counts.most_common(5)
    ]

    return Demand(
        relevant_count=total,
        posted_last_7_days=count_7,
        posted_last_30_days=count_30,
        share_last_7_days=round(count_7 / total, 4) if total > 0 else 0.0,
        share_last_30_days=round(count_30 / total, 4) if total > 0 else 0.0,
        top_employers=top_employers,
    )


def compute_outlook(stats: MarketStats) -> tuple[OutlookLevel, str]:
    """Determine hiring outlook deterministically from posting demand volume.

    Rule (posting demand only; no candidate supply data):
    - relevant_count == 0: Unavailable
    - relevant_count >= 100: Hard to fill (very high active demand / time-to-hire pressure)
    - 25 <= relevant_count < 100: Competitive (active multi-employer competition)
    - 1 <= relevant_count < 25: Favourable (lower posting competition; thin-sample note if < 10)
    """
    n = stats.relevant_count
    if n <= 0:
        return (
            "Unavailable",
            "No relevant postings available; no hiring outlook can be determined.",
        )
    if n >= 100:
        return (
            "Hard to fill",
            f"Very high active demand ({n} relevant postings) indicates heavy competition and longer time-to-hire (posting demand only; no candidate supply data).",
        )
    if n >= 25:
        return (
            "Competitive",
            f"Strong employer activity ({n} relevant postings) means pay and job-ad quality matter (posting demand only; no candidate supply data).",
        )
    thin_note = " Directional only due to small sample size." if n < 10 else ""
    return (
        "Favourable",
        f"Moderate posting volume ({n} relevant postings) suggests lower employer competition (posting demand only; no candidate supply data).{thin_note}",
    )


def compute_market_stats(
    *,
    postings: dict[str, Posting],
    relevant_ids: Sequence[str],
    extractions: Sequence[PostingSkills],
    country: str,
    requested_currency: Optional[str] = None,
    location_widened: bool = False,
    skill_batches_total: int = 0,
    skill_batches_failed: int = 0,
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
    comp_confidence = assign_confidence(
        compensation.disclosed_count,
        "compensation",
        disclosure_rate=compensation.disclosure_rate,
        location_widened=location_widened,
    )
    compensation = compensation.model_copy(update={"confidence": comp_confidence})
    facts.append(
        Fact(
            fact_id="compensation_band",
            category="compensation",
            statement=comp_stmt,
            postings_count=compensation.disclosed_count,
            confidence=comp_confidence,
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
        skill_batches_total=skill_batches_total,
        skill_batches_failed=skill_batches_failed,
        demand=demand,
        compensation=compensation,
        skills=skills,
        facts=facts,
    )
    return stats, comp_notes
