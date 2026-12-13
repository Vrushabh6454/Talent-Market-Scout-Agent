"""Phase 5 unit tests: pure Python salary, skills, confidence, and stats logic."""

from __future__ import annotations

from datetime import datetime, timezone

from app.logic.confidence import assign_confidence
from app.logic.salary import compute_compensation
from app.logic.skills import aggregate_skills, normalize_skill
from app.logic.stats import compute_market_stats
from app.schemas import Posting, PostingSkills


def test_salary_excludes_predicted_annualizes_and_computes_quartiles():
    postings = [
        # Predicted salary -> must be excluded
        Posting(id="1", title="DA", salary_min=900000, salary_max=1100000, salary_is_predicted=True),
        # Monthly INR -> 50,000 * 12 = 600,000
        Posting(id="2", title="DA", salary_min=50000, salary_max=50000, salary_is_predicted=False),
        # Hourly INR -> 500 * 2080 = 1,040,000
        Posting(id="3", title="DA", salary_min=500, salary_max=500, salary_is_predicted=False),
        # Annual INR -> 800,000
        Posting(id="4", title="DA", salary_min=700000, salary_max=900000, salary_is_predicted=False),
        # Annual INR -> 1,200,000
        Posting(id="5", title="DA", salary_min=1200000, salary_max=1200000, salary_is_predicted=False),
        # Annual INR -> 1,500,000
        Posting(id="6", title="DA", salary_min=1400000, salary_max=1600000, salary_is_predicted=False),
        # Implausible outlier -> dropped
        Posting(id="7", title="DA", salary_min=99000000, salary_max=99000000, salary_is_predicted=False),
    ]
    comp, notes = compute_compensation(postings, country="in", requested_currency="USD")
    assert comp.currency == "INR"  # never invents FX conversion
    assert comp.disclosed_count == 5
    assert comp.median == 1_040_000.0
    assert comp.p25 == 800_000.0
    assert comp.p75 == 1_200_000.0
    assert any("local currency INR" in n for n in notes)
    assert any("2080" in n for n in notes)
    assert any("12 months" in n for n in notes)


def test_salary_insufficient_below_five_disclosed():
    postings = [
        Posting(id=str(i), title="DA", salary_min=100000, salary_max=120000, salary_is_predicted=False)
        for i in range(4)
    ]
    comp, _ = compute_compensation(postings, country="us")
    assert comp.disclosed_count == 4
    assert comp.median is None
    assert comp.p25 is None
    assert comp.p75 is None
    assert "Insufficient" in comp.note


def test_skill_normalization_and_once_per_posting_counting():
    assert normalize_skill("postgres") == "PostgreSQL"
    assert normalize_skill("PowerBI ") == "Power BI"
    assert normalize_skill("k8s") == "Kubernetes"
    assert normalize_skill("analytics") == normalize_skill("Analytics") == "Analytics"

    extractions = [
        PostingSkills(posting_id="p1", skills=["postgres", "PostgreSQL", "SQL", "python3"]),
        PostingSkills(posting_id="p2", skills=["sql", "PowerBI"]),
        PostingSkills(posting_id="p3", skills=[]),
    ]
    skills, with_any = aggregate_skills(["p1", "p2", "p3"], extractions)
    assert with_any == 2
    by_name = {s.skill: s for s in skills}
    assert by_name["PostgreSQL"].count == 1  # deduplicated within p1
    assert by_name["SQL"].count == 2
    assert by_name["Power BI"].count == 1


def test_confidence_thresholds_and_downgrades():
    assert assign_confidence(35, "demand") == "High"
    assert assign_confidence(15, "demand") == "Medium"
    assert assign_confidence(5, "demand") == "Low"

    # Location widened drops High -> Medium, Medium -> Low, Low stays Low
    assert assign_confidence(35, "skills", location_widened=True) == "Medium"
    assert assign_confidence(15, "skills", location_widened=True) == "Low"
    assert assign_confidence(5, "skills", location_widened=True) == "Low"

    # Pay disclosure < 20% drops compensation confidence by 1 level
    assert assign_confidence(35, "compensation", disclosure_rate=0.12) == "Medium"
    assert assign_confidence(35, "demand", disclosure_rate=0.12) == "High"


def test_compute_market_stats_skill_facts_use_skill_posting_count():
    now = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
    postings = {
        "p1": Posting(id="p1", title="DA", company="Acme", created="2026-12-10T10:00:00Z"),
        "p2": Posting(id="p2", title="DA", company="Beta", created="2026-11-25T10:00:00Z"),
        "p3": Posting(id="p3", title="DA", company="Unknown", created="2026-10-01T10:00:00Z"),
    }
    extractions = [
        PostingSkills(posting_id="p1", skills=["SQL", "Python"]),
        PostingSkills(posting_id="p2", skills=["SQL"]),
        PostingSkills(posting_id="p3", skills=[]),
    ]
    stats, _ = compute_market_stats(
        postings=postings,
        relevant_ids=["p1", "p2", "p3"],
        extractions=extractions,
        country="in",
        now=now,
    )
    assert stats.demand.posted_last_7_days == 1
    assert stats.demand.posted_last_30_days == 2
    assert stats.postings_with_any_skill == 2
    skill_facts = {f.fact_id: f for f in stats.facts if f.category == "skills"}
    assert skill_facts["skill_1"].postings_count == 2  # SQL count
    assert skill_facts["skill_2"].postings_count == 1  # Python count
