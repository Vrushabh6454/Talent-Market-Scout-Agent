"""Unit tests for pure Python salary, skills, company normalization, outlook, confidence, and stats."""

from __future__ import annotations

from datetime import datetime, timezone

from app.logic.confidence import assign_confidence
from app.logic.salary import compute_compensation
from app.logic.skills import aggregate_skills, normalize_skill
from app.logic.stats import compute_demand, compute_market_stats, compute_outlook, normalize_company_name
from app.schemas import Compensation, Demand, MarketStats, Posting, PostingSkills


def test_salary_drops_ambiguous_low_values_without_monthly_guessing():
    postings = [
        # Predicted salary -> must be excluded
        Posting(id="1", title="DA", salary_min=900000, salary_max=1100000, salary_is_predicted=True),
        # Ambiguous low INR (50,000) -> > hourly_max(5000) and < plausible_annual_min(120000) -> DROPPED
        Posting(id="2", title="DA", salary_min=50000, salary_max=50000, salary_is_predicted=False),
        # Hourly INR -> 500 * 2080 = 1,040,000
        Posting(id="3", title="DA", salary_min=500, salary_max=500, salary_is_predicted=False),
        # Annual INR -> 600,000
        Posting(id="4", title="DA", salary_min=600000, salary_max=600000, salary_is_predicted=False),
        # Annual INR -> 800,000
        Posting(id="5", title="DA", salary_min=700000, salary_max=900000, salary_is_predicted=False),
        # Annual INR -> 1,200,000
        Posting(id="6", title="DA", salary_min=1200000, salary_max=1200000, salary_is_predicted=False),
        # Annual INR -> 1,500,000
        Posting(id="7", title="DA", salary_min=1400000, salary_max=1600000, salary_is_predicted=False),
        # Implausible outlier -> dropped
        Posting(id="8", title="DA", salary_min=99000000, salary_max=99000000, salary_is_predicted=False),
    ]
    comp, notes = compute_compensation(postings, country="in", requested_currency="USD")
    assert comp.currency == "INR"
    assert comp.disclosed_count == 5
    assert comp.median == 1_040_000.0
    assert comp.p25 == 800_000.0
    assert comp.p75 == 1_200_000.0
    assert any("ambiguous low salary" in n.lower() for n in notes)
    assert "ambiguous low salary" in comp.note.lower()
    assert not any("12 months" in n for n in notes)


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


def test_skill_normalization_merges_aliases_and_case_variants():
    assert normalize_skill("postgres") == "PostgreSQL"
    assert normalize_skill("PowerBI ") == "Power BI"
    assert normalize_skill("k8s") == "Kubernetes"
    assert normalize_skill("analytics") == normalize_skill("Analytics") == "Analytics"
    assert normalize_skill("Artificial Intelligence") == normalize_skill("AI") == "AI"
    assert normalize_skill(".NET") == normalize_skill(".net") == normalize_skill("dotnet") == ".NET"

    extractions = [
        PostingSkills(posting_id="p1", skills=["postgres", "PostgreSQL", "DataOps", "python3", "Artificial Intelligence"]),
        PostingSkills(posting_id="p2", skills=["dataops", "PowerBI", "analytics", "AI", ".NET"]),
        PostingSkills(posting_id="p3", skills=["Analytics", ".net"]),
    ]
    skills, with_any = aggregate_skills(["p1", "p2", "p3"], extractions)
    assert with_any == 3
    by_name = {s.skill: s for s in skills}
    assert by_name["PostgreSQL"].count == 1
    assert by_name["DataOps"].count == 2
    assert "dataops" not in by_name
    assert by_name["Analytics"].count == 2
    assert "analytics" not in by_name
    assert by_name["AI"].count == 2
    assert "Artificial Intelligence" not in by_name
    assert by_name[".NET"].count == 2


def test_company_suffix_normalization_merges_corp_and_ltd():
    assert normalize_company_name("Oracle Corporation") == "Oracle"
    assert normalize_company_name("Acme Pvt. Ltd.") == "Acme"
    assert normalize_company_name("Beta Inc.") == "Beta"

    now = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
    postings = [
        Posting(id="1", title="SE", company="Oracle Corporation", created="2026-12-10T10:00:00Z"),
        Posting(id="2", title="SE", company="Oracle", created="2026-12-10T10:00:00Z"),
        Posting(id="3", title="SE", company="Acme Ltd", created="2026-12-10T10:00:00Z"),
        Posting(id="4", title="SE", company="Acme Limited", created="2026-12-10T10:00:00Z"),
    ]
    demand = compute_demand(postings, now=now)
    by_emp = {e.name: e.count for e in demand.top_employers}
    assert by_emp["Oracle"] == 2
    assert by_emp["Acme"] == 2


def test_compute_outlook_deterministic_rules():
    def _stats_with_n(n: int) -> MarketStats:
        return MarketStats(
            total_fetched=n,
            relevant_count=n,
            postings_with_any_skill=0,
            demand=Demand(
                relevant_count=n,
                posted_last_7_days=0,
                posted_last_30_days=n,
                share_last_7_days=0.0,
                share_last_30_days=1.0,
            ),
            compensation=Compensation(disclosed_count=0, disclosure_rate=0.0, currency="USD"),
        )

    assert compute_outlook(_stats_with_n(0))[0] == "Unavailable"
    assert compute_outlook(_stats_with_n(15))[0] == "Favourable"
    assert compute_outlook(_stats_with_n(50))[0] == "Competitive"
    assert compute_outlook(_stats_with_n(120))[0] == "Hard to fill"


def test_confidence_thresholds_and_downgrades():
    assert assign_confidence(35, "demand") == "High"
    assert assign_confidence(15, "demand") == "Medium"
    assert assign_confidence(5, "demand") == "Low"
    assert assign_confidence(35, "skills", location_widened=True) == "Medium"
    assert assign_confidence(15, "skills", location_widened=True) == "Low"
    assert assign_confidence(5, "skills", location_widened=True) == "Low"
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
    assert skill_facts["skill_1"].postings_count == 2
    assert skill_facts["skill_2"].postings_count == 1
