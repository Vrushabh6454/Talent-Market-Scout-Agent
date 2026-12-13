"""Phase 1 tests: config, Pydantic schemas, state reducers, and initial state."""

from app.config import (
    BATCH_SIZE,
    COUNTRY_SALARY_RULES,
    HARD_CAP_POSTINGS,
    MAX_BATCH_CONCURRENCY,
    MAX_BROADEN_RETRIES,
    MAX_CLARIFY_ROUNDS,
    MIN_RELEVANT_POSTINGS,
    MIN_SALARIES_FOR_BAND,
    SKILL_ALIASES,
    get_settings,
)
from app.schemas import ClarityCheck, HiringRequest, Posting, SearchPlan
from app.state import make_initial_state, merge_postings, merge_unique_ids


def test_config_thresholds_and_aliases():
    assert MIN_RELEVANT_POSTINGS == 20
    assert HARD_CAP_POSTINGS == 300
    assert BATCH_SIZE == 40
    assert MIN_SALARIES_FOR_BAND == 5
    assert MAX_CLARIFY_ROUNDS == 2
    assert MAX_BROADEN_RETRIES == 2
    assert MAX_BATCH_CONCURRENCY == 2
    assert COUNTRY_SALARY_RULES["in"].currency == "INR"
    assert COUNTRY_SALARY_RULES["us"].currency == "USD"
    assert SKILL_ALIASES["postgres"] == "PostgreSQL"
    assert SKILL_ALIASES["k8s"] == "Kubernetes"


def test_settings_defaults_without_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "google_genai")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "gemini-3.5-flash-lite")
    settings = get_settings()
    assert settings.llm_provider == "google_genai"
    assert settings.llm_model == "gemini-3.8-flash"
    assert settings.llm_fallback_model == "gemini-3.5-flash-lite"


def test_clarity_check_caps_questions_to_three():
    req = HiringRequest(role="Engineer", location="Texas")
    check = ClarityCheck(
        is_clear=False,
        request=req,
        questions=["Q1?", "Q2?", "Q3?", "Q4?"],
    )
    assert len(check.questions) == 3
    assert check.questions == ["Q1?", "Q2?", "Q3?"]


def test_search_plan_normalizes_country_code():
    plan = SearchPlan(country=" IN ", primary_title="Data Analyst", location="Bangalore")
    assert plan.country == "in"
    assert plan.relaxed_seniority is False


def test_merge_postings_reducer():
    p1 = Posting(id="1", title="Data Analyst")
    p2 = Posting(id="2", title="BI Analyst")
    p1_updated = Posting(id="1", title="Senior Data Analyst")

    merged = merge_postings({"1": p1}, {"2": p2, "1": p1_updated})
    assert set(merged.keys()) == {"1", "2"}
    assert merged["1"].title == "Senior Data Analyst"


def test_merge_unique_ids_preserves_order_and_dedupes():
    merged = merge_unique_ids(["a", "b"], ["b", "c", "a", "d"])
    assert merged == ["a", "b", "c", "d"]


def test_initial_state_defaults():
    state = make_initial_state("Data Analyst, Bangalore")
    assert state["raw_request"] == "Data Analyst, Bangalore"
    assert state["require_plan_approval"] is False
    assert state["relevant_ids"] == []
    assert state["rejected_ids"] == []
