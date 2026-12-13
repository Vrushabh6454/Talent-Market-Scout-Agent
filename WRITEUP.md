# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture: Graph & State Design
The agent is structured as an explicit 10-node LangGraph `StateGraph` (`ScoutState`) separating **LLM judgment** (ambiguity detection, search planning, relevance filtering, skill extraction, prose drafting) from **deterministic Python math** (deduplication, salary cleaning, skill aggregation, confidence scoring, fact validation).

`ScoutState` stores:
- **Inputs & Clarification**: `raw_request`, parsed `HiringRequest`, `is_clear`, `questions`, `qa_history` (`operator.add`), and `clarify_rounds` (capped at 2).
- **Search & Filtering**: `SearchPlan` (including `relaxed_seniority` and `location_widened` flags), `postings` (dict merged by ID), `relevant_ids`, `rejected_ids` (order-preserving unique ID reducers), and `retries` (capped at 2).
- **Parallel Analysis & Output**: `extractions` (`operator.add`), `stats` (`MarketStats` with traceable `Fact` records), `brief` (`MarketBrief`), and `notes` (`operator.add`).

Two key design guards prevent context bloat and model drift:
1. `search_jobs` uses `@tool(response_format="content_and_artifact")`: the LLM sees only a short count + sample titles (`content`), while full postings flow directly into state via `ToolMessage.artifact`. `country`, `location`, and `max_days_old` are bound in Python from `SearchPlan` so the model cannot override them.
2. Large posting sets (`>40`) fan out via LangGraph `Send("analyse_batch", ...)` with `max_concurrency=2` to prevent rate-limit bursts.

## 2. Human-in-the-Loop (HITL) & Confidence Rules
The graph is compiled with `MemorySaver` and a `thread_id`.
- **Primary Pause (`clarify`)**: When `intake` sets `is_clear=False` and `clarify_rounds < 2`, conditional routing enters `clarify`, which is pure Python (zero LLM calls) and calls `interrupt({"type": "clarify", ...})`. On `Command(resume=answers)`, LangGraph replays `clarify` cleanly, records `qa_history`, and routes back to `intake`.
- **Optional Plan Approval (`approve_plan`)**: Controlled by `require_plan_approval` (OFF by default; enabled via `--approve-plan` or the Streamlit checkbox), allowing the CSM to edit `SearchPlan` fields before `fetch`.
- **Deterministic Outlook & Grounding**: `salary_band`, `top_skills`, and `outlook` are computed in pure Python (`n >= 100` -> `Hard to fill`, `25 <= n < 100` -> `Competitive`, `1 <= n < 25` -> `Favourable`, `0` or data-source failure -> `Unavailable`). Any LLM summary or finding containing numbers absent from computed `Fact` records is rejected.
- **Confidence Thresholds**: Pure Python assigns `High` (`n >= 30`), `Medium` (`10 <= n < 30`), or `Low` (`n < 10`) based on exact posting counts (`n = skill.count` for skill insights), then drops one level if location was widened or pay disclosure `< 20%` (for pay insights).

## 3. Failure Modes (Honest Assessment)
- **Truncated Adzuna Descriptions**: Adzuna returns description snippets, causing under-counting of skills mentioned later in full job ads. We mitigate this transparently by reporting `X of Y relevant postings mentioned at least one skill` in every brief.
- **Ambiguous Salary Periods**: Only unambiguously hourly values (below per-country hourly thresholds) are annualized (`x2080`). Low values without an explicit pay period are dropped as ambiguous rather than guessing monthly pay, and noted in `Compensation.note`.
- **Filter-After-Broaden Trade-off**: Tracking `rejected_ids` prevents wasteful re-filtering of already rejected postings, which means postings rejected solely for strict seniority in round 0 are not re-evaluated when round 1 relaxes seniority (only newly fetched postings benefit).
- **LLM Rate Limits & Schema Drift**: Hosted LLM providers enforce RPM/RPD quotas; we mitigate with provider-aware call pacing, parsing API `retryDelay` on `429`s, `max_concurrency=2`, automatic fallback to `LLM_FALLBACK_MODEL`, node-level deterministic fallbacks (`intake`, `plan_search`, `fetch`), and a templated brief fallback.

## 4. What's Next
With more time, I would add:
1. Persistent checkpointing (`SqliteSaver` / `PostgresSaver`) and a LangGraph `Store` for cross-run CSM preferences (default currency, preferred markets).
2. A lightweight live FX client (e.g., ECB/Frankfurter API with explicit rate date) when users request cross-currency reporting.
3. Re-evaluating only seniority-rejected postings when broadening relaxes seniority, plus full-posting URL enrichment where publisher terms permit.
