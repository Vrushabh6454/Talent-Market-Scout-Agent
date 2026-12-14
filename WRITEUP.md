# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture: Graph & State Design
The agent is structured as an explicit 10-node LangGraph `StateGraph` (`ScoutState`) separating **LLM judgment** (ambiguity detection, search planning, relevance filtering, skill extraction, summary prose) from **deterministic Python math** (deduplication, salary cleaning, skill aggregation, confidence scoring, outlook, recommendations).

`ScoutState` stores:
- **Inputs & Clarification**: `raw_request`, `HiringRequest`, `is_clear`, `questions`, `qa_history` (`operator.add`), `clarify_rounds` (max 2).
- **Search & Filtering**: `SearchPlan` (`relaxed_seniority`, `location_widened`), `postings` (merged by ID), `relevant_ids`, `rejected_ids`, `retries` (max 2), and search success/failure counters.
- **Parallel Analysis & Output**: `extractions` (`operator.add`), `stats` (`MarketStats` with traceable `Fact` items), `brief` (`MarketBrief`), and `notes` (`operator.add`).

Key design guards:
1. `search_jobs` uses `@tool(response_format="content_and_artifact")`: the LLM sees only a short count and sample titles (`content`), while full postings flow into state via `ToolMessage.artifact`. `country`, `location`, and `max_days_old` are locked in Python from `SearchPlan`.
2. Large posting sets (`>40`) fan out via LangGraph `Send("analyse_batch", ...)` with `max_concurrency=2`.

## 2. Human-in-the-Loop, Confidence & Outlook Rules
The graph uses `MemorySaver` with a `thread_id`.
- **Primary Pause (`clarify`)**: When `intake` flags `is_clear=False` (`clarify_rounds < 2`), `clarify` (zero LLM calls) calls `interrupt()` and resumes via `Command(resume=answers)`.
- **Optional Plan Approval (`approve_plan`)**: Controlled by `require_plan_approval` (OFF by default; enabled via `--approve-plan` or the Streamlit checkbox).
- **Code-Computed Grounding**: `suggested_title`, `salary_band`, `top_skills`, `outlook`, and every insight `finding` (taken directly from `Fact.statement`) are built in Python. LLM summaries with ungrounded numbers are rejected. Outlook thresholds (`n >= 100` -> `Hard to fill`, `25–99` -> `Competitive`, `1–24` -> `Favourable`, `0` or source failure -> `Unavailable`) depend on **how many postings were fetched and matched** (capped at 300 / up to 8 tool calls), **not the true total market size**, and reflect posting demand only.
- **Confidence Thresholds**: `High` (`n >= 30`), `Medium` (`10–29`), `Low` (`n < 10`), downgraded one level if location was widened or pay disclosure `< 20%` (pay insights).

## 3. Failure Modes (Honest Assessment)
- **Truncated Adzuna Snippets**: Adzuna returns description snippets, under-counting skills mentioned later in full job ads; briefs report `X of Y relevant postings mentioned at least one skill`.
- **Ambiguous Salary Periods**: Only hourly rates below per-country thresholds are annualized (`x2080`); ambiguous low values without a pay period are dropped rather than guessing monthly pay.
- **Filter-After-Broaden Trade-off**: Tracking `rejected_ids` avoids re-filtering postings twice, so postings rejected for strict seniority in round 0 are not re-evaluated after round 1 relaxes seniority.
- **LLM Quotas & Schema Drift**: Handled via provider-aware pacing, `429` retry-delay backoff, `LLM_FALLBACK_MODEL`, node-level fallbacks (`intake`, `plan_search`, `fetch`), and a templated brief fallback.

## 4. What's Next
1. Persistent checkpointer (`SqliteSaver`) and LangGraph `Store` for cross-run preferences (currency, target markets).
2. Live cited FX conversion (e.g., Frankfurter/ECB API with rate date) when users request another currency.
3. Re-evaluating only seniority-rejected postings after seniority broadening.
