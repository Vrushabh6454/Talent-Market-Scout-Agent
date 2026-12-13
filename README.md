# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph**, **LangChain** (`groq` / configurable provider), and the **Adzuna Jobs API** that turns a hiring request into an evidence-backed talent market brief (JSON + Markdown) for Customer Success Managers.

Every count, salary percentile, and skill frequency is computed deterministically in Python from real job postings—never guessed by an LLM.

---

## Architecture

```text
START
  └─> intake ──(unclear & rounds < 2)──> clarify [interrupt()] ──> intake
        │
     (clear or rounds >= 2)
        ▼
   plan_search ──(--approve-plan)──> approve_plan [interrupt()] ──> fetch
        │                                                             ▲
     (default)                                                        │
        └──────────────────────────> fetch ──> filter_relevant ───────┘ (broaden, <= 2 retries)
                                                      │
                                    ┌─────────────────┴─────────────────┐
                             (0 postings)                      (>0 relevant postings)
                                    ▼                                   ▼
                              write_brief <── aggregate <── Send(analyse_batch) x N (max 2 parallel)
                                    │
                                    ▼
                                   END
```

### Key Design Choices
- **Explicit Typed State & Reducers ([app/state.py](app/state.py))**: `ScoutState` tracks `postings` (merged by ID), `relevant_ids`, `rejected_ids` (so already-checked postings are never filtered twice), `qa_history`, `extractions`, and `notes`.
- **Human-in-the-Loop ([app/nodes/clarify.py](app/nodes/clarify.py), [app/nodes/approve_plan.py](app/nodes/approve_plan.py))**: Uses LangGraph `interrupt()` + `Command(resume=...)` backed by `MemorySaver`. Clarification is capped at 2 rounds. Search plan approval is OFF by default and enabled via `--approve-plan` (CLI) or the sidebar checkbox (Streamlit).
- **Safe Tool Calling ([app/tools/adzuna.py](app/tools/adzuna.py))**: Uses `@tool(response_format="content_and_artifact")`. Only a short summary goes into `ToolMessage.content` for the LLM, while full postings stay in `ToolMessage.artifact`. `country`, `location`, and `max_days_old` are locked in Python from `SearchPlan`.
- **Deterministic Analytics ([app/logic/](app/logic/))**: Deduplication, non-predicted salary normalization & quartiles (hourly converted via `x2080`; ambiguous low values dropped instead of guessing monthly pay), canonical skill & case-variant merging (counted once per posting), company legal-suffix merging (`Corporation`, `Ltd`, `Inc`, etc.), confidence tags (`High` `n>=30`, `Medium` `10<=n<30`, `Low` `n<10`, downgraded 1 level if pay disclosure `<20%` or location widened), deterministic hiring outlook (`n >= 100` -> `Hard to fill`, `25 <= n < 100` -> `Competitive`, `1 <= n < 25` -> `Favourable`, `0` -> `Unavailable`), and numeric fact-grounding validation on LLM prose.

---

## Setup

### 1. Create a virtual environment and install dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure environment variables
Copy `.env.example` to `.env` and fill in your credentials (any LangChain `init_chat_model` provider such as `groq`, `google_genai`, or `xai` works):
```ini
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-120b
LLM_FALLBACK_MODEL=openai/gpt-oss-20b
LLM_API_KEY=your_groq_api_key
```

---

## Running the Agent

### CLI
```powershell
# Clear request
.\.venv\Scripts\python.exe cli.py "Data Analyst, Bangalore"

# Ambiguous request (triggers clarifying pause)
.\.venv\Scripts\python.exe cli.py "Engineer, Texas"

# Optional: pause to approve/edit the search plan and save outputs to samples/
.\.venv\Scripts\python.exe cli.py "Data Analyst, Bangalore" --approve-plan --save-sample data_analyst_bangalore
```

### Streamlit Web UI
Always run Streamlit with the `.venv` Python executable:
```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

### Offline Test Suite (No Network / No LLM API Calls)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Sample Runs
See `samples/` for two complete runs (JSON + Markdown + Q&A run notes):
- `samples/data_analyst_bangalore.*` — clear request running straight through
- `samples/engineer_texas.*` — ambiguous request triggering the clarifying pause

---

## Known Limitations
- **Snippet descriptions only**: Adzuna's search API returns truncated job description snippets rather than full job posts, so some skills mentioned further down in full descriptions are missed. Every brief explicitly reports how many relevant postings mentioned at least one skill.
- **Pay disclosure**: Many postings omit salary or only provide Adzuna's predicted estimates (which are excluded). Bands are omitted (`Insufficient disclosed data`) when fewer than 5 real salaries are present.
- **No currency conversion**: Compensation is reported in the local Adzuna country currency rather than converting via hardcoded FX rates.
- **Demand-only outlook**: Hiring outlook (`Favourable` / `Competitive` / `Hard to fill`) reflects job posting demand only; candidate supply data is outside scope.
- **In-memory checkpointer**: Uses `MemorySaver`, so thread state resets when the process restarts.
