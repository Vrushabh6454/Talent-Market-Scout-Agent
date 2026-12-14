"""Minimal Streamlit UI for the Talent Market Scout Agent with HITL pause/resume."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Callable, Optional

import streamlit as st
from langgraph.types import Command

from app.graph import build_graph, default_run_config
from app.render import render_brief_markdown
from app.schemas import MarketBrief
from app.state import make_initial_state

logger = logging.getLogger(__name__)

FRIENDLY_STEP_NAMES: dict[str, str] = {
    "intake": "Understanding hiring request",
    "clarify": "Clarifying details with you",
    "plan_search": "Planning job search",
    "approve_plan": "Approving search plan",
    "fetch": "Fetching job postings",
    "filter_relevant": "Filtering relevant postings",
    "broaden": "Broadening search criteria",
    "analyse_batch": "Extracting skills from postings",
    "aggregate": "Computing market statistics",
    "write_brief": "Writing market brief",
}


def friendly_step_name(node_name: str) -> str:
    """Map internal graph node names to user-friendly labels."""
    return FRIENDLY_STEP_NAMES.get(node_name, node_name)


def collect_brief_warnings(brief: MarketBrief) -> list[str]:
    """Return human-readable warnings if any step used a fallback or failed."""
    warnings: list[str] = []
    rn = brief.run_notes
    if rn.skill_batches_failed > 0:
        if rn.postings_with_any_skill == 0:
            warnings.append(
                f"Skill analysis failed across all {rn.skill_batches_failed} batch(es); skills could not be extracted."
            )
        else:
            warnings.append(
                f"Skill analysis failed on {rn.skill_batches_failed} of {rn.skill_batches_total} batch(es); skill counts are partial."
            )
    if brief.outlook == "Unavailable":
        warnings.append(brief.outlook_reason)
    for note in rn.assumptions:
        low = note.lower()
        if any(tok in low for tok in ("fallback", "failed", "unavailable", "rejected")):
            if note not in warnings:
                warnings.append(note)
    return warnings


@st.cache_resource
def get_compiled_graph():
    """Compile and cache the LangGraph workflow across Streamlit script reruns."""
    return build_graph()


def execute_graph_step(
    compiled_graph: Any,
    graph_input: Any,
    thread_id: str,
    *,
    on_step: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """Run or resume the graph until it finishes or hits an interrupt()."""
    config = default_run_config(thread_id)
    steps_seen: list[str] = []
    interrupted_payload: Optional[dict[str, Any]] = None

    for chunk in compiled_graph.stream(graph_input, config, stream_mode="updates"):
        for key, value in chunk.items():
            if key == "__interrupt__":
                if value:
                    interrupted_payload = getattr(value[0], "value", value[0])
            else:
                steps_seen.append(key)
                if on_step is not None:
                    on_step(key)

    snapshot = compiled_graph.get_state(config)
    brief: Optional[MarketBrief] = snapshot.values.get("brief") if snapshot and snapshot.values else None
    return {
        "interrupt": interrupted_payload,
        "brief": brief,
        "steps": steps_seen,
    }


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "thread_id": None,
        "pending_interrupt": None,
        "brief": None,
        "steps_log": [],
        "raw_request": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _run_and_update_state(graph_input: Any, thread_id: str) -> None:
    graph = get_compiled_graph()
    with st.status("Running Talent Market Scout...", expanded=True) as status:
        def _log_step(node_name: str) -> None:
            st.session_state["steps_log"].append(node_name)
            st.write(f"Completed: {friendly_step_name(node_name)}")

        try:
            outcome = execute_graph_step(graph, graph_input, thread_id, on_step=_log_step)
        except Exception as exc:
            logger.exception("Streamlit graph execution failed: %s", exc)
            status.update(label="Run failed cleanly.", state="error")
            st.error("Unable to complete the market scout run right now. Please check API configuration and logs.")
            return

        st.session_state["pending_interrupt"] = outcome["interrupt"]
        st.session_state["brief"] = outcome["brief"]
        if outcome["interrupt"] is not None:
            status.update(label="Waiting for your input...", state="running")
        else:
            status.update(label="Market brief ready!", state="complete")


def _render_interrupt_form(payload: dict[str, Any], thread_id: str) -> None:
    kind = payload.get("type")
    if kind == "clarify":
        round_num = payload.get("round", 1)
        questions: list[str] = payload.get("questions") or []
        st.warning(f"Clarification needed (round {round_num})")
        with st.form(f"clarify_form_{thread_id}_{round_num}"):
            answers: list[str] = []
            for idx, q in enumerate(questions):
                answers.append(st.text_input(q, key=f"clarify_q_{round_num}_{idx}"))
            submitted = st.form_submit_button("Submit Answers")
        if submitted:
            _run_and_update_state(Command(resume=answers), thread_id)
            st.rerun()
        return

    if kind == "approve_plan":
        plan = payload.get("plan") or {}
        st.info("Review and approve the search plan before fetching postings.")
        with st.form(f"approve_plan_form_{thread_id}"):
            primary_title = st.text_input("Primary job title", value=str(plan.get("primary_title", "")))
            location = st.text_input("Location filter (Adzuna 'where')", value=str(plan.get("location", "")))
            country = st.text_input("Country code (2-letter)", value=str(plan.get("country", "us")))
            max_days_old = st.number_input(
                "Max posting age (days)",
                min_value=1,
                max_value=365,
                value=int(plan.get("max_days_old", 30)),
            )
            submitted = st.form_submit_button("Approve & Fetch Postings")
        if submitted:
            edits = {
                "primary_title": primary_title.strip(),
                "location": location.strip(),
                "country": country.strip().lower(),
                "max_days_old": int(max_days_old),
            }
            _run_and_update_state(Command(resume={"approved": True, "plan": edits}), thread_id)
            st.rerun()


def _render_brief(brief: MarketBrief) -> None:
    warnings = collect_brief_warnings(brief)
    if warnings:
        st.warning("Some steps used a fallback or encountered an issue:\n\n" + "\n".join(f"- {w}" for w in warnings))

    d = brief.demand
    c = brief.compensation
    median_display = f"{c.currency} {c.median:,.0f}" if c.median is not None else "Insufficient data"

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Relevant Postings", d.relevant_count)
    col2.metric("Median Pay", median_display)
    col2.caption(f"{c.disclosed_count} postings · {c.confidence} confidence")
    col3.metric("Pay Disclosure", f"{c.disclosure_rate * 100:.1f}%")
    col4.metric("Hiring Outlook", brief.outlook)

    st.caption(brief.skill_coverage_note)

    tab_md, tab_json, tab_notes = st.tabs(["Market Brief (Markdown)", "Structured JSON", "Run Trace"])
    markdown = render_brief_markdown(brief)
    json_str = brief.model_dump_json(indent=2)

    with tab_md:
        st.markdown(markdown)
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download Markdown (.md)",
            data=markdown,
            file_name="market_brief.md",
            mime="text/markdown",
        )
        dl2.download_button(
            "Download JSON (.json)",
            data=json_str,
            file_name="market_brief.json",
            mime="application/json",
        )

    with tab_json:
        st.code(json_str, language="json")

    with tab_notes:
        friendly_steps = [friendly_step_name(s) for s in st.session_state.get("steps_log", [])]
        st.write("Completed steps:", friendly_steps)
        st.json(brief.run_notes.model_dump())


def main() -> None:
    st.set_page_config(page_title="Talent Market Scout Agent", layout="wide")
    _init_session_state()

    st.title("Talent Market Scout Agent")
    st.caption("Evidence-backed hiring market briefs powered by LangGraph and the Adzuna API.")

    with st.sidebar:
        st.header("Options")
        approve_plan = st.checkbox(
            "Approve search plan before fetching",
            value=False,
            help="When enabled, pauses after planning so you can review or edit search parameters.",
        )
        if st.button("Reset Session"):
            for key in ("thread_id", "pending_interrupt", "brief", "steps_log", "raw_request"):
                st.session_state[key] = [] if key == "steps_log" else ("" if key == "raw_request" else None)
            st.rerun()

    with st.form("hiring_request_form"):
        raw_request = st.text_input(
            "Hiring Request",
            value=st.session_state.get("raw_request", ""),
            placeholder="e.g. Data Analyst, Bangalore  or  Engineer, Texas",
        )
        start_clicked = st.form_submit_button("Scout Market")

    if start_clicked:
        cleaned = raw_request.strip()
        if not cleaned:
            st.error("Please enter a hiring request.")
        else:
            thread_id = f"ui-{uuid.uuid4().hex[:8]}"
            st.session_state["thread_id"] = thread_id
            st.session_state["raw_request"] = cleaned
            st.session_state["steps_log"] = []
            st.session_state["brief"] = None
            st.session_state["pending_interrupt"] = None
            _run_and_update_state(
                make_initial_state(cleaned, require_plan_approval=approve_plan),
                thread_id,
            )

    if st.session_state.get("pending_interrupt") and st.session_state.get("thread_id"):
        _render_interrupt_form(
            st.session_state["pending_interrupt"],
            st.session_state["thread_id"],
        )

    if st.session_state.get("brief") is not None:
        _render_brief(st.session_state["brief"])


if __name__ == "__main__":
    main()

