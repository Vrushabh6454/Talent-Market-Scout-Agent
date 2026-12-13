"""Fetch node: model calls search_jobs tool (content_and_artifact) with LLM error fallback."""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, ToolMessage

from app.config import HARD_CAP_POSTINGS, MAX_FETCH_TOOL_CALLS
from app.llm import invoke_model_with_tools
from app.logic.dedupe import dedupe_postings
from app.prompts import build_fetch_messages
from app.schemas import HiringRequest, Posting, SearchPlan
from app.state import ScoutState
from app.tools.adzuna import AdzunaClient, make_search_jobs_tool

logger = logging.getLogger(__name__)


def make_fetch_node(
    primary_model: BaseChatModel,
    adzuna_client: AdzunaClient,
    *,
    fallback_model: Optional[BaseChatModel] = None,
    max_tool_calls: int = MAX_FETCH_TOOL_CALLS,
) -> Callable[[ScoutState], dict[str, Any]]:
    """Create the fetch LangGraph node using @tool(response_format='content_and_artifact')."""

    def fetch_node(state: ScoutState) -> dict[str, Any]:
        plan: SearchPlan = state["plan"]  # type: ignore[assignment]
        request = state.get("request") or HiringRequest(
            role=plan.primary_title,
            location=plan.location,
        )
        existing_postings: dict[str, Posting] = state.get("postings") or {}

        # Code locks country, location, and max_days_old from SearchPlan.
        search_tool = make_search_jobs_tool(
            adzuna_client,
            country=plan.country,
            location=plan.location,
            max_days_old=plan.max_days_old,
        )
        bound_model = primary_model.bind_tools([search_tool])
        fallback_bound = fallback_model.bind_tools([search_tool]) if fallback_model is not None else None

        messages: list[BaseMessage] = build_fetch_messages(
            plan,
            request,
            existing_count=len(existing_postings),
            max_calls=max_tool_calls,
        )

        collected: list[Posting] = []
        notes: list[str] = []
        calls_used = 0
        search_success_count = 0
        search_failure_count = 0
        fallback_note_logged = False

        def _run_tool_call(tc: dict[str, Any]) -> list[Posting]:
            nonlocal search_success_count, search_failure_count
            tool_msg: ToolMessage = search_tool.invoke(tc)
            messages.append(tool_msg)
            if isinstance(tool_msg.content, str) and tool_msg.content.startswith("Search failed"):
                search_failure_count += 1
                notes.append("An Adzuna search request failed or timed out.")
                return []
            search_success_count += 1
            batch: list[Posting] = []
            for raw in getattr(tool_msg, "artifact", None) or []:
                posting = raw if isinstance(raw, Posting) else Posting.model_validate(raw)
                batch.append(posting)
            return batch

        try:
            while calls_used < max_tool_calls and (len(existing_postings) + len(collected) < HARD_CAP_POSTINGS):
                ai_msg, llm_notes = invoke_model_with_tools(
                    bound_model,
                    messages,
                    fallback_bound_model=fallback_bound,
                    primary_model_id=id(primary_model),
                )
                if llm_notes and not fallback_note_logged:
                    notes.extend(llm_notes)
                    fallback_note_logged = True
                messages.append(ai_msg)

                tool_calls = getattr(ai_msg, "tool_calls", None) or []
                if not tool_calls:
                    break

                for tc in tool_calls:
                    if calls_used >= max_tool_calls:
                        break
                    calls_used += 1
                    collected.extend(_run_tool_call(tc))
                    if len(existing_postings) + len(collected) >= HARD_CAP_POSTINGS:
                        break
        except Exception as exc:
            logger.warning("Fetch tool-calling LLM failed; using deterministic search fallback: %s", exc)
            notes.append(
                "Used deterministic search fallback because the LLM tool-calling step was temporarily unavailable."
            )

        # Deterministic safety net: if no tool calls succeeded/ran yet, execute page 1 directly.
        if calls_used == 0 and search_success_count == 0 and search_failure_count == 0:
            if not any("deterministic search fallback" in n.lower() for n in notes):
                notes.append("Model issued 0 search tool calls; ran fallback page-1 fetch from plan.")
            collected.extend(
                _run_tool_call(
                    {
                        "name": "search_jobs",
                        "args": {"what": plan.primary_title, "page": 1},
                        "id": "fallback_fetch_1",
                        "type": "tool_call",
                    }
                )
            )

        remaining_capacity = max(0, HARD_CAP_POSTINGS - len(existing_postings))
        new_unique = dedupe_postings(collected, existing=existing_postings)
        if len(new_unique) > remaining_capacity:
            trimmed_items = list(new_unique.items())[:remaining_capacity]
            new_unique = dict(trimmed_items)
            notes.append(f"Reached hard cap of {HARD_CAP_POSTINGS} stored postings.")

        return {
            "postings": new_unique,
            "search_success_count": search_success_count,
            "search_failure_count": search_failure_count,
            "notes": notes,
        }

    return fetch_node
