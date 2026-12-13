"""Fetch node: model calls search_jobs tool (content_and_artifact) and dedupes postings."""

from __future__ import annotations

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
        fallback_note_logged = False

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
                tool_msg: ToolMessage = search_tool.invoke(tc)
                messages.append(tool_msg)

                artifact = getattr(tool_msg, "artifact", None) or []
                for raw in artifact:
                    posting = raw if isinstance(raw, Posting) else Posting.model_validate(raw)
                    collected.append(posting)

                if isinstance(tool_msg.content, str) and tool_msg.content.startswith("Search failed"):
                    notes.append(tool_msg.content)

                if len(existing_postings) + len(collected) >= HARD_CAP_POSTINGS:
                    break

        # Deterministic safety net: if the model made zero tool calls, execute page 1 directly.
        if calls_used == 0 and not collected:
            notes.append("Model issued 0 search tool calls; ran fallback page-1 fetch from plan.")
            fallback_msg: ToolMessage = search_tool.invoke(
                {
                    "name": "search_jobs",
                    "args": {"what": plan.primary_title, "page": 1},
                    "id": "fallback_fetch_1",
                    "type": "tool_call",
                }
            )
            for raw in getattr(fallback_msg, "artifact", None) or []:
                posting = raw if isinstance(raw, Posting) else Posting.model_validate(raw)
                collected.append(posting)

        remaining_capacity = max(0, HARD_CAP_POSTINGS - len(existing_postings))
        new_unique = dedupe_postings(collected, existing=existing_postings)
        if len(new_unique) > remaining_capacity:
            trimmed_items = list(new_unique.items())[:remaining_capacity]
            new_unique = dict(trimmed_items)
            notes.append(f"Reached hard cap of {HARD_CAP_POSTINGS} stored postings.")

        return {
            "postings": new_unique,
            "notes": notes,
        }

    return fetch_node
