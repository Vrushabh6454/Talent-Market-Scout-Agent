"""Intake node: parses raw hiring request and checks whether clarification is needed."""

from __future__ import annotations

from typing import Any, Callable, Optional

from langchain_core.language_models import BaseChatModel

from app.config import MAX_CLARIFY_ROUNDS
from app.llm import invoke_structured
from app.prompts import build_intake_messages
from app.schemas import ClarityCheck
from app.state import ScoutState


def make_intake_node(
    primary_model: BaseChatModel,
    fallback_model: Optional[BaseChatModel] = None,
) -> Callable[[ScoutState], dict[str, Any]]:
    """Create the intake LangGraph node."""

    def intake_node(state: ScoutState) -> dict[str, Any]:
        raw_request = state.get("raw_request", "").strip()
        qa_history = state.get("qa_history") or []
        clarify_rounds = int(state.get("clarify_rounds", 0))

        messages = build_intake_messages(raw_request, qa_history, clarify_rounds)
        check, llm_notes = invoke_structured(
            ClarityCheck,
            messages,
            primary_model=primary_model,
            fallback_model=fallback_model,
        )

        notes: list[str] = list(llm_notes)
        is_clear = check.is_clear
        questions = check.questions

        # Stop clarifying after MAX_CLARIFY_ROUNDS and record an explicit assumption.
        if not is_clear and clarify_rounds >= MAX_CLARIFY_ROUNDS:
            is_clear = True
            questions = []
            notes.append(
                f"Clarification limit ({MAX_CLARIFY_ROUNDS} rounds) reached; proceeding with assumed "
                f"role='{check.request.role}' and location='{check.request.location}'."
            )
        elif not is_clear and not questions:
            # Guard against inconsistent LLM output where is_clear=False but no questions were provided.
            questions = [
                f"Could you specify the exact specialization and city/region for '{raw_request}'?"
            ]

        return {
            "request": check.request,
            "is_clear": is_clear,
            "questions": questions if not is_clear else [],
            "notes": notes,
        }

    return intake_node
