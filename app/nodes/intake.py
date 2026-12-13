"""Intake node: parses raw hiring request and falls back cleanly on LLM errors."""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Optional

from langchain_core.language_models import BaseChatModel

from app.config import MAX_CLARIFY_ROUNDS
from app.llm import invoke_structured
from app.prompts import build_intake_messages
from app.schemas import ClarityCheck, HiringRequest, QA
from app.state import ScoutState

logger = logging.getLogger(__name__)

_BROAD_ROLES = {"engineer", "manager", "developer", "analyst", "consultant", "specialist", "lead"}
_BROAD_LOCATIONS = {"india", "us", "usa", "united states", "uk", "united kingdom", "texas", "california"}


def _fallback_clarity_check(
    raw_request: str,
    qa_history: list[QA],
    clarify_rounds: int,
) -> ClarityCheck:
    """Deterministic fallback parser when the LLM is unavailable."""
    parts = [p.strip() for p in re.split(r",|\bin\b", raw_request, maxsplit=1) if p.strip()]
    role = parts[0] if parts else raw_request.strip() or "Role"
    location = parts[1] if len(parts) > 1 else ""

    # Apply any Q&A answers already collected.
    for qa in qa_history:
        q_low = qa.question.lower()
        ans = qa.answer.strip()
        if not ans or ans == "(no answer provided)":
            continue
        if any(k in q_low for k in ("role", "type", "field", "discipline", "specialization")):
            role = ans
        elif any(k in q_low for k in ("city", "location", "state", "metro", "where")):
            location = ans

    questions: list[str] = []
    if clarify_rounds == 0:
        if role.strip().lower() in _BROAD_ROLES:
            questions.append(f"What specific specialization for '{role}' are you hiring for?")
        if not location or location.strip().lower() in _BROAD_LOCATIONS:
            questions.append("Which specific city or metropolitan area should we target?")

    return ClarityCheck(
        is_clear=len(questions) == 0,
        request=HiringRequest(role=role, location=location),
        questions=questions,
    )


def make_intake_node(
    primary_model: BaseChatModel,
    fallback_model: Optional[BaseChatModel] = None,
) -> Callable[[ScoutState], dict[str, Any]]:
    """Create the intake LangGraph node."""

    def intake_node(state: ScoutState) -> dict[str, Any]:
        raw_request = state.get("raw_request", "").strip()
        qa_history = list(state.get("qa_history") or [])
        clarify_rounds = int(state.get("clarify_rounds", 0))

        messages = build_intake_messages(raw_request, qa_history, clarify_rounds)
        notes: list[str] = []
        try:
            check, llm_notes = invoke_structured(
                ClarityCheck,
                messages,
                primary_model=primary_model,
                fallback_model=fallback_model,
            )
            notes.extend(llm_notes)
        except Exception as exc:
            logger.warning("Intake LLM failed; using deterministic request fallback: %s", exc)
            check = _fallback_clarity_check(raw_request, qa_history, clarify_rounds)
            notes.append(
                "Used rule-based request parsing fallback because the LLM was temporarily unavailable."
            )

        is_clear = check.is_clear
        questions = check.questions

        if not is_clear and clarify_rounds >= MAX_CLARIFY_ROUNDS:
            is_clear = True
            questions = []
            notes.append(
                f"Clarification limit ({MAX_CLARIFY_ROUNDS} rounds) reached; proceeding with assumed "
                f"role='{check.request.role}' and location='{check.request.location}'."
            )
        elif not is_clear and not questions:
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
