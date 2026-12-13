"""Clarify node: pure-Python HITL interrupt that collects user answers."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from app.schemas import QA
from app.state import ScoutState


def _normalize_answers(questions: list[str], raw_answers: Any) -> list[QA]:
    """Convert flexible Command(resume=...) payloads into QA records."""
    if isinstance(raw_answers, dict):
        if "answers" in raw_answers and isinstance(raw_answers["answers"], list):
            return _normalize_answers(questions, raw_answers["answers"])
        items: list[QA] = []
        for idx, q in enumerate(questions):
            ans = raw_answers.get(q)
            if ans is None:
                ans = raw_answers.get(str(idx), raw_answers.get(f"q{idx + 1}", ""))
            items.append(QA(question=q, answer=str(ans).strip() or "(no answer provided)"))
        return items

    if isinstance(raw_answers, list):
        items = []
        for idx, q in enumerate(questions):
            ans = raw_answers[idx] if idx < len(raw_answers) else ""
            items.append(QA(question=q, answer=str(ans).strip() or "(no answer provided)"))
        return items

    text = str(raw_answers).strip() if raw_answers is not None else ""
    if not questions:
        return [QA(question="Clarification", answer=text or "(no answer provided)")]
    if len(questions) == 1:
        return [QA(question=questions[0], answer=text or "(no answer provided)")]
    return [QA(question=" / ".join(questions), answer=text or "(no answer provided)")]


def clarify_node(state: ScoutState) -> dict[str, Any]:
    """Pause execution via interrupt() and resume with user answers (no LLM calls)."""
    questions = list(state.get("questions") or [])
    next_round = int(state.get("clarify_rounds", 0)) + 1

    raw_answers = interrupt(
        {
            "type": "clarify",
            "round": next_round,
            "questions": questions,
        }
    )

    qa_items = _normalize_answers(questions, raw_answers)
    return {
        "qa_history": qa_items,
        "clarify_rounds": next_round,
        "questions": [],
    }
