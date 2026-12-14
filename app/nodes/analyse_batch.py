"""Parallel batch skill extraction node with batch-level retry and failure tracking."""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from langchain_core.language_models import BaseChatModel

from app.llm import invoke_structured
from app.prompts import build_analyse_messages
from app.schemas import PostingSkills, SkillBatch
from app.state import BatchWorkerState

logger = logging.getLogger(__name__)


def make_analyse_batch_node(
    primary_model: BaseChatModel,
    fallback_model: Optional[BaseChatModel] = None,
    *,
    batch_retries: int = 1,
) -> Callable[[BatchWorkerState], dict[str, Any]]:
    """Create the analyse_batch worker node for LangGraph Send map-reduce."""

    def analyse_batch_node(state: BatchWorkerState) -> dict[str, Any]:
        postings = state["postings"]
        role = state["role"]
        batch_index = state["batch_index"]

        if not postings:
            return {
                "extractions": [],
                "skill_batches_total": 0,
                "skill_batches_failed": 0,
                "notes": [],
            }

        messages = build_analyse_messages(role, postings)
        last_exc: Optional[Exception] = None

        # Retry the whole batch first; if a large batch still fails, try splitting into halves.
        for attempt in range(batch_retries + 1):
            try:
                result, llm_notes = invoke_structured(
                    SkillBatch,
                    messages,
                    primary_model=primary_model,
                    fallback_model=fallback_model,
                )
                return {
                    "extractions": result.items,
                    "skill_batches_total": 1,
                    "skill_batches_failed": 0,
                    "notes": llm_notes,
                }
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Skill extraction attempt %d/%d failed on batch %d: %s",
                    attempt + 1,
                    batch_retries + 1,
                    batch_index,
                    exc,
                )

        if len(postings) > 10:
            mid = len(postings) // 2
            halves = [postings[:mid], postings[mid:]]
            combined_items: list[PostingSkills] = []
            combined_notes: list[str] = []
            try:
                for sub_batch in halves:
                    sub_res, sub_notes = invoke_structured(
                        SkillBatch,
                        build_analyse_messages(role, sub_batch),
                        primary_model=primary_model,
                        fallback_model=fallback_model,
                    )
                    combined_items.extend(sub_res.items)
                    combined_notes.extend(sub_notes)
                return {
                    "extractions": combined_items,
                    "skill_batches_total": 1,
                    "skill_batches_failed": 0,
                    "notes": combined_notes,
                }
            except Exception as split_exc:
                last_exc = split_exc
                logger.warning(
                    "Split-batch skill extraction retry also failed on batch %d: %s",
                    batch_index,
                    split_exc,
                )

        logger.warning("Skill analysis failed on batch %d after retries: %s", batch_index, last_exc)
        return {
            "extractions": [],
            "skill_batches_total": 1,
            "skill_batches_failed": 1,
            "notes": [f"Skill analysis failed for batch {batch_index + 1} after retry."],
        }

    return analyse_batch_node
