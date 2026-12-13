"""Parallel batch skill extraction node invoked via LangGraph Send."""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from langchain_core.language_models import BaseChatModel

from app.llm import invoke_structured
from app.prompts import build_analyse_messages
from app.schemas import SkillBatch
from app.state import BatchWorkerState

logger = logging.getLogger(__name__)


def make_analyse_batch_node(
    primary_model: BaseChatModel,
    fallback_model: Optional[BaseChatModel] = None,
) -> Callable[[BatchWorkerState], dict[str, Any]]:
    """Create the analyse_batch worker node for LangGraph Send map-reduce."""

    def analyse_batch_node(state: BatchWorkerState) -> dict[str, Any]:
        postings = state["postings"]
        role = state["role"]
        batch_index = state["batch_index"]

        if not postings:
            return {"extractions": [], "notes": []}

        messages = build_analyse_messages(role, postings)
        try:
            result, llm_notes = invoke_structured(
                SkillBatch,
                messages,
                primary_model=primary_model,
                fallback_model=fallback_model,
            )
            return {"extractions": result.items, "notes": llm_notes}
        except Exception as exc:
            logger.warning("Skill extraction failed on batch %d: %s", batch_index, exc)
            return {
                "extractions": [],
                "notes": [f"Skill extraction unavailable for batch {batch_index}; skipped batch."],
            }

    return analyse_batch_node
