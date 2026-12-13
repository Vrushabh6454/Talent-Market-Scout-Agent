"""Pure Python skill normalization, alias merging, and per-posting counting."""

from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

from app.config import SKILL_ALIASES
from app.schemas import PostingSkills, SkillCount

_SPACE_RE = re.compile(r"\s+")
_EDGE_PUNCT_RE = re.compile(r"^[\s,.;:!?()\[\]]+|[\s,.;:!?()\[\]]+$")


def normalize_skill(raw_skill: str) -> str:
    """Normalize a raw skill name using SKILL_ALIASES while collapsing case variants."""
    cleaned = _SPACE_RE.sub(" ", _EDGE_PUNCT_RE.sub("", raw_skill)).strip()
    if not cleaned:
        return ""
    lookup = cleaned.lower()
    if lookup in SKILL_ALIASES:
        return SKILL_ALIASES[lookup]
    # Normalize all-lowercase multi-letter tokens (e.g. 'analytics' -> 'Analytics')
    if cleaned.islower() and len(cleaned) > 1:
        return cleaned.title()
    return cleaned


def aggregate_skills(
    relevant_ids: Sequence[str],
    extractions: Sequence[PostingSkills],
) -> tuple[list[SkillCount], int]:
    """Count canonical skills once per relevant posting and count postings mentioning any skill."""
    relevant_set = set(relevant_ids)
    per_posting: dict[str, set[str]] = {}

    for item in extractions:
        if item.posting_id not in relevant_set:
            continue
        bucket = per_posting.setdefault(item.posting_id, set())
        for raw in item.skills:
            canonical = normalize_skill(raw)
            if canonical:
                bucket.add(canonical)

    postings_with_any_skill = sum(1 for skills in per_posting.values() if skills)

    counts: Counter[str] = Counter()
    for skills in per_posting.values():
        for skill in skills:
            counts[skill] += 1

    total_relevant = len(relevant_set)
    ranked = [
        SkillCount(
            skill=skill,
            count=count,
            share_of_relevant=round(count / total_relevant, 4) if total_relevant > 0 else 0.0,
        )
        for skill, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))
    ]
    return ranked, postings_with_any_skill
