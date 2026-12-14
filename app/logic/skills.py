"""Pure Python skill normalization, alias/case merging, and per-posting counting."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Sequence

from app.config import SKILL_ALIASES
from app.schemas import PostingSkills, SkillCount

_SPACE_RE = re.compile(r"\s+")
# Preserve leading '.' for skills like '.NET' while stripping punctuation edges.
_EDGE_PUNCT_RE = re.compile(r"^[\s,;!?()\[\]]+|[\s,.;:!?()\[\]]+$")


def normalize_skill(raw_skill: str) -> str:
    """Normalize a raw skill name using SKILL_ALIASES while collapsing pure-lowercase tokens."""
    cleaned = _SPACE_RE.sub(" ", _EDGE_PUNCT_RE.sub("", raw_skill)).strip()
    if not cleaned:
        return ""
    lookup = cleaned.lower()
    if lookup in SKILL_ALIASES:
        return SKILL_ALIASES[lookup]
    if cleaned.islower() and len(cleaned) > 1:
        return cleaned.title()
    return cleaned


def _pick_display_name(variants: Counter[str]) -> str:
    """Pick the best canonical display label among case variants of the same skill."""
    # Prefer variants with mixed/upper casing (e.g. 'DataOps' over 'dataops'), then higher frequency.
    return sorted(
        variants.items(),
        key=lambda kv: (kv[0].islower(), -kv[1], kv[0]),
    )[0][0]


def aggregate_skills(
    relevant_ids: Sequence[str],
    extractions: Sequence[PostingSkills],
) -> tuple[list[SkillCount], int]:
    """Count canonical skills once per relevant posting, merging aliases and case variants."""
    relevant_set = set(relevant_ids)
    per_posting_keys: dict[str, set[str]] = {}
    variant_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for item in extractions:
        if item.posting_id not in relevant_set:
            continue
        bucket = per_posting_keys.setdefault(item.posting_id, set())
        seen_in_posting: set[str] = set()
        for raw in item.skills:
            canonical = normalize_skill(raw)
            if not canonical:
                continue
            key = canonical.lower()
            bucket.add(key)
            if key not in seen_in_posting:
                variant_counts[key][canonical] += 1
                seen_in_posting.add(key)

    postings_with_any_skill = sum(1 for skills in per_posting_keys.values() if skills)

    counts: Counter[str] = Counter()
    for keys in per_posting_keys.values():
        for key in keys:
            counts[key] += 1

    total_relevant = len(relevant_set)
    ranked = [
        SkillCount(
            skill=_pick_display_name(variant_counts[key]),
            count=count,
            share_of_relevant=round(count / total_relevant, 4) if total_relevant > 0 else 0.0,
        )
        for key, count in sorted(
            counts.items(),
            key=lambda kv: (-kv[1], _pick_display_name(variant_counts[kv[0]]).lower()),
        )
    ]
    return ranked, postings_with_any_skill
