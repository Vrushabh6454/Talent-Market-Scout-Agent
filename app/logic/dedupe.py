"""Posting deduplication logic in pure Python."""

from __future__ import annotations

import re
from typing import Iterable, Optional

from app.schemas import Posting

_PUNCT_RE = re.compile(r"[^\w\s]")
_SPACE_RE = re.compile(r"\s+")


def _norm_text(value: str) -> str:
    cleaned = _PUNCT_RE.sub(" ", value.lower())
    return _SPACE_RE.sub(" ", cleaned).strip()


def posting_signature(posting: Posting) -> tuple[str, str, str]:
    """Build normalized (title, company, location) signature for deduplication."""
    return (
        _norm_text(posting.title),
        _norm_text(posting.company),
        _norm_text(posting.location),
    )


def dedupe_postings(
    new_postings: Iterable[Posting],
    *,
    existing: Optional[dict[str, Posting]] = None,
) -> dict[str, Posting]:
    """Deduplicate new postings against existing state by ID and normalized signature.

    Returns a dict of only the newly added unique postings (safe for merge_postings).
    """
    existing_map = existing or {}
    seen_ids: set[str] = set(existing_map.keys())
    seen_sigs: set[tuple[str, str, str]] = {
        posting_signature(p) for p in existing_map.values()
    }

    unique_new: dict[str, Posting] = {}
    for posting in new_postings:
        if not posting.id or posting.id in seen_ids:
            continue
        sig = posting_signature(posting)
        if sig in seen_sigs:
            continue
        seen_ids.add(posting.id)
        seen_sigs.add(sig)
        unique_new[posting.id] = posting

    return unique_new
