"""Deterministic confidence assignment rules."""

from __future__ import annotations

from typing import Literal

from app.schemas import ConfidenceLevel

_LEVEL_ORDER: list[ConfidenceLevel] = ["Low", "Medium", "High"]


def assign_confidence(
    postings_count: int,
    category: Literal["demand", "compensation", "skills"],
    *,
    disclosure_rate: float = 1.0,
    location_widened: bool = False,
) -> ConfidenceLevel:
    """Assign High/Medium/Low confidence from sample size n and apply downgrade caveats."""
    if postings_count >= 30:
        idx = 2
    elif postings_count >= 10:
        idx = 1
    else:
        idx = 0

    downgrade = location_widened or (category == "compensation" and disclosure_rate < 0.20)
    if downgrade and idx > 0:
        idx -= 1

    return _LEVEL_ORDER[idx]
