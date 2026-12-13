"""Pure Python salary normalization, hourly annualization, and quartile computation."""

from __future__ import annotations

import statistics
from typing import Optional, Sequence

from app.config import (
    COUNTRY_SALARY_RULES,
    DEFAULT_SALARY_RULE,
    MIN_SALARIES_FOR_BAND,
)
from app.schemas import Compensation, Posting


def compute_compensation(
    postings: Sequence[Posting],
    *,
    country: str,
    requested_currency: Optional[str] = None,
) -> tuple[Compensation, list[str]]:
    """Compute compensation metrics from real (non-predicted) salaries in local currency."""
    rule = COUNTRY_SALARY_RULES.get(country.strip().lower(), DEFAULT_SALARY_RULE)
    notes: list[str] = []

    annual_salaries: list[float] = []
    hourly_converted = 0
    ambiguous_dropped = 0
    outliers_dropped = 0
    predicted_dropped = 0

    for p in postings:
        if p.salary_is_predicted:
            if p.salary_min is not None or p.salary_max is not None:
                predicted_dropped += 1
            continue

        lo = p.salary_min if (p.salary_min is not None and p.salary_min > 0) else None
        hi = p.salary_max if (p.salary_max is not None and p.salary_max > 0) else None
        if lo is None and hi is None:
            continue
        if lo is not None and hi is not None:
            midpoint = (lo + hi) / 2.0
        else:
            midpoint = float(lo if lo is not None else hi)  # type: ignore[arg-type]

        # Only convert clearly hourly rates; never guess monthly pay from a low number alone.
        if midpoint <= rule.hourly_max:
            annual = midpoint * 2080.0
            hourly_converted += 1
        elif midpoint < rule.plausible_annual_min:
            ambiguous_dropped += 1
            continue
        else:
            annual = midpoint

        if annual < rule.plausible_annual_min or annual > rule.plausible_annual_max:
            outliers_dropped += 1
            continue

        annual_salaries.append(annual)

    total_relevant = len(postings)
    disclosed_count = len(annual_salaries)
    disclosure_rate = round(disclosed_count / total_relevant, 4) if total_relevant > 0 else 0.0

    note_parts: list[str] = []
    if predicted_dropped:
        note_parts.append(f"Excluded {predicted_dropped} predicted salary estimate(s).")
    if hourly_converted:
        note_parts.append(f"Converted {hourly_converted} hourly rate(s) to annual (x2080 hours).")
    if ambiguous_dropped:
        msg = (
            f"Dropped {ambiguous_dropped} ambiguous low salary value(s) without an explicit pay period."
        )
        note_parts.append(msg)
        notes.append(msg)
    if outliers_dropped:
        note_parts.append(f"Dropped {outliers_dropped} implausible salary outlier(s).")

    # Never invent FX rates: always report in local currency unless a cited FX source is used.
    if requested_currency and requested_currency.strip().upper() != rule.currency:
        req_curr = requested_currency.strip().upper()
        fx_msg = (
            f"Reported in local currency {rule.currency} (requested {req_curr}); "
            "no currency conversion applied to avoid unverified FX rates."
        )
        note_parts.append(fx_msg)
        notes.append(fx_msg)

    if hourly_converted:
        notes.append(f"Assumed 2080 hours/year for {hourly_converted} hourly salary posting(s).")

    if disclosed_count < MIN_SALARIES_FOR_BAND:
        note_parts.append(
            f"Insufficient disclosed non-predicted salaries ({disclosed_count} < {MIN_SALARIES_FOR_BAND}) "
            "to compute a reliable band."
        )
        return (
            Compensation(
                disclosed_count=disclosed_count,
                disclosure_rate=disclosure_rate,
                currency=rule.currency,
                period="annual",
                median=None,
                p25=None,
                p75=None,
                note=" ".join(note_parts),
            ),
            notes,
        )

    median = round(statistics.median(annual_salaries), 2)
    q1, _q2, q3 = statistics.quantiles(annual_salaries, n=4, method="inclusive")
    return (
        Compensation(
            disclosed_count=disclosed_count,
            disclosure_rate=disclosure_rate,
            currency=rule.currency,
            period="annual",
            median=median,
            p25=round(q1, 2),
            p75=round(q3, 2),
            note=" ".join(note_parts),
        ),
        notes,
    )
