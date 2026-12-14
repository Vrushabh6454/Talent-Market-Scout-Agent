"""Render a structured MarketBrief into client-ready Markdown."""

from __future__ import annotations

from app.schemas import MarketBrief


def render_brief_markdown(brief: MarketBrief) -> str:
    """Convert a MarketBrief Pydantic model into clean, readable Markdown."""
    lines: list[str] = []
    lines.append("# Talent Market Brief")
    lines.append("")
    lines.append("## Summary")
    lines.append(brief.summary)
    lines.append("")

    # Demand
    d = brief.demand
    lines.append("## Demand & Volume")
    lines.append(f"- **Relevant postings:** {d.relevant_count}")
    lines.append(
        f"- **Posted in last 7 days:** {d.posted_last_7_days} ({d.share_last_7_days * 100:.1f}%)"
    )
    lines.append(
        f"- **Posted in last 30 days:** {d.posted_last_30_days} ({d.share_last_30_days * 100:.1f}%)"
    )
    if d.top_employers:
        employers_str = ", ".join(f"{e.name} ({e.count})" for e in d.top_employers)
        lines.append(f"- **Top hiring employers:** {employers_str}")
    else:
        lines.append("- **Top hiring employers:** None disclosed")
    lines.append("")

    # Compensation
    c = brief.compensation
    lines.append("## Compensation")
    lines.append(
        f"- **Pay disclosure rate:** {c.disclosed_count} of {d.relevant_count} relevant postings "
        f"({c.disclosure_rate * 100:.1f}%)"
    )
    lines.append(f"- **Currency / Period:** {c.currency} ({c.period})")
    if c.median is not None and c.p25 is not None and c.p75 is not None:
        lines.append(f"- **Median:** {c.currency} {c.median:,.0f}")
        lines.append(f"- **Middle 50% (P25–P75):** {c.currency} {c.p25:,.0f} – {c.p75:,.0f}")
    else:
        lines.append("- **Salary band:** Insufficient disclosed data")
    if c.note:
        lines.append(f"- **Notes:** {c.note}")
    lines.append("")

    # Skills
    lines.append("## Top Requested Skills")
    lines.append(f"_{brief.skill_coverage_note}_")
    lines.append("")
    if brief.skills:
        lines.append("| Skill | Postings Mentioning | Share of Relevant |")
        lines.append("|---|---:|---:|")
        for sk in brief.skills[:12]:
            lines.append(f"| {sk.skill} | {sk.count} | {sk.share_of_relevant * 100:.1f}% |")
    elif brief.run_notes.skill_batches_failed > 0:
        lines.append("Skill analysis failed; no skill breakdown is available.")
    else:
        lines.append("No skills extracted from available snippets.")
    lines.append("")

    # Insights
    lines.append("## Evidence-Backed Insights")
    for ins in brief.insights:
        lines.append(f"- **[{ins.confidence}]** *(n={ins.postings_count} postings)* {ins.finding}")
    lines.append("")

    # Recommendations
    rec = brief.recommendations
    lines.append("## Recommendations")
    lines.append(f"- **Suggested job title:** {rec.suggested_title}")
    lines.append(f"- **Recommended salary band:** {rec.salary_band}")
    skills_lead = ", ".join(rec.top_skills) if rec.top_skills else "N/A"
    lines.append(f"- **Top skills to lead with:** {skills_lead}")
    lines.append("")

    # Hiring Outlook
    lines.append("## Hiring Outlook")
    lines.append(f"**{brief.outlook}** — {brief.outlook_reason}")
    lines.append(
        "_Note: Outlook reflects job posting demand only; candidate supply data is not included._"
    )
    lines.append("")

    # Run Notes
    rn = brief.run_notes
    lines.append("## Run Notes")
    lines.append(f"- **Postings fetched (deduped):** {rn.postings_fetched}")
    lines.append(f"- **Relevant postings analysed:** {rn.postings_relevant}")
    if rn.skill_batches_failed > 0 and rn.postings_with_any_skill == 0:
        lines.append("- **Skill extraction:** Skill analysis failed")
    else:
        lines.append(f"- **Relevant postings mentioning >=1 skill:** {rn.postings_with_any_skill}")
    if rn.questions_asked:
        lines.append("- **Clarifying Q&A:**")
        for qa in rn.questions_asked:
            lines.append(f"  - Q: {qa.question} -> A: {qa.answer}")
    else:
        lines.append("- **Clarifying Q&A:** None needed")
    if rn.broadening_steps:
        lines.append("- **Broadening applied:**")
        for step in rn.broadening_steps:
            lines.append(f"  - {step}")
    if rn.assumptions:
        lines.append("- **Assumptions & notes:**")
        for item in rn.assumptions:
            lines.append(f"  - {item}")
    lines.append("")
    lines.append(f"---")
    lines.append(brief.source)

    return "\n".join(lines)
