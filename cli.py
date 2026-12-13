"""Interactive CLI runner for the Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import json
import logging
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from langgraph.types import Command

from app.graph import build_graph, default_run_config
from app.render import render_brief_markdown
from app.schemas import MarketBrief
from app.state import make_initial_state

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Talent Market Scout Agent — turn a hiring request into an evidence-backed brief."
    )
    parser.add_argument(
        "request",
        nargs="?",
        default=None,
        help="Hiring request text (e.g. 'Data Analyst, Bangalore'). Prompted if omitted.",
    )
    parser.add_argument(
        "--approve-plan",
        action="store_true",
        default=False,
        help="Pause for search plan approval/editing before fetching postings (OFF by default).",
    )
    parser.add_argument(
        "--save-sample",
        default=None,
        help="Save JSON, Markdown, and Q&A transcript under --output-dir/<name>.*.",
    )
    parser.add_argument(
        "--output-dir",
        default="samples",
        help="Directory for --save-sample outputs (default: samples).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Also print the structured JSON brief after Markdown output.",
    )
    return parser


def _handle_interrupt(
    payload: dict[str, Any],
    *,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> Any:
    """Prompt the user in the terminal for either a clarify or approve_plan interrupt."""
    kind = payload.get("type")
    if kind == "clarify":
        round_num = payload.get("round", 1)
        questions: list[str] = payload.get("questions") or []
        print_fn(f"\n--- Clarification needed (round {round_num}) ---")
        answers: list[str] = []
        for idx, q in enumerate(questions, start=1):
            print_fn(f"Q{idx}: {q}")
            ans = input_fn(f"A{idx}> ").strip()
            answers.append(ans)
        return answers

    if kind == "approve_plan":
        plan = payload.get("plan") or {}
        print_fn("\n--- Search Plan Approval ---")
        print_fn(json.dumps(plan, indent=2))
        print_fn("Press Enter to approve as-is, or enter overrides (leave blank to keep current):")
        edits: dict[str, Any] = {}
        new_title = input_fn(f"primary_title [{plan.get('primary_title', '')}]> ").strip()
        if new_title:
            edits["primary_title"] = new_title
        new_location = input_fn(f"location [{plan.get('location', '')}]> ").strip()
        if new_location:
            edits["location"] = new_location
        new_days = input_fn(f"max_days_old [{plan.get('max_days_old', 30)}]> ").strip()
        if new_days.isdigit():
            edits["max_days_old"] = int(new_days)
        return {"approved": True, "plan": edits} if edits else {"approved": True}

    return input_fn(f"Resume ({payload})> ")


def save_sample_outputs(
    brief: MarketBrief,
    *,
    sample_name: str,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write <sample_name>.json and <sample_name>.md (with Q&A included in run_notes)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_file = out_path / f"{sample_name}.json"
    md_file = out_path / f"{sample_name}.md"

    json_file.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    md_file.write_text(render_brief_markdown(brief), encoding="utf-8")
    return json_file, md_file


def run_cli(
    raw_request: str,
    *,
    approve_plan: bool = False,
    save_sample: Optional[str] = None,
    output_dir: str = "samples",
    print_json: bool = False,
    graph: Any = None,
    input_fn: Callable[[str], str] = input,
    print_fn: Optional[Callable[[str], None]] = None,
) -> MarketBrief:
    """Execute one full interactive Talent Market Scout run and return the MarketBrief."""
    out = print_fn or (lambda msg: print(msg, flush=True))
    compiled = graph or build_graph()
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    config = default_run_config(thread_id)

    current_input: Any = make_initial_state(
        raw_request,
        require_plan_approval=approve_plan,
    )

    while True:
        interrupted_payload: Optional[dict[str, Any]] = None
        for chunk in compiled.stream(current_input, config, stream_mode="updates"):
            for key, value in chunk.items():
                if key == "__interrupt__":
                    if value:
                        interrupted_payload = getattr(value[0], "value", value[0])
                else:
                    out(f"[step] {key}")

        if interrupted_payload is not None:
            resume_val = _handle_interrupt(
                interrupted_payload,
                input_fn=input_fn,
                print_fn=out,
            )
            current_input = Command(resume=resume_val)
            continue
        break

    snapshot = compiled.get_state(config)
    brief: MarketBrief = snapshot.values["brief"]
    markdown = render_brief_markdown(brief)
    out("\n" + markdown)

    if print_json:
        out("\n--- JSON ---")
        out(brief.model_dump_json(indent=2))

    if save_sample:
        json_file, md_file = save_sample_outputs(
            brief,
            sample_name=save_sample,
            output_dir=output_dir,
        )
        out(f"\nSaved sample outputs to {md_file} and {json_file}")

    return brief


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    raw_request = args.request
    if not raw_request:
        raw_request = input("Enter hiring request (e.g. 'Data Analyst, Bangalore'): ").strip()
    if not raw_request:
        print("Hiring request cannot be empty.")
        return 1

    try:
        run_cli(
            raw_request,
            approve_plan=args.approve_plan,
            save_sample=args.save_sample,
            output_dir=args.output_dir,
            print_json=args.json,
        )
    except Exception as exc:
        logger.exception("CLI run failed: %s", exc)
        print("Run failed cleanly due to an unexpected error. Check logs for details.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
