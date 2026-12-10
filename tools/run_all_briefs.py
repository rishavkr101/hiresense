"""Run the agent on all five briefs: ``uv run python -m tools.run_all_briefs``.

The agent reaches the profiles through the MCP server, started as its own process over
stdio, as in the real service. B2 pauses for clarification and is answered with the
recruiter's scripted answers (labels/reference_requirements.yaml); a proposed change to a
must-have (B4) is approved by the scripted recruiter, or declined with ``--decline-changes``.
Each listed candidate is shown next to its answer-key grade (3 strong, 2 qualified,
1 provisional, 0 not qualified; "-" when the candidate was not labelled for that brief).
The grades judge the brief as written, so after an approved change a relaxed fit shows 0.

Mock mode by default: no LLM calls, rule-based fallbacks. ``--live`` uses the LLM settings
from .env instead (costs money). ``--hashing`` skips the embedding model. Runs are written
to a throwaway database unless ``--database`` names one.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

from hiresense.container import Container
from hiresense.evaluation import ReferenceRequirements, read_reference_labels
from hiresense.mcp_client import ProfileToolsClient
from hiresense.models import RunStatus, StepAction
from hiresense.settings import Settings
from hiresense.shortlist_agent import ShortlistEntry

ROOT = Path(__file__).resolve().parents[1]


def _grades() -> dict[tuple[str, str], int]:
    labels = read_reference_labels(ROOT / "labels" / "labels.jsonl")
    return {(label.brief_id, label.profile_id): int(label.grade) for label in labels}


def _line(entry: ShortlistEntry, grade: int | None) -> str:
    flags = f"  [{', '.join(entry.flags)}]" if entry.flags else ""
    return (
        f"    {entry.rank}. {entry.profile_id}  grade {'-' if grade is None else grade}  "
        f"{(entry.title or '-')[:30]:<30} {entry.city or '-'}{flags}"
    )


async def run_briefs(
    container: Container, *, decline_changes: bool = False, only: Sequence[str] = ()
) -> None:
    agent = container.shortlist_agent
    briefs = json.loads((ROOT / "data" / "briefs.json").read_text(encoding="utf-8"))
    reference = ReferenceRequirements.from_yaml_file(
        ROOT / "labels" / "reference_requirements.yaml"
    )
    grades = _grades()
    async with ProfileToolsClient.connect(
        container.mcp_server_parameters,
        container.trace_recorder,
        timeout_seconds=container.settings.mcp_call_timeout_seconds,
        attempts=container.settings.mcp_call_attempts,
    ) as tools:
        for brief in briefs:
            brief_id = brief["id"]
            if only and brief_id not in only:
                continue
            run = agent.start(brief["text"], brief_id=brief_id)
            run = await agent.advance(run.run_id, tools)
            print(f"\n{brief_id}: {brief['text'][:80]}")
            if run.status is RunStatus.AWAITING_CLARIFICATION:
                questions = agent.memory(run.run_id).clarification_questions
                answers = list(reference.brief(brief_id).clarification_answers.values())
                print(f"  paused with {len(questions)} questions; answering with the script")
                agent.answer_clarification(run.run_id, list(zip(questions, answers, strict=False)))
                run = await agent.advance(run.run_id, tools)
            if run.status is RunStatus.AWAITING_REQUIREMENT_APPROVAL:
                proposal = agent.memory(run.run_id).pending_change
                assert proposal is not None
                print(f"  proposed: make {proposal.requirement!r} a preference: {proposal.reason}")
                print(f"  the recruiter {'declines' if decline_changes else 'approves'} (scripted)")
                agent.decide_requirement_change(run.run_id, approve=not decline_changes)
                run = await agent.advance(run.run_id, tools)
            steps = container.trace_step_repository.for_run(run.run_id)
            changes = [s for s in steps if s.action is StepAction.REVISE_STRATEGY]
            draft = agent.draft(run.run_id)
            print(
                f"  status: {run.status}   steps: {run.usage.steps}   "
                f"strategy changes: {len(changes)}   cost: ${run.usage.cost_usd:.4f}"
            )
            for change in changes:
                print(f"    -> {change.strategy}: {change.decision}")
            if draft is None:
                print(f"  no draft: {agent.memory(run.run_id).stop_reason}")
                continue
            print(
                f"  stopped: {draft.stop_reason}{' (partial)' if draft.partial else ''}; "
                f"assessed {draft.assessed}, excluded {draft.excluded}"
            )
            print("  shortlist:")
            for entry in draft.members:
                print(_line(entry, grades.get((brief_id, entry.profile_id))))
            print("  provisional:")
            for entry in draft.provisional:
                print(_line(entry, grades.get((brief_id, entry.profile_id))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="use the LLM settings in .env")
    parser.add_argument("--hashing", action="store_true", help="skip the embedding model")
    parser.add_argument("--database", type=Path, help="keep the runs in this SQLite file")
    parser.add_argument(
        "--brief", action="append", default=[], help="run only this brief (repeatable)"
    )
    parser.add_argument(
        "--decline-changes",
        action="store_true",
        help="the scripted recruiter declines proposed must-have changes (default: approves)",
    )
    arguments = parser.parse_args()
    if not arguments.live:
        os.environ["LLM_MODE"] = "mock"
    if arguments.hashing:
        os.environ["EMBEDDING_MODEL"] = "hashing"
    with tempfile.TemporaryDirectory() as folder:
        database = arguments.database or Path(folder) / "runs.db"
        os.environ["DATABASE_PATH"] = str(database)
        container = Container(Settings())
        asyncio.run(
            run_briefs(container, decline_changes=arguments.decline_changes, only=arguments.brief)
        )


if __name__ == "__main__":
    main()
