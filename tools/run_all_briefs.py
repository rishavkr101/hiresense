"""Run the agent on all five briefs: ``uv run python -m tools.run_all_briefs``.

The agent reaches the profiles through the MCP server, started as its own process over
stdio, as in the real service. B2 pauses for clarification and is answered with the
recruiter's scripted answers (labels/reference_requirements.yaml); a proposed change to a
must-have (B4) is approved by the scripted recruiter, or declined with ``--decline-changes``.
Each listed candidate is shown next to its answer-key grade (3 strong, 2 qualified,
1 provisional, 0 not qualified; "-" when the candidate was not labelled for that brief).
The grades judge the brief as written, so after an approved change a relaxed fit shows 0.
When a must-have change was proposed, the two scenarios (as a must-have, as a preference)
are printed side by side.

``--feedback "B1=Reject {first}, Kafka too shallow"`` gives scripted recruiter feedback on
a brief's draft (repeatable); ``{first}`` stands for the first candidate on the shortlist.
The re-ranked draft is printed after it.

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
from collections.abc import Mapping, Sequence
from pathlib import Path

from hiresense.container import Container
from hiresense.evaluation import ReferenceRequirements, read_reference_labels
from hiresense.mcp_client import ProfileToolsClient
from hiresense.models import RunStatus, StepAction
from hiresense.settings import Settings
from hiresense.shortlist_agent import DraftShortlist, ScenarioComparison, ShortlistEntry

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
    container: Container,
    *,
    decline_changes: bool = False,
    only: Sequence[str] = (),
    feedback: Mapping[str, Sequence[str]] | None = None,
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
                print(f"  proposed: {proposal.describe()}: {proposal.reason}")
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
            _print_draft(draft, brief_id, grades)
            _print_scenarios(agent.memory(run.run_id).scenarios)
            for template in (feedback or {}).get(brief_id, ()):
                first = draft.members[0].profile_id if draft.members else ""
                text = template.replace("{first}", first)
                print(f"\n  recruiter feedback (scripted): {text!r}")
                await agent.refine(run.run_id, text)
                run = await agent.advance(run.run_id, tools)
                (*_, latest) = agent.memory(run.run_id).feedback
                effects = ", ".join(e.describe() for e in latest.effects)
                print(f"  read by {latest.read_by} as: {effects}; status: {run.status}")
                if run.status is RunStatus.AWAITING_REQUIREMENT_APPROVAL:
                    _print_scenarios(agent.memory(run.run_id).scenarios)
                    verdict = "declines" if decline_changes else "approves"
                    print(f"  the recruiter {verdict} the proposed change (scripted)")
                    agent.decide_requirement_change(run.run_id, approve=not decline_changes)
                    run = await agent.advance(run.run_id, tools)
                    print(f"  status: {run.status}")
                draft = agent.draft(run.run_id) or draft
                _print_draft(draft, brief_id, grades)
                _print_scenarios(agent.memory(run.run_id).scenarios)


def _print_draft(
    draft: DraftShortlist, brief_id: str, grades: Mapping[tuple[str, str], int]
) -> None:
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


def _print_scenarios(comparison: ScenarioComparison | None) -> None:
    if comparison is None:
        return
    print("  scenarios:")
    for outcome in (comparison.strict, comparison.relaxed):
        print(
            f"    {outcome.name}: {len(outcome.qualified)} qualified "
            f"{list(outcome.qualified)}, {len(outcome.provisional)} provisional"
        )
    for trade in comparison.trade_offs:
        why = f", {trade.reason}" if trade.reason else ""
        print(f"    {trade.profile_id} gives up {trade.gives_up!r} ({trade.verdict}{why})")
    print(f"    {comparison.summary}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="use the LLM settings in .env")
    parser.add_argument("--hashing", action="store_true", help="skip the embedding model")
    parser.add_argument("--database", type=Path, help="keep the runs in this SQLite file")
    parser.add_argument(
        "--brief", action="append", default=[], help="run only this brief (repeatable)"
    )
    parser.add_argument(
        "--feedback",
        action="append",
        default=[],
        metavar="BRIEF=TEXT",
        help="scripted feedback on a brief's draft, e.g. 'B1=Reject {first}' (repeatable)",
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
        feedback: dict[str, list[str]] = {}
        for item in arguments.feedback:
            brief_id, _, text = item.partition("=")
            if not text:
                parser.error(f"--feedback needs BRIEF=TEXT, got {item!r}")
            feedback.setdefault(brief_id.strip(), []).append(text.strip())
        asyncio.run(
            run_briefs(
                container,
                decline_changes=arguments.decline_changes,
                only=arguments.brief,
                feedback=feedback,
            )
        )


if __name__ == "__main__":
    main()
